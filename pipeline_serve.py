"""Standalone CPU inference service for a trusted, local TurnBench export."""

import argparse
import json
import os
import sys
import threading
import zipfile
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from socketserver import TCPServer

import numpy as np

HOST = '127.0.0.1'
MODEL_LIMIT = 256 * 1024**2
JSON_LIMIT = 8 * 1024**2
VALUE_LIMIT = 1024**2
ORT_TYPES = {
    'tensor(' + name + ')': name
    for name in (
        'bool',
        'int8',
        'int16',
        'int32',
        'int64',
        'uint8',
        'uint16',
        'uint32',
        'uint64',
        'float16',
    )
}
ORT_TYPES.update({'tensor(float)': 'float32', 'tensor(double)': 'float64'})


def checked_feed(arrays, spec_inputs):
    if not isinstance(arrays, dict) or arrays.keys() != spec_inputs.keys():
        raise ValueError('输入名必须与模型完全匹配')
    symbols = {}
    size = 0
    for name, spec in spec_inputs.items():
        a = arrays[name]
        if a.dtype != np.dtype(spec['dtype']) or len(spec['shape']) != a.ndim or not a.size:
            raise ValueError(f'{name} 的类型或维数与模型不符')
        for expected, actual in zip(spec['shape'], a.shape, strict=True):
            if isinstance(expected, str):
                expected = symbols.setdefault(expected, actual)
            if expected is not None and expected != actual:
                raise ValueError(f'{name} 的形状与模型或共享维度不符')
        size += a.nbytes
        if size > MODEL_LIMIT or not np.isfinite(a).all():
            raise ValueError('输入过大或含非有限值')
    return arrays


def parse_inputs(raw_mapping, spec_inputs, limit=VALUE_LIMIT):
    """Check JSON scalars before casting. In particular, never truncate or wrap integers."""
    if not isinstance(raw_mapping, dict) or raw_mapping.keys() != spec_inputs.keys():
        raise ValueError('输入名必须与模型完全匹配')
    arrays = {}
    for name, spec in spec_inputs.items():
        dt = np.dtype(spec['dtype'])
        raw = np.asarray(raw_mapping[name], dtype=object)
        limit -= raw.size
        if limit < 0:
            raise ValueError('JSON 输入元素过多，请减小批量')
        if dt.kind == 'b':
            valid = all(type(v) is bool for v in raw.flat)
        elif dt.kind in 'iu':
            bounds = np.iinfo(dt)
            valid = all(type(v) is int and bounds.min <= v <= bounds.max for v in raw.flat)
        elif dt.kind == 'f':
            valid = all(type(v) in (int, float) for v in raw.flat)
        else:
            valid = False
        if not valid:
            raise ValueError(f'{name} 需使用 {dt.name} 范围内的同类型数值和规则数组')
        with np.errstate(over='ignore', invalid='ignore'):
            arrays[name] = raw.astype(dt)
    return checked_feed(arrays, spec_inputs)


def cfg_mismatched(config):
    # The exporter records these settings. Never claim to run an unsupported policy.
    supported = {
        'provider': 'CPUExecutionProvider',
        'execution': 'sequential',
        'inter_op_threads': 1,
        'spinning': False,
    }
    return any(config.get(key, value) != value for key, value in supported.items())


def load_config(folder):
    file = folder / 'config.json'
    if file.stat().st_size > 1024**2:
        raise ValueError('配置文件过大')
    config = json.loads(file.read_text(encoding='utf8'))
    files = config.get('files', {})
    if (
        config.get('schema') != 'turnbench.local.v1'
        or config.get('model') != 'model.onnx'
        or config.get('mode') not in ('tensor', 'retrieval')
        or type(config.get('threads')) is not int
        or not 1 <= config['threads'] <= 64
        or not isinstance(files, dict)
        or 'model.onnx' in files
        or cfg_mismatched(config)
        or (
            config['mode'] == 'retrieval'
            and not {'tokenizer.json', 'index.npy', 'documents.json', 'pipeline_retrieval.py'}
            <= files.keys()
        )
    ):
        raise ValueError('无效的部署配置')
    for name, expected in {'model.onnx': config['sha256'], **files}.items():
        path = folder / name
        if (
            Path(name).name != name
            or '\\' in name
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > MODEL_LIMIT
        ):
            raise ValueError('部署文件缺失、路径无效或超过限制')
        with path.open('rb') as f:
            if file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError('部署文件摘要不匹配，请重新导出')
    return config


class Runtime:
    def __init__(self, folder):
        import onnxruntime as ort

        cfg = load_config(folder)
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.log_severity_level = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = cfg['threads']
        options.inter_op_num_threads = 1
        for pool in ('intra_op', 'inter_op'):
            options.add_session_config_entry(f'session.{pool}.allow_spinning', '0')
        self.session = ort.InferenceSession(
            (folder / 'model.onnx').read_bytes(), options, providers=['CPUExecutionProvider']
        )
        self.inputs = {
            x.name: {'shape': x.shape, 'dtype': ORT_TYPES[x.type]}
            for x in self.session.get_inputs()
        }
        self.outputs = [x.name for x in self.session.get_outputs()]
        if (
            not self.inputs
            or self.inputs != cfg['inputs']
            or not self.outputs
            or self.outputs != cfg['outputs']
            or any(x.type not in ORT_TYPES for x in self.session.get_outputs())
        ):
            raise ValueError('模型接口与部署配置不一致，或输出不是数值张量')
        self.health = {k: cfg[k] for k in ('mode', 'sha256', 'inputs', 'outputs', 'threads')}
        self.health.update(ready=True, runtime=ort.__version__, provider='CPUExecutionProvider')
        self.retriever = None
        if cfg['mode'] == 'retrieval':
            from pipeline_retrieval import Retriever

            self.retriever = Retriever(folder, self.session)

    def infer(self, feed):
        values = self.session.run(self.outputs, feed)
        if sum(a.nbytes for a in values) > MODEL_LIMIT or not all(
            a.size and np.isfinite(a).all() for a in values
        ):
            raise ValueError('模型输出过大、为空或含非有限值')
        return dict(zip(self.outputs, values, strict=True))

    def smoke(self, sample):
        """Run a real request before readiness, keeping the preview out of public health data."""
        if sample.stat().st_size > MODEL_LIMIT:
            raise ValueError('验证样本过大')
        result = self.preview(sample)
        if self.retriever is not None:
            probe = sample.with_name('smoke.txt')
            query = probe.read_text(encoding='utf8') if probe.is_file() else '测试'
            if not self.retriever.search(query, 1):
                raise ValueError('检索自检未返回结果')
        return result

    def preview(self, sample):
        with zipfile.ZipFile(sample) as z:
            if sum(item.file_size for item in z.infolist()) > MODEL_LIMIT:
                raise ValueError('验证样本解压后过大')
        if isinstance(sample, BytesIO):
            sample.seek(0)
        with np.load(sample, allow_pickle=False) as data:
            if sorted(data.files) != sorted(self.inputs):
                raise ValueError('验证样本输入名与模型不符')
            arrays = {name: data[name] for name in self.inputs}
        result = self.infer(checked_feed(arrays, self.inputs))
        return {
            k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'first': v.flat[:8].tolist()}
            for k, v in result.items()
        }

    def handle(self, path, data):
        if not isinstance(data, dict):
            raise TypeError('请提交 JSON 对象')
        if path == '/predict' and set(data) == {'inputs'}:
            values = self.infer(parse_inputs(data['inputs'], self.inputs))
            if sum(a.size for a in values.values()) > VALUE_LIMIT:
                raise ValueError('JSON 输出过大，请减小批量')
            return {'outputs': {k: v.tolist() for k, v in values.items()}}
        if path == '/search' and self.retriever is not None and set(data) <= {'query', 'k'}:
            q, k = data.get('query'), data.get('k', 3)
            if (
                isinstance(q, str)
                and q.strip()
                and len(q) <= 1024
                and type(k) is int
                and 1 <= k <= 10
            ):
                return {'results': self.retriever.search(q, k)}
            raise ValueError('请输入 1 到 1024 个字符，k 必须是 1 到 10 的整数')
        raise ValueError('请按页面上的请求格式提交数据')


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurnBench · 本机推理</title>
<style>
body{background:#f3f7f8;color:#153143;font:16px/1.6 system-ui;margin:0}
main{max-width:760px;margin:auto;padding:30px 5%}
textarea,pre{box-sizing:border-box;display:block;width:100%;padding:14px;border:1px solid #cad9de;
background:white;border-radius:9px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}
pre{max-height:400px}b{color:#007664}
button{border:none;border-radius:8px;background:#067663;padding:11px 22px;color:white;cursor:pointer;
font:inherit;margin:14px 0}button:disabled{opacity:.6}a{color:#006d5e}
</style><main><b>TurnBench / CPU</b><h1>本机推理服务</h1>
<p id="state">检查模型…</p><details><summary>模型输入与输出</summary><pre id="meta"></pre></details>
<p><strong id="endpoint"></strong> · 使用 JSON 提交请求</p>
<textarea aria-label="请求 JSON" rows="7" id="payload"></textarea>
<button id="go" disabled>发送请求</button>　<a href="/health">查看服务状态</a>
<pre aria-live="polite" id="out">运行后在这里查看结果。</pre></main>
<script>
const $=id=>document.getElementById(id);
async function init(){
 const h=await (await fetch('/health')).json();
 $('state').textContent='已就绪 · ONNX Runtime '+h.runtime+' · '+h.threads+' 线程';
 $('meta').textContent=JSON.stringify(h,null,2);
 const search=h.mode==='retrieval',route=search?'/search':'/predict';
 $('endpoint').textContent='POST '+route;
 const body=search?{query:'测试',k:3}:{inputs:Object.create(null)};
 if(!search){
   let space=8192;
   for(const [name,info] of Object.entries(h.inputs)){
     const dims=info.shape.map(d=>typeof d==='number'?d:1);
     space-=dims.reduce((a,b)=>a*b,1);
     let v=info.dtype==='bool'?false:name.includes('mask')?1:0;
     if(space>=0)for(const n of dims.reverse())v=Array(n).fill(v);
     body.inputs[name]=space>=0?v:'请按输入形状填入数据';
   }
   $('out').textContent='示例使用占位值。请按模型要求填入已预处理的数据。';
 }
 $('payload').value=JSON.stringify(body);$('go').disabled=false;
 $('go').onclick=async()=>{
   $('go').disabled=true;$('out').textContent='推理中…';
   try{
     const r=await fetch(route,{method:'POST',headers:{'Content-Type':'application/json'},body:$('payload').value});
     const value=JSON.stringify(await r.json(),null,2);
     $('out').textContent=value.length>32000?value.slice(0,32000)+'…（仅预览，完整结果请调用 API）':value;
   }catch{$('out').textContent='请求失败，请确认本机服务仍在运行。'}
   finally{$('go').disabled=false}
 };
}
init().catch(()=>$('state').textContent='无法读取模型状态。');
</script></html>""".encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, status, data, kind='application/json'):
        body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        if len(body) > 32 * 1024**2:
            return self.send(413, {'error': '输出 JSON 超过 32 MiB'})
        self.send_response(status)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        host = f'{HOST}:{self.server.server_port}'
        return self.headers.get_all('Host') == [host] and self.headers.get_all('Origin', []) in (
            [],
            ['http://' + host],
        )

    def do_GET(self):
        if not self.local():
            return self.send(403, {'error': '仅允许本机访问'})
        if self.path == '/health':
            return self.send(200, self.server.runtime.health)
        if self.path == '/':
            return self.send(200, PAGE, 'text/html')
        self.send(404, {'error': '未知接口'})

    def do_POST(self):
        if not self.local():
            return self.send(403, {'error': '仅允许本机访问'})
        runtime = self.server.runtime
        if self.path not in ('/predict', '/preview') and (
            self.path != '/search' or runtime.retriever is None
        ):
            return self.send(404, {'error': '未知接口'})
        is_npz = self.path == '/preview'
        mime = 'application/x-npz' if is_npz else 'application/json'
        if self.headers.get_content_type() != mime:
            return self.send(415, {'error': '请使用 ' + mime})
        sizes = self.headers.get_all('Content-Length', [])
        if (
            'Transfer-Encoding' in self.headers
            or len(sizes) != 1
            or not sizes[0].isascii()
            or not sizes[0].isdigit()
        ):
            return self.send(400, {'error': '需要有效的 Content-Length'})
        limit = MODEL_LIMIT if is_npz else JSON_LIMIT
        if len(sizes[0]) > 10 or int(sizes[0]) > limit:
            return self.send(413, {'error': f'请求不能超过 {limit // 1024**2} MiB'})
        if not self.server.inference.acquire(blocking=False):
            return self.send(503, {'error': '正在推理，请稍后重试'})
        try:
            raw = self.rfile.read(int(sizes[0]))
            if len(raw) != int(sizes[0]):
                raise ValueError('请求不完整')
            if is_npz:
                return self.send(200, {'preview': runtime.preview(BytesIO(raw))})
            self.send(200, runtime.handle(self.path, json.loads(raw.decode('utf8'))))
        except (ValueError, TypeError, OverflowError, RecursionError, zipfile.BadZipFile):
            self.send(400, {'error': '请检查文件格式、输入名、维度、值域和批量大小'})
        except OSError:
            return
        except Exception:  # noqa: BLE001 - hide backend-specific exception details
            self.send(422, {'error': '无法对该输入执行推理，请检查预处理和数值范围'})
        finally:
            self.server.inference.release()


class Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer normally resolves a hostname via getfqdn at startup. This
        # service already knows its numeric loopback address. Reverse DNS can
        # block for tens of seconds on offline hosts and some macOS runners.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def get_request(self):
        conn, client = super().get_request()
        conn.settimeout(10)
        return conn, client


def watch_pipe(server):
    while os.read(0, 1):
        pass
    server.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--port', type=int, default=18775)
    parser.add_argument('--check-sample', type=Path)
    parser.add_argument('--watch-stdin', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('Invalid port')
    runtime = Runtime(args.directory)
    preview = runtime.smoke(args.check_sample) if args.check_sample else None
    with Server((HOST, args.port), Handler) as server:
        server.runtime = runtime
        server.inference = threading.Lock()
        runtime.health['port'] = server.server_port
        status = dict(runtime.health)
        if preview is not None:
            status['preview'] = preview
        if args.watch_stdin:
            threading.Thread(target=watch_pipe, args=(server,), daemon=True).start()
        print(json.dumps(status, allow_nan=False), flush=True)
        if not args.watch_stdin:
            print(f'Open http://{HOST}:{server.server_port}/', file=sys.stderr, flush=True)
        server.serve_forever(poll_interval=0.2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 - never expose user model data in logs
        print(
            '本机推理服务启动失败，请检查配置、模型、样本与端口。',
            type(exc).__name__,
            file=sys.stderr,
        )
        sys.exit(1)
