"""Local-only TurnBench workbench. Use models you trust."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
import webbrowser

ROOT=Path(__file__).resolve().parent
TOKEN=secrets.token_urlsafe(32)
LIMIT=256*1024**2


class Handler(BaseHTTPRequestHandler):
    def send(self,body,status=200,kind='application/json'):
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'

    def do_GET(self):
        if not self.valid_host() or self.path!='/':
            return self.send(b'{}',404)
        self.send((ROOT/'studio.html').read_bytes().replace(b'__TOKEN__',TOKEN.encode()),kind='text/html')

    def do_POST(self):
        if not self.valid_host() or self.headers.get('X-TurnBench')!=TOKEN:
            return self.send(b'{}',403)
        try:
            if self.path not in ('/inspect','/run','/optimize'):
                raise ValueError('unknown action')
            with tempfile.TemporaryDirectory() as d:
                payload=self.execute(Path(d))
                if self.path=='/optimize':
                    candidate=Path(d)/'candidate.onnx'
                    self.send_response(200)
                    self.send_header('Content-Type','application/octet-stream')
                    self.send_header('Content-Length',str(len(payload)+candidate.stat().st_size))
                    self.send_header('X-Report-Length',str(len(payload)))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    self.wfile.write(payload)
                    with candidate.open('rb') as src:
                        shutil.copyfileobj(src,self.wfile)
                    return
        except (ValueError,subprocess.TimeoutExpired,subprocess.CalledProcessError,OSError) as exc:
            message=str(exc)
            if isinstance(exc,subprocess.CalledProcessError):
                message=(exc.stderr.decode(errors='replace').strip().splitlines() or [''])[-1][-700:] or '模型处理进程异常退出'
            return self.send(json.dumps(dict(error=message)).encode(),400)
        self.send(payload)

    def execute(self,folder):
        size=int(self.headers.get('Content-Length','0'))
        m=int(self.headers.get('X-Model-Bytes','0'))
        if not (0<=m<=LIMIT and 0<=size-m<=LIMIT):
            raise ValueError('文件大小无效，每个文件上限为 256 MiB')
        model=folder/'model.onnx'
        sample=folder/'sample.npz'
        if self.headers.get('X-Demo')=='1':
            shutil.copyfile(ROOT/'demo/digits.onnx',model)
            shutil.copyfile(ROOT/'demo/digits.npz',sample)
        else:
            if not m:
                raise ValueError('请选择 ONNX 文件')
            for path,count in [(model,m),(sample,size-m)]:
                if count:
                    with path.open('wb') as out:
                        while count:
                            chunk=self.rfile.read(min(count,1024*1024))
                            if not chunk:
                                raise ValueError('文件不完整')
                            out.write(chunk)
                            count-=len(chunk)
        cmd=[sys.executable,str(ROOT/'inspect_model.py'),str(model)]
        if self.path=='/optimize':
            cmd[1]=str(ROOT/'optimize.py')
            cmd+=['--export',str(folder/'candidate.onnx'),'--tolerance',str(float(self.headers.get('X-Tolerance','0.02')))]
            cls=self.headers.get('X-Class-Output','')
            if cls:
                cmd+=['--classification='+json.loads(cls)]
        if self.path=='/inspect':
            cmd+=['--inspect']
        elif sample.exists():
            cmd+=['--sample',str(sample)]
        else:
            cmd+=['--shapes',self.headers.get('X-Shapes','{}')]
        return subprocess.run(cmd,capture_output=True,check=True,timeout=1020 if self.path=='/optimize' else 265).stdout


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        url=f'http://127.0.0.1:{server.server_port}/'
        print(url,flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
