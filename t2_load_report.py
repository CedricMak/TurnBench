"""Create an auditable Markdown summary of a TurnBench concurrent CPU run."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def summarize(data):
    records = []
    runs = data['runs']
    count = data['count']
    for rate in (100, 300, 0):
        group = [r for r in runs if r['rate'] == rate]
        if sorted(r['rep'] for r in group) != list(range(4)):
            raise ValueError('Missing or duplicate repetition')
        for mode in ('fp-fixed', 'adaptive-fixed', 'fp-ready', 'adaptive-ready'):
            rows = [r['modes'][mode] for r in group]
            hist = Counter()
            for row in rows:
                if sum(int(n)*freq for n, freq in row['batch_hist'].items()) != count:
                    raise ValueError('Invalid batch histogram')
                hist.update(row['batch_hist'])
            stats = {k: median(r[k] for r in rows) for k in
                     ('qps', 'p50_ms', 'p95_ms', 'queue_p95_ms', 'warm_mib', 'peak_mib')}
            records.append(dict(rate=rate, mode=mode, **stats, mean_batch=len(rows)*count/sum(hist.values()),
                                changed=sum(r['changed'] for r in rows),
                                lost=sum(len(r['quality']['lost']) for r in rows),
                                gained=sum(len(r['quality']['gained']) for r in rows),
                                replayed=sum(r['replayed'] for r in rows)))
    return records


def render(data):
    lines = ['# TurnBench 并发请求回放', '',
             '每个负载下，4 轮各使用 320 条查询，轮次间不重复。不同策略共用到达计划和查询顺序。'
             '时间单位为毫秒，内存单位为 MiB。', '',
             '| 负载 | 策略 | 平均批量 | 完成量/秒 | 排队 P95 | 请求 P50 | 请求 P95 | 预热后内存 | 峰值内存 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    names = {'fp-fixed': 'FP32 固定', 'adaptive-fixed': '复核固定',
             'fp-ready': 'FP32 动态', 'adaptive-ready': '复核动态'}
    quality = ['', '## 与固定批量 FP32 的比较', '',
               '| 负载 | 策略 | 复核数 | 首位文档变化 | 丢失命中 | 新增命中 |',
               '|---|---|---:|---:|---:|---:|']
    for row in summarize(data):
        prefix = f"| {row['rate'] or '突发'} | {names[row['mode']]} |"
        lines.append(prefix + ' ' + ' | '.join(f'{row[k]:.2f}' for k in
                     ('mean_batch', 'qps', 'queue_p95_ms', 'p50_ms', 'p95_ms', 'warm_mib', 'peak_mib')) + ' |')
        quality.append(prefix + ' ' + ' | '.join(str(row[k]) for k in ('replayed', 'changed', 'lost', 'gained')) + ' |')
    notes = ['', '## 如何解读', '',
             '- 除平均批量和质量计数外，表格使用四轮指标的中位数。质量计数的分母是每种负载的 1,280 条查询。不同负载重复使用同一批查询。',
             '- 固定策略等待 32 条，动态策略拿到首条后立即取走已到达的请求，最多 32 条。生产线程按计划入队，单个消费线程负责推理。',
             '- 排队时间从计划到达算到批次开始，包含生产线程唤醒延迟。请求时间还包含分词、推理、排序和按需复核。不含网络、模型加载和建库。排队与推理的分位数不能相加。',
             '- 每次测量使用独立进程。峰值为整个进程生命周期的最大常驻内存，包含模型加载。预热后内存是正式回放前的快照。',
             '- 低负载下完成量受输入速率限制。突发为 320 条同时到达，使用完成全部请求的总时长计算吞吐。该测试未模拟 HTTP、多进程扩缩容或无限队列长期积压。',
             '- 复用已评估过的 T2 子集和冻结的复核阈值。首位文档一致不代表完整排名一致。']
    return '\n'.join(lines + quality + notes) + '\n'


def followup(data):
    lines = ['## 按流量切换策略的复测', '',
             '使用上一轮负载实验未用的 768 条查询，每个场景重复三轮并轮换进程顺序。'
             '它们属于已评估过的 T2 检索子集。表中延迟、吞吐和内存为三轮中位数，首位变化为各轮最大值。', '',
             '切换策略只用已出队请求的实际入队时间。最近至多 8 个到达间隔平均不超过 5 ms 时启用复核路径，否则用 FP32。两模型常驻。', '',
             '| 负载 | 动态策略 | 完成量/秒 | 请求 P95 (ms) | 峰值 MiB | 复核路径占比 | 首位变化 | 丢失命中 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    segments = ['', '### 变负载各阶段请求 P95（毫秒）', '',
                '连续四段，每段 192 条请求，切换阶段时不清空队列。', '',
                '| 动态策略 | 100 条/秒 | 300 条/秒 | 回落至 100 条/秒 | 突发 |',
                '|---|---:|---:|---:|---:|']
    for rate in (150, 250, -1):
        group = [r for r in data['runs'] if r['rate'] == rate]
        if sorted(r['rep'] for r in group) != [0, 1, 2]:
            raise ValueError('Incomplete follow-up')
        for mode, name in [('fp-ready', 'FP32'), ('adaptive-ready', '复核'), ('switch-ready', '切换')]:
            rows = [r['modes'][mode] for r in group]
            stats = [median(r[k] for r in rows) for k in ('qps', 'p95_ms', 'peak_mib')]
            fraction = (median(r['adaptive_rows'] for r in rows)/data['count']
                        if mode == 'switch-ready' else float(mode == 'adaptive-ready'))
            label = '变负载' if rate < 0 else str(rate)
            lines.append(f'| {label} | {name} | ' + ' | '.join(f'{x:.2f}' for x in stats) +
                         f" | {fraction:.1%} | {max(r['changed'] for r in rows)} | "
                         f"{max(len(r['quality']['lost']) for r in rows)} |")
            if rate < 0:
                segments.append(f'| {name} | ' + ' | '.join(
                    f"{median(r['segments'][i] for r in rows):.2f}" for i in range(4)) + ' |')
    return '\n'.join(lines + segments) + '\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--followup', type=Path)
    args = p.parse_args()
    print(render(json.loads(args.source.read_text())), end='')
    if args.followup:
        print('\n'+followup(json.loads(args.followup.read_text())), end='')
