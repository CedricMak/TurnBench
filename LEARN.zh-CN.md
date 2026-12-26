# 沿一次检索读懂 TurnBench

[项目首页](README.zh-CN.md) · [实验协议](LAB.md) · [验证记录](VERIFICATION.zh-CN.md) · [贡献指南](CONTRIBUTING.md)

先尝试回答一个问题。两轮实验都变快了，如何判断功劳属于哪个模块？下面的命令从项目根目录执行，前两节只依赖 Python 3.12 标准库。

## 从一行数字追到 256 个样本

```sh
python -S turnbench.py check
python -S turnbench.py compare --study intel-repeat
python -S turnbench.py compare --study intel-repeat --base packed
```

打开 [turnbench.py](turnbench.py) 的 `measure` 和 `compare`。前者从一轮计时计算吞吐和尾延迟，后者按配置取两轮中位数。试着独立复算 [Intel 复测记录](evidence/intel-dedicated-matrix.json) 的第一行对照。

```python
import json
from pathlib import Path

runs = json.loads(Path("evidence/intel-dedicated-matrix.json").read_text(encoding="utf-8"))["runs"]
a = next(r for r in runs if (r["concurrency"], r["copies"], r["block"], r["config"]) == (32, 1, 0, "baseline"))
x = sorted(a["ms"])
assert len(x) == 256
print(round(256 / a["seconds"], 2), round(x[242] * 0.75 + x[243] * 0.25, 2))
```

输出为 `148.56 277.96`。请求并发进行，吞吐量的分母是整轮经过的秒数。P95 采用零起点线性插值，位置是 255 × 0.95 = 242.25。整组的 214.84 ms 来自 A、B 两个 P95 的中位数，不能直接把它当成 512 个延迟合并后的 P95。

## 找一个反例

```sh
python -S turnbench.py compare --study intel --copies 4
```

原始模型与 Hybrid 的吞吐量中位数分别为 219.74、264.65 QPS，P95 却从 209.53 上升到 254.54 ms。若约定每轮 P95 都必须低于 250 ms，哪条路径符合？两条都不符合。A 轮原始模型为 267.12 ms，Hybrid 为 394.02 ms。

再看默认 Intel 复测的 32 并发不同查询。整套配置同时改变了线程、计算图和调度。改用同线程 Packed FIFO 能减少混杂因素，但两轮合并与延后计数均为零。若想证明调度器的收益，应让策略实际触发，交替运行多轮并报告波动。

## 跟踪一个请求

| 要回答的问题 | 跳到代码 | 检查点 |
| --- | --- | --- |
| 为什么队列满了还能接收新请求 | [Scheduler.search](turn_api.py) | 容量不足且可能有到期请求时，先清理失效行，再判断容量 |
| 重复请求怎样少算一次 | [take_ready、hybrid_group 与 _infer](turn_api.py) | 不等待凑批，保留首个请求，同批相同文本可共用一次推理，独立交付 |
| 为什么能少算最后一层 | [rewrite 与 pack](cls_model.py) | 只取末层 CLS 的查询与残差，保留全部键和值，注意力仍按句子隔离 |
| 第十和第十一名同分怎么办 | [stable_topk](replay_core.py) | 大索引多选一项检测边界，碰到并列时回退到稳定排序 |
| 怎样避免一次偶然提速误导选择 | [plan、finalist 与 decide](lab_agent.py) | 分开筛选与确认题目，两轮反转执行顺序，逐轮检查收益和限制 |

## 做一次小修改前的练习

假设队列是 A、B、A、B，每批最多两行，所有请求离到期还很远。按到达顺序分两批，共需编码四行。按内容分成 A、A 和 B、B，两批合计只需编码两行。如果最早截止时间只剩 30 ms，`take_ready` 会优先按到达顺序取出 A、B。这个保护条件避免紧急请求被调度策略继续延后，不能保证一定按时返回。

按[安装说明](README.zh-CN.md)准备依赖后，用以下测试验证你的推断。它们不需要下载 BGE 权重。

```sh
python -m unittest -v test_hybrid test_coalesce test_api
python -m unittest -v test_lab test_proof
python lab_suite.py --verify evidence/epyc-goals.json
```

最后打开 [48 条中文问题](demo/holdout.json) 和 [四次决策](evidence/epyc-goals.json)。试着解释为什么 CPU 时间下降也可能保留基线。第二轮 P95 从约 65.55 ms 升至 77.72 ms，超过基线的 105%。再比较期望文档与参考模型首位结果。保持参考顺序衡量的是一致性，参考模型本身也可能答错。

本机快速实验使用 6 篇文档、前三名。T2 记录使用 8,192 篇文档、前十名。两套实验各有自己的查询、参考与负载，比较时请保持这些条件一致。
