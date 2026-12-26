# TurnBench

[English](README.md) · [验证记录](VERIFICATION.zh-CN.md) · [实验协议](LAB.md) · [完整中文使用手册](GUIDE.zh-CN.md) · [MIT](LICENSE)

**同一台 CPU，哪种配置能提高检索吞吐、满足延迟要求，又不改变返回顺序？** TurnBench 启动隔离的推理进程，逐条与原始 FP32 模型核对，展示推荐配置、复核依据和退化场景。也可以导入自己的 ONNX 模型，比较 ONNX Runtime 与 OpenVINO 的耗时、内存和量化误差。

## 优化自己的模型

**[下载可运行的源码 ZIP](https://github.com/CedricMak/TurnBench/archive/refs/heads/main.zip)** · [模型工作台使用说明](STUDIO.md)

安装 Python 3.12 后解压。Mac 双击 `Start-TurnBench.command`，或在 macOS / Linux 的项目目录执行 `sh Start-TurnBench.command`。首次运行会安装依赖。打开后点击「开始自动优化」，再选「一键部署到本机」和「用测试样本试运行」。

- 上传单文件 ONNX 和 NPZ / JSON 张量，或用文本编码器、分词器、文档和问题复核检索顺序。没有自己的模型也能试内置数字分类和水果检索示例。
- 可选降低 P95 延迟、减少 CPU 时间或缩小模型文件。两轮复测通过才推荐更换。可以分别下载选中模型、配置、报告和独立部署包。
- 部署只监听本机。更换版本前先试运行，部署失败会保留旧服务。检索部署包包含文档原文，请妥善保管。

![选中模型缩小 53.7%，延迟和 CPU 时间同时上升，显示文件大小和速度的取舍](demo/model-studio.png)

## 只看已有实验

**[下载离线演示（ZIP）](https://github.com/CedricMak/TurnBench/raw/refs/heads/main/demo/TurnBench-offline.zip)**。解压后，用浏览器打开里面的 `TurnBench.html`，看到「CPU 检索性能实测」即可切换硬件、负载和四个决策案例。无需安装 Python。

![TurnBench 中文性能实验室](demo/lab.png)

## 用标准库复算一次

在装有 Python 3.12 的电脑上执行以下命令。无需安装推理框架或下载模型。

```sh
git clone https://github.com/CedricMak/TurnBench.git
cd TurnBench
python -S turnbench.py check
python -S turnbench.py compare
python -S turnbench.py compare --base packed
```

第一条 Python 命令校验七份记录的摘要，复算 23,040 次请求的吞吐量与 P95。后两条切换对照组。默认的 Intel 复测中，Hybrid 两轮都没有合并、延后请求，因此不能把整套配置的收益归因于合批调度。

[中文源码导读与练习](LEARN.zh-CN.md) · [选项与故障排查](START.md) · [贡献指南](CONTRIBUTING.md)

## 在本机运行

使用 Linux 或 macOS，安装 Python 3.12。首次启动会下载固定版本的 BGE-small-zh 权重和分词器，自动建索引并检查 48 个中文问题。无需模型 API 密钥。

下方命令适用于 Linux 与 Apple Silicon。Intel Mac 请将安装命令换成 `python -m pip install -r requirements-intel-mac.txt`。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python turnbench.py doctor
python lab.py
```

打开[本机性能实验室](http://127.0.0.1:18773/lab)。可以切换 Intel 与 AMD 的历史实验，也可以选择吞吐量、P95 延迟或单次查询 CPU 开销作为目标，设定并发数和延迟上限，直接在本机运行。支持取消、刷新恢复、浏览最近五次实验、查询明细和导出 JSON。

**实验 Agent** 根据首轮表现决定是否调整线程数、对照 FIFO 或测试 OpenVINO。筛选后在另外两组查询上交替执行基线与候选配置。若收益不稳定则保留基线，若全部超出延迟上限则不给推荐。它只调用预定义的本地测量工具，不会自动替换正在运行的服务。

## 怎样读实验结果

工作台的本机快速实验使用 6 篇文档，校验前三名。下表来自同一份 **8,192 篇文档的 T2 检索集合**，检验前十名。首次对照中两台机器合计 15,360 次计时请求，均成功且前十名顺序与各自 FP32 参考结果一致。该指标只说明排序的一致性。

| 32 并发 HTTP 负载 | 吞吐量 QPS，原始 → 优化 | P95 毫秒，原始 → 优化 |
| --- | ---: | ---: |
| [Intel i7-8700B](evidence/intel-matrix.json)，不同查询 | 169.66 → 292.01 | 308.31 → 141.16 |
| Intel i7-8700B，每条重复 4 次 | 219.74 → 264.65 | 209.53 → **254.54** |
| [AMD EPYC 9V74](evidence/epyc-matrix.json)，不同查询 | 248.22 → 549.16 | 166.99 → 72.61 |
| AMD EPYC 9V74，每条重复 4 次 | 296.76 → 846.13 | 147.42 → 48.34 |

以上为两轮结果的中位数，整体配置同时改变了计算图、线程数和队列策略。界面另列相同线程数的 Packed FIFO 作为对照。Intel 的重复查询出现尾延迟退化，因此通用 API 仍默认采用 FIFO。工作台支持根据本机实测作决定。

[Intel 专属线程复测](evidence/intel-dedicated-matrix.json)中，32 并发不同查询从 196.14 提升至 297.64 QPS，P95 从 214.84 降至 140.01 毫秒。单连接出现退化。另在 AMD 环境完成[两轮 10 分钟稳定性测试](VERIFICATION.zh-CN.md)，460,288 次计时请求未出现失败或前十名顺序差异，进程末次采样线程数从 18 降至 6。

## 工程入口

| 要解决的问题 | 对应代码和文档 |
| --- | --- |
| 如何保证请求不被饿死、超时互不干扰 | [推理队列](turn_api.py) · [调度测试](test_hybrid.py) · [服务部署](HTTP.zh-CN.md) |
| 压缩计算图后，如何避免排序错误 | [ONNX 图改写](cls_model.py) · [精度对照](VALIDATION.md) · [复现实验](LAB.md) |
| 实验如何根据结果改变下一次调用 | [决策逻辑](lab_agent.py) · [端到端任务](lab_suite.py) · [四次原始记录](evidence/epyc-goals.json) |
| CPU 线程、工作集大小对性能有何影响 | [调度和内存实测](VERIFICATION.zh-CN.md) · [索引点积实验](locality.py) |
| 量化、算子定位、自有模型怎样测试 | [中文使用手册](GUIDE.zh-CN.md) · [离线批量检索](BULK.md) · [量化工作台](QUICKSTART.md) |

依赖安装后可直接运行以下离线检查。

```sh
python -m unittest
python lab_suite.py --verify evidence/epyc-goals.json
```
