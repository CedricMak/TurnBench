# TurnBench

[![CPU smoke tests](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml/badge.svg)](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml) · [MIT License](LICENSE)

TurnBench 是本地 ONNX 评测工具。用同一批输入比较 ONNX Runtime 和 OpenVINO，检查动态 INT8 量化后的输出变化、延迟和内存占用。

[English](README.md) · [手动安装](QUICKSTART.md) · [工作台预览](demo/quant.png)

[Intel CPU 实测与 896 条 T2 查询复测](VALIDATION.md#中文结论) · T2 的 adaptive 和 switch 模式默认在 k 大于 1 时使用 FP32。

## 高并发 FP32 检索

[实测与启动](ONLINE.md#中文说明) · [交互报告](cpu-online.html) · [实验设计](ONLINE_PROTOCOL.md) · [原始数据](evidence/epyc-steady.json)

在有 9 个可用逻辑 CPU 的 AMD EPYC 环境中，64 个客户端独立复用连接时，8 线程优化配置的吞吐量从基线的 202.64 提高到 **441.22 请求/秒**，P95 从 408.60 降至 162.76 毫秒。单连接稍慢，另一次共享连接池实测中 32 并发的 P95 升高。常规服务保留原模型。

![不同并发下的吞吐量与 P95](demo/online.svg)

在项目根目录用 Python 3.12 运行以下命令。首次下载模型，在 6 篇演示文档上核对 48 条查询后，打开[本地检索](http://127.0.0.1:18771/)。按 Ctrl+C 退出。交互报告可直接用浏览器离线打开。

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python fast_demo.py
```

遇到大量相同的并发查询时，可用 `python fast_demo.py --dispatch coalesce` 启动。[新评测集](BURSTS.md#中文说明)在 32 并发、每条连续发送两次时，吞吐量从 502 提升到 778 次/秒。全为不同查询时不合并。原生演示直接复用自检通过的模型。

## 离线批量检索

[建立索引与实测自己的语料](BULK.md#中文操作与结论) · [原始计时](evidence/epyc-bulk.json) · [混合精度筛选](MIXED_PROTOCOL.md)

在 AMD EPYC 上，512 条 T2 查询按长度分组后，动态 OpenVINO FP32 每 64 条的中位耗时从 309.44 降至 226.27 毫秒，前十名顺序与 ORT 一致。小样例的分组 P95 略高，分组保持可选。

![五种 CPU 批量检索路径对比](demo/bulk.svg)

## v0.5.0 后的 CPU 实验

[实验记录与复现命令](CPU_STUDY.md#中文实测) · [OpenVINO 形状交互报告](cpu-shapes.html) · [原始数据](evidence/ordered.json)

在 AMD EPYC 上，局部排序保持了 896 条 T2 回归查询的前十名顺序。四轮 FP32 配对测量中，整批 P50 均下降，P95 有一轮升高。新的 INT8 策略对每条查询都触发 FP32 复核，暂不启用。下载后打开 HTML，可比较批量 1、4、8、16 下的 ORT 和 OpenVINO。

![FP32 四轮整批中位延迟与 HTTP 各级排名变化](demo/cpu-study.svg)

## 启动本地检索服务

安装 Python 3.12 和 Docker Compose 后，在项目目录运行 `python3 deploy.py`，打开[本地搜索](http://127.0.0.1:8000/)。首次启动下载模型。使用 `docker compose -p turnbench-local down` 停止服务。

[用自己的查询校准](CALIBRATION.md#本地校准)，按批量比较前 k 名顺序、张量误差和延迟。[示例实测](evidence/corpus-demo.json)只有批量 8 通过。

[用独立测试集比较 HTTP 延迟与检索准确率](BATCH.md#中文步骤)。

![本地中文检索](demo/retrieval.png)

[中文部署与压测说明](HTTP.zh-CN.md) · [并发与动态合批](T2_LOAD.zh-CN.md) · [自适应复核](T2_ADAPTIVE.md) · [公开检索子集](T2_RESULTS.md)

[逐通道量化与检索复核](DIAGNOSIS.md#per-channel-weight-scales-and-mixed-precision) · [27 组实测数据](evidence/bge-channel.json)

## 快速安装

在 macOS 或 Linux 上安装 Python 3.12，解压[主分支源码 ZIP](https://github.com/CedricMak/TurnBench/archive/refs/heads/main.zip)后，在项目目录运行以下命令。安装脚本会创建或复用 .venv，安装依赖，并用内置模型验证 CPU 推理。

```sh
sh setup.sh
.venv/bin/python studio.py
```

## 定位量化后的性能退化

[算子分析与混合精度筛选](DIAGNOSIS.md) · [17 组候选数据](evidence/bge-search.json) · [对照实验](evidence/bge-diagnosis.json)

主分支新增实验命令，v0.1.0 压缩包尚未包含。Apple M1 Pro 上的 BGE 测试显示，OpenVINO 对动态激活值求极值的开销很高，固定参数后中位延迟约减半。但与原始模型相比仍更慢，输出相对 L2 误差也超过 2%。本轮保留原模型。

## 验证 OpenVINO 实际执行设备

安装 requirements-graph.txt 后，在仓库根目录运行以下命令。默认使用随仓库提供的 100 张数字图像，一次推理处理整个批次。

```sh
python device_check.py
python device_check.py --device CPU --out local-results/cpu.json
```

第一条命令写入 local-results/devices.json。自动探测时缺失的设备记为 unavailable。显式指定的设备必须全部通过，否则退出码为 1。可重复传入 --device，多个 GPU 请指定 GPU.0 等完整编号。换模型时同时提供 --model 和 --sample，使用可信的单文件 ONNX 与匹配的 NPZ。

检查编译模型报告的 EXECUTION_DEVICES，若为空或包含其他设备，标记 unverified_placement 并跳过计时。预热 3 次后计时 30 次，单位为毫秒，编译耗时单列。最后一次推理的每个输出都与 ONNX Runtime CPU 对照。形状和类型须一致，整数和布尔值逐项相等，浮点使用 rtol=1e-4、atol=1e-5。该检查只覆盖给定输入。

[本机实测记录](evidence/devices.json) 中 Apple M1 Pro CPU 通过，OpenVINO 未列出 GPU 或 NPU。Intel CPU 的独立 BGE 检索实测见[验证记录](VALIDATION.md#中文结论)。

### 离线对比两次设备测试

先运行上方的 python device_check.py，再执行以下命令。用浏览器打开 local-results/devices.html 即可查看。可在末尾追加其他机器的 JSON。

```sh
python device_report.py evidence/devices.json local-results/devices.json
```

程序核对模型和输入文件的 SHA-256、输入形状、预热和计时次数。相同张量重新打包后文件哈希也可能改变，请复制同一份 NPZ。表格从原始计时重新计算分位数，以第一条通过的记录为基准。未通过的设备保留状态，不参与速度比较。

### 查看同一次提交的跨平台结果

打开 [GitHub Actions](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml)，选择成功运行的记录。摘要列出 Linux 和 macOS 两台运行器的 CPU 型号及整批 100 张图的 P50、P95。下载 cpu-device-report，解压后打开 devices.html。包内还有两份原始 JSON 和 commit.txt。Linux 为计算加速比的基准。托管运行器的硬件和负载会变化，延迟差异不作为通过条件。

## 公开预训练模型实测

[打开交互报告](public.html) · [English quickstart](QUICKSTART.md) · [复现脚本](public_bench.py) · [记录目录](evidence)

下载仓库后直接用浏览器打开 public.html，切换模型可展开每轮 P95，导入另一台设备生成的同模型 JSON 可并排比较。首次基准在 Apple M1 Pro、macOS、Python 3.12、ONNX Runtime 1.32.0 和 OpenVINO 2026.5.1 上运行。两种后端均使用 CPU。本次仅量化兼容的常量矩阵乘法，卷积保持原样。

| 模型 | 任务结果（原始 → 候选） | 样本与限制 |
|---|---|---|
| [MNIST 12](https://huggingface.co/onnxmodelzoo/mnist-12) | 两后端均为 9890 → 9891 | 10,000 张测试图，改对 2 张、改错 1 张，差距很小 |
| [MobileNetV2 12](https://github.com/onnx/models/tree/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mobilenet) | 两后端首选类别均为 632 → 632 | 只核对模型包自带的一组参考张量，不评估分类准确率 |
| [BGE small zh v1.5](https://huggingface.co/Xenova/bge-small-zh-v1.5) | 两后端检索答对 52 → 54 | 自拟 72 题，6 篇文档，按原顺序每批 8 条，0.60 阈值，正确拒绝也算答对 |

BGE 的 24 条问题整批 P95 中位数在 ONNX Runtime 上从 89.27 ms 变为 31.88 ms，在 OpenVINO 上从 67.57 ms 变为 248.29 ms。该候选只转换矩阵乘法，保留原始嵌入表，区别于后文另行生成的 INT8 文件。两个后端都超出了默认的 2% 数值误差限制。报告中任务指标与单批性能分别测量，不能把延迟变化直接换算成用户收益。

MNIST 的权重先经过 Reshape，转换前将不可覆盖的常量权重和形状提前求值。两后端分别对全部测试图验证原图与仅改写形状的图，最大绝对差均为 0。之后再量化分类层并核对预测。视觉模型的计时使用模型包自带的单组参考张量。MNIST 准确率另用黑底白字的原始测试图，像素除以 255，逐张运行。结果索引从 0 开始。

### 在另一台机器复现

项目根目录，Python 3.12，macOS 或 Linux。首次运行从 GitHub、Google 存储和 Hugging Face 下载模型、分词器和 MNIST 测试数据，按脚本中固定的 SHA-256 核对，存入 .models 供后续离线使用。归档仅包含代码和测量结果，外部模型与数据按各自许可使用。只跑单一模型可加 --model mnist-12、--model mobilenetv2-12 或 --model bge。

```sh
python -m pip install -r requirements-graph.txt
python public_bench.py
python public_report.py --source local-results --out local.html
```

如已通过其他途径取得相同文件，按 public_bench.py 中 FILES 的键名放入 .models 即可。生成完整页面需要三个 JSON，单个文件也能直接导入 public.html。不同模型哈希或输入不会被合并。性能记录来自短时实验，跨机器比较前还应确认处理器型号、供电状态和后台负载。

## 这个模型值得量化吗？

打开工作台后点击“评估 INT8 量化”，可直接试用内置数字模型。换用自己的模型时，建议提供包含代表性输入的 NPZ。若输出是二维分类分数，选中对应的输出名可检查每一行最高分的类别。默认不推断外部模型的输出语义。

![动态 INT8 量化结果](demo/quant.png)

工作台只处理未量化、含常量权重 MatMul 或可转换 Gemm 的单文件模型。生成的候选图只量化兼容矩阵乘法，其他计算仍可使用浮点。原模型保持不变。可导出候选 ONNX 和 JSON，导出不代表通过评估。只有合成输入时不推荐切换。

两轮交替运行原图和候选图，每个图都使用 ONNX Runtime 和 OpenVINO CPU，各自独立进程，共 8 次。每次预热 3 次、计时 30 次。按每个后端单独判断，以下是探索性的筛选参数。

- 浮点输出的相对 L2 误差默认不超过 2%，计算为差值张量的 L2 范数除以原输出 L2 范数（分母下限 1e-12）。整数和布尔输出完全一致。若指定分类输出，逐行 argmax 也须一致。
- 两轮峰值 RSS 的最大值增幅不超过 10%，且每一轮 P95 均至少下降 5%。判定按两轮各自的对照值执行，摘要中的中位数不单独决定结论。
- 输出检查比较各进程最后一次测量。两轮都复用同一份输入，输出一致不保证其他输入同样可靠。通过仅用于筛选值得进一步评测的候选。

命令行在项目目录运行，环境安装见下一节。省略 --export 时只保存报告，指定的导出路径必须尚不存在。

```sh
python optimize.py demo/digits.onnx --sample demo/digits.npz --classification scores --tolerance 0.02 --export candidate.onnx > trial.json
```

### 两次实测的结论

- [数字识别](demo/quantization.json) 的文件从 3,842 字节降到 1,780 字节。整数类别输出在 100 张合成图像上保持一致。两个后端均未连续两轮满足延迟要求。截图和 JSON 是不同次测量。
- [TraceFAQ 意图识别](demo/intent-quant.json) 的 24 条校准题拼成一批。在 M1 Pro 的 ORT 上整批 P95 的两轮中位数从 139.31 降到 28.19 ms，但相对 L2 误差达到 16.16%。[单独核对预测](demo/intent-check.json) 时，同一候选模型在两个后端均有 1 条最高分类别变化、另外 2 条跨过 0.75 置信度阈值。第 16 条“一次性迁入整个资料目录的方法”从 lookup 变为 tickets。这是模型输出层的变化，未执行后续 Agent 操作。样本是检索校准题，不能据此估计意图分类准确率。
- 准备下文 TraceFAQ 权重后可执行 `python intent_check.py` 复核分类结果。两份意图记录中的候选模型 SHA-256 相同。上述记录采集时的通用报告只比较数值及整数，后续版本增加了可选的分类检查。

## 本地 ONNX 工作台

默认首页支持上传、优化、导出和本机部署，详见[模型工作台使用说明](STUDIO.md)。以下介绍「双后端分析」页面。

导入自己的 ONNX 文件与可选 NPZ 输入，在 ONNX Runtime 和 OpenVINO CPU 上测量加载、预热后延迟和进程峰值 RSS，逐个检查输出。内置示例不依赖 TraceFAQ。

![本地推理对比截图](demo/studio.png)

在 macOS 或 Linux 使用 Python 3.12，在仓库目录执行以下命令。浏览器会打开随机端口的本地页面。只想使用命令行时可跳过 studio.py。Intel Mac 的依赖安装命令请改用 `python -m pip install -r requirements-intel-mac.txt`。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python studio.py
```

打开“双后端分析”，点击“运行双后端测试”体验内置示例。页面绑定 127.0.0.1，请只提交可信文件。文件发给本机 Python 进程，随请求结束清理临时目录。子进程提供测量隔离，无法阻止恶意模型消耗资源。按 Ctrl+C 停止。下载结果包含模型哈希、输入形状、输出名、运行库版本、每轮耗时和差异摘要，不包含输入张量。分享前请检查可能含路径的错误消息。

### 用自己的模型

- 选择单文件 ONNX（每个文件至多 256 MiB，不支持外置权重）。输入需为已知秩的数值或布尔张量，输出需为有限数值或布尔张量。算子和数据类型同时受两种运行库约束。一个引擎失败时保留另一个的结果。
- 推荐用 NumPy 按输入名保存预处理后的样本，例如 `np.savez("input.npz", pixels=x.astype("float32"))`。NPZ 文件名、后缀可自定，内部键名、形状和类型必须匹配模型。无样本时需指定正整数形状。默认将动态维度填 1，名称含 mask 的张量填 1，其余填 0。合成输入只能做初步连通性检查。
- 每个引擎用独立进程，算子内两线程。先运行 ONNX Runtime，再运行 OpenVINO。加载包括后端导入与编译。预热 3 次后测 30 次整批调用，P95 含 Python 包装开销，RSS 包括解释器和运行库。最后一轮按输出名核对，浮点以 ORT 为参考，rtol 0.0001、atol 0.00001，整数和布尔值精确匹配。单批一致无法证明其他输入或业务标签正确。
- 工作台提供通用前向对照。下文的量化改写和检索评测仍面向配套文本编码器。

```sh
python inspect_model.py demo/digits.onnx --inspect
python inspect_model.py demo/digits.onnx --sample demo/digits.npz > result.json
python inspect_model.py demo/digits.onnx --shapes '{"pixels":[8,1,11,8]}'
python -m unittest test_studio -v
```

[示例生成脚本](demo_model.py) 用 2,000 张合成七段数字图像拟合岭回归分类器，100 张另行生成的图像作为测试输入。输入为 N × 1 × 11 × 8 的 float32 图像，输出为浮点分数与整数类别。在本机两种后端都答对 94 张，预测类别逐项一致。[查看一次运行记录](demo/result.json)。可用 `python demo_model.py` 重建文件。

TurnBench 在本地回放中文检索请求，检查量化、合批和模型调度是否改变应用行为。下载后直接打开 HTML，阅读报告无需安装模型。

[逐题回归检查](recovery.html) · [算子探针](graph.html) · [并发队列](batch.html) · [后端选型](comparison.html) · [Agent 轨迹](agent.html)

## 调参后是否应该替换固定 INT8

本次保留原固定 INT8 和 0.60 阈值。对 64 条新题，调参模型相对 FP32 的文档分数均方误差从 0.000441 降至 0.000228，但相同阈值下新增了 5 次误拒。把两种 INT8 模型的阈值都降到 0.58 后，两者的 64 条预测完全一致。总答对数相对原配置增加 1 条，代价是新增 1 条误接。这里采用每类错误都不得增加的保守比较规则，适用于希望分别审查不同错误的场景。

| 配置 | 阈值 | 答对 / 64 | 误接 / 16 | 误拒 / 48 | 选错章节 / 48 |
|---|---:|---:|---:|---:|---:|
| 固定 INT8 | 0.60 | 51 | 5 | 4 | 4 |
| 调参 INT8 | 0.60 | 46 | 5 | 9 | 4 |
| 固定 INT8 | 0.58 | 52 | 6 | 2 | 4 |
| 调参 INT8 | 0.58 | 52 | 6 | 2 | 4 |
| FP32 | 0.60 | 50 | 5 | 7 | 2 |
| FP32 | 0.57 | 54 | 6 | 1 | 3 |

固定 INT8 降低阈值后，原本拒绝的两条恢复删除和导入问题得到正确章节，但“可以把编辑器换成深灰色吗”也被接受。报告可筛选由对变错、由错变对和所有预测变化。正确数包括正确拒绝。所有配置在 6 种随机分组、每批 8 条下均未出现相对自身单条推理的决策分歧。分数仍可变化，调参 INT8 最大绝对差约为 0.00893。

### 实验设计

1. 先固定 [64 条新问题](holdout.tsv)。这些问题是同一知识库的新问法，标签由项目自拟，不能代表线上使用分布。
2. 使用 retrieval.tsv 的 24 条 cal 问题，对固定参数模型的 16 个量化节点做一轮逐节点搜索。每次保持零点不变，尝试将比例乘以 0.90、0.95、1.05 或 1.10，也可保持原值。文档与查询均使用候选图重新编码。目标为 24 × 6 个相似度相对 FP32 的均方误差。校准误差由 0.000494 降至 0.000250。
3. 使用同一批校准题在 0.45–0.80 之间按 0.01 步长选择阈值。有对应章节题目的答对率与无对应章节题目的正确拒绝率各占一半。并列优先接近 0.60 的值，再优先较大值。保存 [参数和阈值](calibration.json) 后独立执行测试。校准使用每批 8 条，主评测逐条执行，另做合批检查。
4. [原始预测](recovery.json) 保存全部文档分数及合批差异。回归检查比较误接、误拒、错章和合批分歧的总数，逐题列出得失。通过不等于显著提升。测试集已经用于本报告分析，后续据此继续调参时需另备新题验证。

### 快速检查

在项目根目录，用 Python 标准库即可比较已保存的记录。出现任一回归时进程返回 1，否则返回 0。以下第一条预期返回 1，第二条预期返回 0。

```sh
python regression.py tuned-default
python regression.py tuned-adjusted --base fixed-adjusted
python recovery_report.py
```

重新校准需先按下节准备模型并运行 quant_graph.py。请在副本中操作，会覆盖实验记录和调参模型。建议使用 Python 3.12、macOS 或 Linux。本次为 Apple M1 Pro 上 ONNX Runtime CPU 实测。

```sh
python -m pip install -r requirements-graph.txt
python recovery.py tune
python recovery.py test
python recovery_report.py
python -m unittest -q
```

## 从合批分歧追到 ONNX 算子

**[打开量化节点报告](graph.html)** · [探针输出](probe.json) · [逐题和计时数据](graph.json) · [复现实验](quant_graph.py)

在同一台 M1 Pro 上比较 8 种计算图。动态 INT8 模型包含 16 个 DynamicQuantizeLinear 节点和 24 个 MatMulInteger 节点。以“垃圾箱里的文件占着空间导致传不了”为例，保持目标行及输入张量形状不变，将同题八份改为混合八题。首个编码差异出现在第 0 层注意力输出投影之前。该行输入完全相同，量化比例从 0.02418 变到 0.02554，零点从 141 变到 135。反量化后的目标行平均绝对差约 0.00808。仅对比整数编码会夸大差异，因此报告同时展示反量化误差。

### 固定参数能否消除分歧

使用 24 条校准问题和 6 篇文档的原始批次，分别记录 16 个节点输入的最小值与最大值，范围包含零。以范围宽度除以 255 得到比例，零点取负下界除以比例后舍入并截断至 0–255。将所有动态节点替换成 QuantizeLinear，让整数矩阵乘法复用固定比例和零点。校准基于原始动态模型，一次完成。后续层输入分布可能变化，超出校准范围时可能饱和。

| 配置 | 合批分歧 / 432 | 单条答对 / 72 | 每批中位 ms | 文件 MiB |
| --- | ---: | ---: | ---: | ---: |
| 动态 INT8 | 22 | 53 | 10.62 | 22.81 |
| 第 1 层保留浮点 | 7 | 53 | 14.42 | 31.80 |
| 固定参数 INT8 | 0 | 53 | 11.24 | 22.81 |
| 仅嵌入表量化 | 0 | 51 | 25.79 | 58.78 |
| FP32 | 0 | 52 | 25.69 | 90.46 |

四种逐层实验每次仅排除第 0、1、2 或 3 层中 6 个带常量权重的矩阵乘法，其余按原动态方案量化。仅嵌入表量化排除全部 24 个。每个配置用自己的模型重建文档向量。不同模型间的预测变化包含索引与查询两端的影响。

每个模型都比较合批与自身单条预测。72 题按原顺序及 5 个固定随机种子重排，每组 8 题，共 432 个位置，重复使用相同问题。每个配置跑 4 个独立进程，预测结果各轮一致。每轮预热后先跑单条再跑合批，计时包括分词、模型和相似度计算，不含排队或加载。报告取每轮 54 批耗时中位数，再跨轮取中位数。中间探针可能影响融合，性能和最终决策均由未插桩的模型测得。

固定参数适用于本实验中重视批次一致性的场景。它相对动态 INT8 改变了 3 条单条预测，尽管单条答对总数相同，合批标签一致数从 324 降到 318。此处没有验证不同领域、长文本或实际用户流量，不宜据此替换生产模型。

### 本地复现

准备下文的 TraceFAQ 权重，进入 TurnBench 目录。模型文件不打包。脚本会覆盖同名实验记录和派生权重，建议在副本运行。报告页可离线直接打开。

```sh
python -m pip install -r requirements-graph.txt
python quant_graph.py
python graph_demo.py
python graph_demo.py '想把所有资料搬出去' '怎么恢复笔记' '上传暂停了'
python graph_eval.py
python graph_report.py
python -m unittest -q
```

graph_demo.py 依次显示原长单条、补齐单条、同题重复、混合输入四种结果。不同机器和运行时可能出现其他分歧。回归测试中针对已保存记录的断言仅描述本仓库样本。

## 同批的其他问题能改变检索结果吗？

[交互式批处理报告](batch.html) · [并发队列](batching.py) · [输入对照实验](isolate.py) · [原始分数](isolation.json)

下载后用浏览器打开 batch.html。试着选择“垃圾箱里的文件占着空间导致传不了”，再切换 INT8 和 FP32。INT8 单独运行时返回“同步暂停”。把同一问题与另外七个问题一起编码时，第一名变成了“恢复删除”。

在 M1 Pro 的 ONNX Runtime CPU 上，用 72 个固定问题比较原长单条、补齐至同组最长的单条、补齐后的目标问题重复八份、同位置保留目标问题并替换其余七条。INT8 有一条在补齐时改变决策，三条在替换同批其他输入时改变决策。FP32 没有出现分歧。此实验定位了触发条件，尚未定位到具体算子。

### 性能与一致性

集中提交 72 条请求，逐条与合批均为单执行器。每种策略四轮，每轮新进程，每列独立取中位数。变化指与同精度逐条检索的分歧，包含拒绝与选错章节两种可能，不等于错误数。

| 配置 | 请求/秒 | 排队及推理 P95 ms | 每轮决策变化 |
|---|---:|---:|---:|
| INT8 逐条 | 578.0 | 119.87 | 0 |
| INT8 就绪即合批 | 734.1 | 97.86 | 4 |
| INT8 合批后选择性复核 | 534.5 | 134.43 | 0 |
| FP32 逐条 | 259.9 | 266.71 | 0 |
| FP32 就绪即合批 | 319.3 | 225.24 | 0 |

复核策略对接近 0.60 或首两名接近的请求用同精度单独重算，复用下文的判定逻辑，半径固定为探索值 0.02。INT8 集中请求中每轮复核 20 条，抵消了合批的速度收益。若要求与单条 INT8 一致，本次优先逐条运行。每 3 ms 抵达一条时，INT8 就绪即合批的 P95 为 5.58 ms，逐条为 2.75 ms，吞吐受提交速率限制。不要把突发负载的收益推广到稀疏流量。

### 如何复现

先准备同级 TraceFAQ 权重（见下文）。在 Python 3.12 的 macOS 或 Linux 环境执行以下命令。请在副本中运行，脚本会重建对应结果。

```sh
python -m pip install -r requirements-graph.txt
python -m unittest -q
python loadtest.py
python loadtest.py --precision fp32 --out batch-fp32.json
python isolate.py
python batch_report.py
```

loadtest.py 固定题序，单生产者按计划提交，返回 Future 后继续提交，不等待上个结果。时间从实际入队到结果计算完成，含排队、分词、打分和批后 RSS 采样，不含冷启动、客户端排期偏差与网络。所有策略先用校准题预热大小 1 和 8 的批次。不同策略轮换启动顺序。实际并发提交由单元测试的八个客户端线程另行覆盖。

BatchQueue 默认最多排队 128 项，队满抛出 BufferError，支持取消排队请求、异常传播和关闭时排空。每批最多 8 条，可设最长等候时间。传入 `--budget 150 --out limited.json` 可在批前采样 RSS 达到 150 MiB 时降至单条。仅限制新批次大小，无法保证释放已占用的内存或阻止瞬间超限。主实验未开启预算。另用 100 MiB 阈值验证降级，批前 RSS 已超过 137 MiB，72 条请求均逐条执行。预录结果基于同一批合成题，跨环境复现实验的指标可能不同。

## 量化后什么时候需要复核

[查看逐题分歧和测量结果](audit.md) · [校准与测试题](retrieval.tsv) · [ONNX Runtime 原始数据](routing-ort.json) · [OpenVINO 原始数据](routing-ov.json)

同一个检索阈值在 FP32 与 INT8 上会产生不同决策。先用 24 条校准题，逐题取六份文档余弦分数绝对误差的最大值，再用这些最大值的 90% 分位数（向上取样）作为半径 r。每个后端独立校准。这里的 r 是经验值，对新问题没有误差上界保证。

- INT8 首位得分低于 0.60 且加上 r 仍不足 0.60 时，直接拒绝。
- 得分达到 0.60、减去 r 后仍达标，且前两名分差大于 2r 时直接接受。两个分数可能朝相反方向变化，所以分差要留出双倍余量。
- 其余请求调用 FP32 重新计算。两个编码器都常驻，索引分别建立。另测了仅保留 INT8 查询编码器、使用离线 FP32 文档向量的 mixed 方案，加载与峰值不计离线建库成本。

在 Apple M1 Pro 的 72 道合成测试题上，两个后端的 verify 都消除了 4 项相对 FP32 的差异。ORT 复核 34 题，OpenVINO 复核 38 题。最高标签一致数由纯 INT8 获得（53 对 52），一题之差不足以证明精度提升。若优先控制延迟和内存，本机优先考虑 ORT INT8。若要求稳定复现 FP32 且重视尾延迟，优先直接用 FP32。每题只能选择一个章节或拒绝，标签是项目自拟的相关性判断，存在歧义。测试题与校准题按文本分开，但主题相同。未测完整 Agent 的回答质量。

准备同级 TraceFAQ 权重并安装 requirements-ov.txt 后，在 TurnBench 目录运行。直接查询要求本地模型、运行时版本与校准记录一致。换机器时建议先在仓库副本重跑前两条命令，它们会覆盖对应记录。audit.py 重建审计表。每次 query.py 只加载一次模型，可传入多个问题。

```sh
python routing.py --backend ort
python routing.py --backend ov
python audit.py
python query.py '怎么把整本东西拷出来' '今天深圳下雨吗'
python query.py --backend ov '电脑和平板同时改了一份文档怎么办'
```

每后端四种模式轮换运行四轮，每轮使用新进程，按固定题序执行，包含分词、查询编码、打分和必要复核，排除初始化和建索引时间。此处只测检索，区别于下文的完整调用轨迹。默认回归测试检查随仓库提供的四轮记录。

## 后端选型

**[打开推理配置选择器](comparison.html)** · [原始记录](comparison.json)

针对两种 CPU 推理后端和两种检索模型格式，先用实测峰值和决策差异筛选，再按预热后的延迟排序。下载后在浏览器中打开 HTML 即可试用。

### 为什么需要决策检查

同一个问题“怎么把整本东西拷出来”，首轮各配置都找到了第 5 篇文档。ONNX Runtime 和 OpenVINO 的 FP32 分数均约 0.6082，换成动态量化的 INT8 文件后分别为 0.5965 和 0.5906。TraceFAQ 的 0.60 阈值会导致检索阶段拒绝这条文档。只比较 Top-1 会漏掉这个变化。未做人工相关性标注，无法判断哪个决策正确。

Mac M1 Pro，CPU，两个模型常驻。每配置 8 个独立进程，轮换执行顺序。下表为各轮指标中位数。

| 后端及检索权重 | 加载 ms | 预热后 P95 ms | 进程峰值 MiB |
| --- | ---: | ---: | ---: |
| ONNX Runtime FP32 | 220.3 | 8.18 | 366.48 |
| ONNX Runtime INT8 | 153.4 | 5.46 | 309.24 |
| OpenVINO FP32 | 551.2 | 10.06 | 515.57 |
| OpenVINO INT8 | 635.4 | 13.83 | 531.47 |

两个引擎均请求 2 个推理线程，OpenVINO 设置单流和 f32 精度提示。INT8 指 ONNX 文件格式，未检查实际指令精度。意图模型不变。每轮先执行空索引的 32 次调用，再执行热索引的 31 次调用。加载含引擎导入和初始化，预热后每题包含张量准备、模型、归一化与决策计算。这里无排队或分词，不能直接与下方调度实验的 P95 比较。

每轮对照第一次 ONNX Runtime FP32 的意图类别、置信度是否达到 0.75、检索首位、检索是否达到 0.60。每变化一个字段记一次。20 个问题中有 11 个进入向量检索，调用路径固定。前四轮按最高 RSS 和最多差异筛选，后四轮复测相同问题。429 MiB、零容忍时，选中的配置在后四轮有一轮超预算。工具不强制系统内存上限，也没有用不同语料验证泛化。

准备下文的三份模型（含 fp32.onnx），使用 Python 3.12 在 macOS 或 Linux 运行。无需安装完整 TraceFAQ 应用即可回放 capture.json。

```sh
python -m pip install -r requirements-graph.txt
python compare.py --rounds 8 --out local.json
python planner.py --input local.json --budget 330 --tolerance 1
python dashboard.py local.json
```

最后一步会重建 comparison.html。实测 OpenVINO 2026.5.1、ONNX Runtime 1.32.0，仅在 Apple 芯片测试过。


**[先看 TraceFAQ 回放与内存实验](agent.html)** · [合成负载基线](report.html) · 下载后用浏览器打开 HTML。

单机多模型调度实验。面向在同一台电脑运行后台向量索引和前台助手的开发者。目标是定位用户等待时间花在了哪里，并验证为了少加载一次模型，是否值得让紧急请求继续等待。

打开 report.html 查看已记录的 6 轮结果，无需联网或模型。切换负载，点击策略名，查看单轮时间线。runs.json 保留每个请求的抵达、开始、加载结束和完成时刻（毫秒）。pilot.json 是开发 Drain 前的探索实验，策略数和轮数不同，不混入主结果。

## 复现

Python 3.12。推理脚本直接调用 ONNX Runtime，不加载 TraceFAQ 的应用代码。两份模型来自同级 TraceFAQ 项目。缺少模型时先按下面方式生成，未随源码分发权重。已有本机权重可跳过第一段。

```sh
git clone https://github.com/CedricMak/TraceFAQ.git ../TraceFAQ
(cd ../TraceFAQ && git checkout 2af9a5b && python -m pip install -r requirements.txt -r requirements-train.txt && python edge.py && python train_intent.py)
```

在 TurnBench 目录执行以下命令，另存结果，保留原始样本。

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python bench.py --models ../TraceFAQ/edge_models --rounds 6 --out reproduction.json
python report.py reproduction.json
```

最后一条会重新生成 report.html。模型目录需要 tokenizer.json、int8.onnx 和 intent.onnx，三者 SHA-256 都记录在结果中。换用不同模型前要核对输入接口。分词、模型调用及输出一致性验证均在本地执行。重训权重、系统缓存、机器负载和温度都会影响结果。

## 工作负载

- burst 同时提交 10 个后台嵌入请求及 10 个前台意图识别请求。
- stream 每 22 ms 到达一个后台请求，10 ms 后再到达一个前台请求。
- chain 每个前台请求先做分类，完成后才允许做向量检索。两个阶段共享抵达时间和截止时间，最终统计以末端完成为准。第二步使用固定文本，依赖只约束执行顺序。
- 可用 `--trace file.json` 回放自定义数组。格式参照 runs.json 的 scenarios.chain.jobs。每个 id 唯一，parent 必须先在数组中定义，至少有一个前台末端任务。自定义数据和原始问题会以明文保存在本地结果中，请使用可公开的测试输入。

## 实验约束

单执行线程，CPUExecutionProvider，算子内 2 线程。每轮开始前清空 ONNX 会话，操作系统文件缓存可能已经预热。先测 5 次模型加载与每个模型 25 次推理，以中位数估计成本。所有策略仅查看已到达且依赖已完成的任务，单次推理不可抢占。每轮轮换策略起点。每个输出在计时结束后对照双会话参考结果，浮点误差容忍 rtol 和 atol 均为 1e-5。

| 策略 | 规则 |
| --- | --- |
| FIFO | 按到达时间及 ID |
| EDF | 按绝对截止时间 |
| Sticky | 优先复用当前模型，同模型按 FIFO |
| Guard | 给最早截止的同模型同期限请求预留估计加载和执行时间，剩余时间允许复用 |
| Drain | 优先处理驻留模型上就绪的前台任务。紧急请求等待达到 250 ms 时恢复 EDF。后台复用需要留出切换时间 |
| Dual FIFO | 允许两个模型同时驻留，按 FIFO 运行。资源上限不同，单列参考 |

前五种限制一个 ONNX 会话。这是人为设定的逻辑限制，不等同于实际内存不足，也不保证进程归还全部内存。单机合成负载没有模拟 GPU、NPU、跨进程并发或大模型生成。前台 115 ms 与后台 550 ms 是演示目标。每轮前台只有 10 个样本，P95 为线性插值，适合探索。总耗时从回放开始算到最后一次推理结束。超期数包括前后台末端任务。每个指标独立取 6 轮中位数。不得将本实验称为真实用户加速或 Intel 平台成绩。

## 本机实验复盘

Apple M1 Pro，ONNX Runtime CPU。三种负载、六种策略、六轮，共 108 次回放，2,520 次任务推理，另有预热及参考推理。前台 P95 单位为毫秒。

| 负载 | FIFO | EDF | Sticky | Guard | Drain | Dual FIFO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 同时 | 1185.17 | 95.99 | 147.60 | 102.87 | 97.50 | 146.97 |
| 交错 | 938.39 | 106.36 | 107.56 | 103.69 | 106.21 | 94.80 |
| 依赖链 | 985.88 | 1014.73 | 180.97 | 1029.46 | 179.18 | 102.76 |

在同时到达的场景，EDF 和 Sticky 都只加载两次，后者却优先做后台索引，导致 10 个前台任务均超期（中位数）。在依赖链场景，分类完成会释放同一截止时间下的向量查询任务。EDF 立即切换到另一模型，接下来又要回到分类器，反复支付初始化成本。Guard 在截止时间已迫近时也会出现这种行为。

Drain 是根据第一轮观察设计的启发式策略。同一会话限制下，它在依赖链上把加载次数从 EDF 的 21 次降至 5 次，和 Sticky 相同。其总耗时 349.27 ms 略高于 Sticky 的 339.15 ms。两者在此场景的前台 P95 相差不足 2 ms，不能推断 Drain 稳定更快。若有两会话容量，简单的 Dual FIFO 在本次链式负载中表现更好。

## TraceFAQ 调用回放

打开 [agent.html](agent.html) 比较 3 种场景，选择策略和轮次，悬停可查看单个调用。原始张量在 capture.json 中，各轮时间线、参考输出摘要及进程峰值在 agent.json 中。

在 macOS 或 Linux 上准备上文的模型和依赖后可运行以下命令。直接使用仓库中的捕获数据时可以跳过第一步。重新采集需要同级 TraceFAQ 项目和它的应用依赖，会改写 capture.json，建议在副本中执行。

```sh
python capture.py
python experiment.py --rounds 6 --out replay.json
python memory.py
python report.py replay.json replay.html memory.json
```

### 从应用到测量

1. 通过 Flask 测试客户端向 TraceFAQ 的 /agent 发送 20 条固定问题，每题独立会话。启用意图模型和 INT8 检索，关闭生成模型。第一次使用空索引，第二次复用文档向量。拦截 ONNX Runtime 的输入，记录原始批次、输出名及相对时间。输入 ID 可还原文本，请勿用于私人对话。
2. 每个问题的调用串行依赖，后续步骤在前一步完成后立即就绪。回放使用设定的到达间隔，省略原始应用间隙、分词、HTTP 和数据库耗时。空索引首问包括一次 6 篇文档的批量编码。其他问题照录制顺序保留各自的调用链，未模拟并发建索引的跨请求锁。
3. 每个场景用独立参考进程加载两个模型，记录逐调用输出字节的 SHA-256。每种策略每轮使用新进程，按调用 ID 比对所有输出摘要，任一不一致即停止。计时含张量构造及摘要计算。跨平台只比较本次运行的参考值。
4. 使用 getrusage 的进程峰值 RSS，包含 Python、运行库及内存分配器，base 为加载模型前的历史峰值。每轮均从空会话开始，操作系统文件缓存可能已热。单会话限制无法保证峰值一定低于双会话。三个场景都只有前台请求，每轮 20 个，115 ms 为实验目标。
5. Window 以两种模型各自 5 次加载的中位数之和作为一次往返切换的估计成本。最早截止任务尚未等满这个窗口时，优先处理已驻留的就绪任务。等待从依赖完成和请求抵达两者较晚的时刻开始。窗口不保证完成期限，且可能牺牲短请求。对照使用 FIFO、EDF、Sticky、Drain 和双会话 FIFO。

### 结果与反例

Apple M1 Pro，CPU 推理。108 个独立回放进程，合计 3,384 次模型调用，不含参考与校准。每格为 6 轮前台 P95 的中位数，单位 ms。

| 文档索引及间隔 | FIFO | EDF | Sticky | Drain | Window | Dual FIFO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 空，15 ms | 1044.55 | 1229.45 | 191.82 | 192.29 | 198.55 | 172.61 |
| 已有，15 ms | 1028.77 | 1031.28 | 168.44 | 174.95 | 178.84 | 120.85 |
| 已有，60 ms | 308.32 | 280.91 | 153.33 | 149.88 | 174.89 | 89.88 |

此处所有截止时间都等于到达时间加 115 ms，EDF 与 FIFO 的排序键等价。两列的差异提醒我们系统噪声很大。已有索引、60 ms 的 Window 有两轮 P95 超过 790 ms，不能仅凭中位数选型。没有证据显示 Window 稳定优于 Sticky。两模型可同时容纳时，这台机器上优先选 Dual FIFO。所有请求均来自脚本，原始六轮测量后简化了摘要传递，删除了额外的 ID 断言，仍由父进程核对完整输出摘要。

### 限制一个会话能省多少内存？

在已有索引、15 ms 的场景中，单会话 FIFO 的峰值 RSS 中位数为 424.61 MiB，双会话为 315.02 MiB。为区分调度与加载本身的影响，memory.py 固定同一句话，两个模型各推理 12 次，每个进程只运行一种顺序。memory.json 记录初始值和每次推理后的历史峰值。运行脚本会覆盖同名文件。

| 加载方式 | 第 2 次 | 第 6 次 | 第 12 次 | 第 24 次 |
| --- | ---: | ---: | ---: | ---: |
| 单会话交替 | 288.67 | 350.75 | 377.88 | 407.62 |
| 单会话分组 | 267.79 | 267.79 | 267.80 | 293.65 |
| 双会话交替 | 304.35 | 304.39 | 304.39 | 304.40 |

固定调用顺序时，双会话避免了反复创建会话。固定单会话上限时，分组也能降低峰值，但在线请求通常无法随意重排。峰值计数器不会下降，无法判断释放后内存的去向。要区分分配器缓存、临时缓冲区和长期持有的对象，需要额外采样当前 RSS 与原生堆。未验证 Intel 硬件、OpenVINO、GPU 或 NPU。
