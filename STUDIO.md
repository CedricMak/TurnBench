# TurnBench 模型工作台

假设你在做笔记搜索，想知道「把模型压小后，同一个问题搜出来的前三条笔记会不会变」。工作台在你的 CPU 上比较原始模型和几组候选，检查检索顺序，最后把选中的模型、线程配置、分词器和文档索引打包。分类、回归等任务也可以直接提供输入张量。

适用于 macOS 或 Linux 上的可信单文件 ONNX 模型。工作台只调整推理方式，输入样本用于测量和复核，不做训练。模型训练脚本、PyTorch 权重、GGUF、原始照片和 CSV 不能直接上传。

## 第一次运行

安装 CPython 3.12。解压后在 Mac 上双击 `Start-TurnBench.command`，或在该目录打开终端执行以下命令。首次启动会在项目的 `.venv` 中联网安装固定版本的依赖。内置示例不需要下载预训练权重或填写 API 密钥。

```sh
sh Start-TurnBench.command
```

保持终端窗口打开。若浏览器没有自动打开，复制终端显示的 `http://127.0.0.1:端口/` 地址。已配置开发环境也可运行 `python studio.py`。完整仓库的 `python lab.py` 在 `/studio` 提供同一工作台，同时会准备 CPU 实验室的数据。

1. 保留「内置示例」和「缩小模型文件」，点「开始自动优化」。示例提供 100 张合成七段数字图像。
2. 展开「查看各候选配置与验证结果」，观察文件大小、P95 延迟和每批 CPU 时间。更小的文件也可能更慢。
3. 点「一键部署到本机」和「用测试样本试运行」。返回的 `digit` 是预测类别，`scores` 是分类分数。页面只预览每个输出的前几个值。点击服务地址可用 JSON 发送新请求。
4. 需要保留结果时，在下一次实验前下载所需文件。下次切换模型可点「部署并切换版本」。新服务先加载、试推理和核对摘要，通过后才会结束旧服务。每次切换或回滚都会更新端口，调用方也要更新地址。

## 用你自己的数据

### 张量推理

先选模型，根据页面显示的输入名、类型、维数准备一批和实际应用中相同的已预处理数据。比如一个输入名为 `pixels` 的模型要求 `float32[N,1,11,8]`，可以在本目录中把 100 张图片分成两批演练。

```python
import numpy as np

with np.load("demo/digits.npz", allow_pickle=False) as data:
    pixels = data["pixels"]
np.savez("sample.npz", pixels=pixels[:64])
np.savez("validate.npz", pixels=pixels[64:])
```

选择「张量推理」，上传 `demo/digits.onnx`、`sample.npz` 和 `validate.npz`，分类输出选 `scores`。如果换成自己的模型，多输入时应将所有输入作为同一个 NPZ 的键。小样本也可使用 JSON，例如输入 `x` 的形状为 [1, 2] 时，可用 `{"x":[[0.4,0.6]]}`。JSON 键必须与模型匹配。

验证批次可选。两批完全相同会被拒绝，未提供验证批次时会用原样本复测。分类输出可额外选择二维浮点分数，每一行的最高分类都必须与原模型一致。与原模型一致只说明在这些样本上没有改变判断，业务准确率还需用带标签的独立测试集测量。

### 文档检索

没有模型时，可在「文档检索」里下载水果示例 ZIP，或解压 `demo/fruit-search.zip`。上传其中四个文件，完成优化和部署后，搜索「香蕉」。第一个结果应是 `banana`。这个两维词表示例只认识苹果、香蕉、梨，用空格分词。页面另外两个 JSON 示例是给自备中文编码器的。

| 文件 | 内容 |
| --- | --- |
| source.onnx | 动态批量的文本编码器，支持二维 int32 或 int64 的 input_ids、attention_mask，可选 token_type_ids |
| tokenizer.json | 与模型配套的分词器，须有填充标记。动态序列取 64 个 token，固定序列支持 4 到 512 |
| documents.json | 2 到 2048 条文档，每个 ID 唯一，例如 `[["a","苹果"],["b","香蕉"],["c","梨"]]` |
| queries.json | 4 到 128 条不同的非空测试问题，例如 `["苹果","香蕉","梨","苹果 苹果"]` |

优先取 `sentence_embedding` 或 `last_hidden_state`，也支持单一二维或三维输出。三维取第一个 token，二维直接使用。向量归一化后按余弦相似度排序。依赖其他池化、前缀或分词方式的模型应先核对预处理。每个进入排序复核的候选都重建索引，逐条比较所有问题的前三个文档 ID 和顺序，只有两篇文档时比较两篇。

## 如何读结果

对照组为原图、ONNX Runtime CPU 单线程。候选包括基础图优化和可选的动态 INT8 量化。量化仅处理支持的常量权重矩阵运算，无法转换时会记录原因。int8 对权重采用统一尺度，int8-pc 对各输出通道分别设定尺度并缩小权重整数范围。两者都必须通过同一套输出检查。时间目标还测试本机允许的 1、2 和最多 4 线程。大小目标固定为单线程。

- 浮点输出逐个核对相对 L2 误差，默认上限为 2%。整数与布尔输出必须完全一致。再按任务核对分类或检索顺序。
- 初筛后调换对照组和候选的先后顺序确认两轮。每个计时块预热两次，记录 5 到 30 次。时间目标要求两轮都至少改善 5%，且两轮的 P95 延迟退化均不超过 10%。文件目标要求模型至少缩小 5%，没有速度保证。条件不满足时保留原模型。
- P95 反映较慢的那部分调用。CPU 时间反映进程处理一批输入耗用的总 CPU 时间。检索计时使用问题前后两半各最多 8 条，测编码推理，未计入分词、索引打分或 HTTP。排序检查使用全部问题，这些问题已参与选择。
- 若只调整线程，下载的 ONNX 与原文件可能完全相同。请使用配套配置或整个部署包复现实验。更换机器、运行库或批次后应重新测量。

## 导出和独立部署

| 下载项 | 用途 |
| --- | --- |
| model.onnx | 经过复核的选中模型。若界面提示保留原模型，下载的是原图 |
| config.json | 文件 SHA-256、线程数、执行方式、输入输出和运行库版本 |
| report.json | 每轮耗时、误差、跳过原因、决策和摘要，供复查 |
| bundle.zip | 与本机部署相同的模型和配置，另含运行脚本、依赖清单和 README |

停止服务会清除回滚版本。再次实验前请下载当前结果。按 Ctrl+C 正常退出工作台会停止托管的服务并清理任务文件。要在工作台关闭后运行，解压部署包，在其目录中运行以下命令。推荐使用相同平台和 Python 版本。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline_serve.py --port 18775
```

在浏览器中打开 [本机服务](http://127.0.0.1:18775/)，或通过 HTTP 调用。下面第二条仅适用于检索服务，第三条适用于目录中已有匹配的张量请求文件时。工作台直接启动的服务使用页面上显示的动态端口。

```sh
curl http://127.0.0.1:18775/health
curl -H 'Content-Type: application/json' -d '{"query":"香蕉","k":3}' http://127.0.0.1:18775/search
curl -H 'Content-Type: application/json' --data-binary @request.json http://127.0.0.1:18775/predict
```

`request.json` 采用 `{"inputs":{"x":[[0.4,0.6]]}}` 结构。请按模型替换输入名与数据。独立服务首页提供可编辑的 JSON 示例。检索结果条数 k 限 1 到 10。

## 使用边界

- 服务只监听本机 127.0.0.1。仅在可信的单用户环境运行，勿公开转发端口。独立子进程用于隔离测量与取消任务，无法阻止不可信模型耗尽资源。
- 模型和每批 NPZ 各限 256 MiB，NPZ 解压后也受限。张量 JSON 限 8 MiB，分词器和文档各 16 MiB，问题 1 MiB。单个优化任务最长 15 分钟。内存紧张时先缩小批次，或停止旧服务再部署。
- 工作台将输入交给本机 Python 处理。部署包省略测试样本和测试问题。**检索部署包包含原始文档、分词器与索引**，请按原始文档的保密要求保存。托管的部署和回滚版本保留试运行所需的本地文件，停止服务并清除结果可释放它们。

## English quick start

Use Python 3.12 on macOS or Linux. Run `sh Start-TurnBench.command` and keep the terminal open. The launcher installs dependencies on first use. Switch to English and try the built-in digit model. For retrieval, unpack `demo/fruit-search.zip`, upload all four files, deploy locally and search for 香蕉.

Use trusted, self-contained ONNX models. For tensor inference, supply named arrays as NPZ or JSON, optionally with a separate validation batch. For search, supply a compatible encoder, tokenizer, document pairs and test queries. The decision compares CPU inference per batch. Ranking checks use every supplied query. Agreement with the original model does not measure ground-truth accuracy.

A thread-only improvement requires the exported configuration. Download the bundle before replacing a result. Search bundles contain document text. Managed deployments bind to loopback and stop with Studio. Every successful switch or rollback uses a new port. To run separately, follow the README inside the downloaded bundle.
