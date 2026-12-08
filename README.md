# PocketLLM

从零搭建一个大语言模型，完成架构实现/预训练/微调等环节，以达到深入理解模型内部工作机制的目的。

代码为什么这么写、每个模块解决什么问题，见 [docs/llm-implementation.md](docs/llm-implementation.md)。文档按「语言模型与 Transformer 架构 → 与大语言模型交互 → 缩放法则与局限性」的顺序讲，只写已经跑通的实现。

## 项目结构

```
PocketLLM/
│
├── configs/                       # 模型配置文件目录
│   └── ...
│
├── data/                          # 用于预训练或微调的数据
│   └── ...
│
├── docs/                          # 文档目录
│   └── llm-implementation.md      # LLM 实现原理解析
│
├── model/                         # 模型定义
│   ├── __init__.py
│   ├── attention.py               # 多头注意力
│   ├── feed_forward.py            # 前馈神经网络
│   ├── language_model.py          # 语言模型
│   └── layer_norm.py              # 层归一化
│   └── transform_block.py         # Transformer 块
│
├── utils/                         # 工具方法
│   ├── __init__.py
│   ├── dataset_loader.py          # 多种加载数据集的类
│   ├── load_gpt2_weights.py       # 将 GPT-2 模型权重加载到自定义模型的方法
│   ├── metrics.py                 # 模型评估指标计算方法，例如计算损失值或预测准确率等
│   ├── model_inference.py         # 模型推理方法，例如生成文本/分类评论/执行指令等
│   └── model_train.py             # 模型预训练/微调方法
│
├── class_finetune_inference.py    # 分类微调推理程序
├── class_finetune_train.py        # 分类微调训练程序
├── generate.py                    # 文本生成程序
├── pretrain.py                    # 预训练程序
├── README.md                      # 项目说明
└── requirements.txt               # 依赖列表
```

## 安装

```bash
# 安装 uv，可参考官方文档：
https://github.com/astral-sh/uv?tab=readme-ov-file#installation

# 克隆仓库
git clone https://github.com/mcuking/PocketLLM.git
cd PocketLLM

# 创建虚拟环境
uv venv --python 3.12

# 激活虚拟环境
source .venv/bin/activate # Unix/macOS 系统
# Windows 系统使用：
# .venv\Scripts\activate

# 安装依赖
uv pip install -r requirements.txt
```

## 预训练

### 使用示例

```bash
python pretrain.py --config configs/gpt2_config_124M.json --data_path data/pretrain/西游记.txt --model_path model.pth
```

#### 参数
| 参数 | 说明 | 是否必填 | 默认值 |
| --- | --- | --- | --- |
| `config` | 模型配置参数文件路径 | 否 | `configs/gpt2_config_124M.json` |
| `data_path` | 用于预训练的原始数据文件路径 | 否 | `data/pretrain/西游记.txt` |
| `model_path` | 预训练后保存模型权重文件路径 | 否 | `model.pth` |
| `num_epochs` | 训练轮次 | 否 | `50` |
| `batch_size` | 每个批次的大小 | 否 | `8` |
| `lr` | 学习率 | 否 | `5e-4` |
| `stride` | 滑动窗口步长，默认取上下文长度的一半，让相邻窗口保留重叠 | 否 | `context_length / 2` |
| `sampling` | 窗口采样方式：`random` 每个样本随机起点（推荐），`fixed` 固定滑动窗口 | 否 | `random` |
| `save_every` | 每隔多少轮保存一次检查点 | 否 | `10` |
| `eval_freq` | 每隔多少步打印一次训练集/验证集损失 | 否 | `25` |

**注意：** 

因为需要在个人电脑上进行预训练，所以默认使用 gpt2-124M 模型配置进行预训练，上下文长度 `context_length` 已调整为 256。如果电脑配置较好（或使用 GPU），可以将它调回 1024 以获得更长的上下文。

另外仓库中提供的预训练数据 `data/pretrain/西游记.txt` 选择的是小说《西游记》最后两回内容。如果仍觉得训练时间较长，可以选择其他更小的数据集进行预训练。

**训练量很重要：** 该语料分词后只有约 2.4 万个 token，如果只训练十来个轮次（一两百步），模型几乎没学到中文，生成的文本会和语料对不上、还夹杂乱码。默认的 50 轮（约 1000+ 步，个人电脑 CPU 上半小时左右）是能看出效果的起点，想更贴近原文可以继续加大 `num_epochs`。

**窗口采样方式很重要：** 固定滑窗（`--sampling fixed`）时每个 token 只会在极少数相对位置上出现，模型会把「内容 + 位置」死记下来，表现为：在训练窗口上逐 token 准确率能到 99% 以上，但一旦自回归错开一个位置就立刻崩成无意义文本。默认的 `random` 采样让同一段文本在不同轮次落到不同相对位置，模型学的是“内容 → 下一个 token”，而不是位置表。

## 文本生成

### 使用示例

```bash
python generate.py --config configs/gpt2_config_124M.json --model_path model.pth --max_new_tokens 30 --temperature 0.9 --top_k 5
```

#### 参数
| 参数 | 说明 | 是否必填 | 默认值 |
| --- | --- | --- | --- |
| `config` | 模型配置参数文件路径 | 否 | `configs/gpt2_config_124M.json` |
| `model_path` | 模型权重文件路径 | 否 | `model.pth` |
| `max_new_tokens` | 新生成的 token 最大数量 | 否 | `50` |
| `temperature` | 温度，用于控制生成文本的随机性，值越大越随机，值越小越确定 | 否 | `0.0` |
| `top_k` | top-k 采样，只从概率最高的 k 个 token 中采样，值越大越随机，值越小越确定 | 否 | `None` |

**注意：** 因为文本生成时使用的是预训练好的模型，所以需要使用和预训练时相同的模型配置文件。

效果如下（用默认参数预训练 50 轮后，输入语料中的一段：`理，忽又一阵狂风，天色昏暗……`）：

```bash
用户: 理，忽又一阵狂风，天色昏暗，雷闪并作，走石飞沙。但见那： 一阵风，乾坤播荡；一声雷，振动山川。一个熌，钻云飞火；一天雾，大地遮漫。风气呼号，雷声激烈。熌掣红销，雾迷星月。风鼓的沙尘扑面，雷惊的
模型: 理，忽又一阵狂风，天色昏暗，雷闪并作，走石飞沙。但见那： 一阵风，乾坤播荡；一声雷，振动山川。一个熌，钻云飞火；一天雾，大地遮漫。风气呼号，雷声激烈。熌掣红销，雾迷星月。风鼓的沙尘扑面，雷惊的虎豹藏形。熌晃的飞禽叫噪，雾漫的树…
```

### 使用 GPT-2 medium 模型权重

由于上面预训练使用的数据集有限，所以生成的文本质量不高，如果想生成质量更高的文本，可以使用 GPT-2 medium 模型权重文件进行文本生成。而 GPT-2 是使用 TersorFlow 训练的，如果直接加载 OpenAI 官网提供的权重文件到本项目的模型中会报错，需要转换成 PyTorch 格式才能使用。

建议直接从 [https://huggingface.co/gpt2](https://huggingface.co/gpt2) 下载已经转为 PyTorch 格式的权重文件 `pytorch_model.bin` 到项目根目录即可，地址如下：

[https://huggingface.co/gpt2-medium/resolve/main/pytorch_model.bin](https://huggingface.co/gpt2-medium/resolve/main/pytorch_model.bin)

**注意：** 下载后需要将文件重命名为 `pytorch_model.bin`

然后使用以下命令进行文本生成：

```bash
python generate.py --config configs/gpt2_config_355M.json --model_path pytorch_model.bin
```

程序中会调用 `load_gpt2_weights_into_model` 方法将权重文件加载到模型中，该方法主要解决 GPT-2 和本项目模型的参数命名规范不同的问题。

## 分类微调

### 微调训练

本节主要是在 GPT-2 medium 预训练模型基础上进行分类微调，使得模型能够将消息分类为正常/垃圾。因此需要提前将 GPT-2 medium 预训练模型权重文件下载到本地，具体操作可参考文本生成那节内容。

预训练权重文件下载后执行下面的命令即可开启分类微调训练过程。

```bash
python class_finetune_train.py --config configs/gpt2_config_355M.json --data_path data/class_finetune/SMSSpamCollection.csv --model_path review_classifier.pth --gpt2_model_path pytorch_model.bin
```

#### 参数
| 参数 | 说明 | 是否必填 | 默认值 |
| --- | --- | --- | --- |
| `config` | 模型配置参数文件路径 | 否 | `configs/gpt2_config_355M.json` |
| `data_path` | 用于分类微调的原始数据文件路径 | 否 | `data/class_finetune/SMSSpamCollection.csv` |
| `model_path` | 分类微调后保存模型权重文件路径 | 否 | `review_classifier.pth` |
| `gpt2_model_path` | GPT-2 模型权重文件路径| 否 | `pytorch_model.bin` |

### 分类消息

当完成分类微调训练后，就可以使用该模型对消息进行分类了。运行命令如下：

```bash
python class_finetune_inference.py --config configs/gpt2_config_355M.json --model_path review_classifier.pth
```

效果如下：

```bash
用户: You are a winner you have been specially selected to recieve $1000 cash.
模型: spam
用户: Hey, just wanted to check if we are still on for dinner tonight?
模型: not spam
```

## 指令微调

### 微调训练

本节主要是在 GPT-2 medium 预训练模型基础上进行指令微调，使得模型能够执行用户输入的指令。因此需要提前将 GPT-2 medium 预训练模型权重文件下载到本地，具体操作可参考文本生成那节内容。

预训练权重文件下载后执行下面的命令即可开启指令微调训练过程。

```bash
python instruction_finetune_train.py --config configs/gpt2_config_355M.json --data_path data/instruction_finetune/instruction-data.json --model_path instruction_executor.pth --gpt2_model_path pytorch_model.bin
```

#### 参数
| 参数 | 说明 | 是否必填 | 默认值 |
| --- | --- | --- | --- |
| `config` | 模型配置参数文件路径 | 否 | `configs/gpt2_config_355M.json` |
| `data_path` | 用于指令微调的原始数据文件路径 | 否 | `data/instruction_finetune/instruction-data.json` |
| `model_path` | 指令微调后保存模型权重文件路径 | 否 | `instruction_executor.pth` |
| `gpt2_model_path` | GPT-2 模型权重文件路径| 否 | `pytorch_model.bin` |

### 执行用户指令

当完成指令微调训练后，就可以使用该模型执行用户指令了。运行命令如下：

```bash
python instruction_finetune_inference.py --config configs/gpt2_config_355M.json --model_path instruction_executor.pth
```

效果如下：

```bash
任务指令: Combine the two sentences into a single coherent sentence.
任务输入: She did not attend the meeting. She was ill.
模型: She did not attend the meeting because she was ill.

任务指令: What is the opposite of 'retain'?
任务输入: 
模型: The opposite of 'retain' is 'release'.
```

## 常见问题

### 生成的文本和语料对不上，还夹杂乱码

已定位到的三个原因（都不是分词器或文件编码问题，`西游记.txt` 是合法 UTF-8，gpt2 分词/解码往返无损）：

1. **训练步数太少**：语料只有 1.1 万字，gpt2 分词后约 2.4 万个 token。只跑 10 轮（100 步）时训练损失还在 1.5 以上，模型基本没学会中文，续写自然对不上。
2. **窗口采样方式导致位置过拟合**：固定滑窗 + `stride = context_length` 时，每个 token 只会出现在两个相对位置上。实测在训练窗口上逐 token 准确率 99.6%、损失 0.012，但自由生成第二个 token 就开始崩（错开一个位置就超出了训练分布），输出 `之经之经` 这类退化文本。现在训练集默认用随机起点采样（`--sampling random`）。
3. **字节级 BPE 的乱码**：gpt2 一个汉字会被拆成约 2.2 个 token，模型一旦预测错某个 token，解出的字节流就不是合法 UTF-8，显示成 `�`。训练充分时乱码会大幅减少，生成函数也会把残留的 `�` 清掉，不让它直接显示出来。

对应的改法：

- `num_epochs` 默认提到 50，并支持 `save_every` 周期存检查点；
- 训练集默认随机窗口起点，验证集仍用固定窗口，保证评估口径一致；
- 上下文长度默认 256，CPU 上单步从 3.9 秒降到 0.7～2.2 秒；
- 评估函数加上 `torch.no_grad()` 与推理模式，避免评估时带梯度、dropout 仍在生效。

需要注意：语料只有一万字时，模型能做到“风格像、片段能背下来”，但做不到长段逐字复述。想让续写真正贴合原文，最有效的办法是加大语料（把整本《西游记》放进 `data/pretrain/`）。

## 参考资料

- [《从零构建大模型》](https://book.douban.com/subject/37305124/) 
- [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3)
