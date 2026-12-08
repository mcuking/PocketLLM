import sys
import json
from pathlib import Path
from argparse import ArgumentParser
import tiktoken
import torch
from torch.utils.data import DataLoader
from model.language_model import LanguageModel
from utils.dataset_loader import TextDataset
from utils.model_train import train_model

if __name__ == "__main__":
    """
    初始化大模型并进行模型预训练

    Args:
        --config (str): 模型配置参数文件路径
        --data_path (str): 用于预训练的原始数据文件路径
        --model_path (str): 预训练后保存模型权重文件路径
        --num_epochs (int): 训练轮次
        --batch_size (int): 每个批次的大小
        --lr (float): 学习率
        --stride (int): 滑动窗口步长，默认取上下文长度的一半，让相邻窗口保留重叠
    """
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/gpt2_config_124M.json")
    parser.add_argument("--data_path", type=str, default="data/pretrain/西游记.txt")
    parser.add_argument("--model_path", type=str, default="model.pth")
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--eval_freq", type=int, default=25)
    parser.add_argument("--sampling", choices=["random", "fixed"], default="random",
                        help="random=每个样本随机窗口起点（推荐），fixed=固定滑动窗口")
    args = parser.parse_args()

    # 如果用于预训练的原始数据文件不存在，则提示并退出程序
    if not Path(args.data_path).exists():
        print(f"用于预训练的原始数据文件 {args.data_path} 不存在")
        sys.exit()

    with open(args.config) as f:
        cfg = json.load(f)

    context_length = cfg["context_length"]
    # 默认让相邻窗口重叠一半：窗口之间不再是孤立的片段，
    # 模型能看到更多「跨窗口」的上下文延续，同样的语料能切出更多训练样本
    stride = args.stride if args.stride is not None else max(1, context_length // 2)

    # 如果你有一台支持 CUDA 的 GPU 机器，那么大语言模型将自动在 GPU 上训练且不需要修改代码
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 设置随机种子以保证结果可复现
    torch.manual_seed(123)

    # 初始化分词器
    tokenizer = tiktoken.get_encoding("gpt2")

    ##############################
    # 准备数据集
    ##############################

    # 读取原始数据集
    with open(args.data_path, "r", encoding="utf-8") as file:
        text_data = file.read()

    # 切分训练集和验证集，这里将 90% 的数据作为训练集，10% 的数据作为验证集
    train_ratio = 0.9
    split_idx = int(len(text_data) * train_ratio)
    train_data = text_data[:split_idx]
    validate_data = text_data[split_idx:]

    batch_size = args.batch_size  # 设置批次大小
    num_workers = 0  # 设置数据加载器的多线程工作线程数

    # 准备训练数据集
    # 训练集使用随机窗口起点：同一段文本在不同轮次会出现在不同相对位置上，
    # 避免模型把「内容 + 位置」死记，换一个起点就生成不出来
    train_dataset = TextDataset(
        data=train_data,
        tokenizer=tokenizer,
        max_length=context_length,
        stride=stride,
        random_crop=(args.sampling == "random"),
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,  # 每个批次的大小
        shuffle=True,  # 是否打乱数据顺序 防止模型过拟合
        drop_last=True,  # 是否丢弃最后一个不完整的batch
        num_workers=num_workers,  # 多线程加载数据的工作线程数
    )

    # 验证集固定窗口，保证每轮评估的口径一致
    validate_dataset = TextDataset(
        data=validate_data,
        tokenizer=tokenizer,
        max_length=context_length,
        stride=stride,
        random_crop=False,
    )
    validate_loader = DataLoader(
        dataset=validate_dataset,
        batch_size=batch_size,  # 每个批次的大小
        shuffle=False,  # 是否打乱数据顺序 防止模型过拟合
        drop_last=False,  # 是否丢弃最后一个不完整的batch
        num_workers=num_workers,  # 多线程加载数据的工作线程数
    )

    print(
        f"语料 {len(text_data)} 字 / 上下文 {context_length} / 步长 {stride} / batch {batch_size} / 采样 {args.sampling}\n"
        f"训练窗口 {len(train_dataset)} 个，每轮 {len(train_loader)} 步，"
        f"共 {len(train_loader) * args.num_epochs} 步"
    )

    ##############################
    # 初始化模型
    ##############################

    model = LanguageModel(cfg)
    model.to(device)

    ##############################
    # 训练模型并保存权重
    ##############################

    # 初始化优化器，优化器是用于更新模型权重参数的算法，这里使用 AdamW 算法
    optimizer = torch.optim.AdamW(
        model.parameters(),  # .parameters()方法返回模型的所有可训练权重参数
        lr=args.lr,  # 学习率，即模型权重参数的梯度下降步长的系数，决定具体变化快慢，即 w = w - lr * dL/dw
        weight_decay=0.1  # 权重衰减，即模型权重参数的 L2 正则化系数
    )

    # 训练模型：周期保存检查点，避免在 CPU 上长时训练中途被打断后前功尽弃
    for epoch in range(args.num_epochs):
        train_model(
            model,
            train_loader,
            validate_loader,
            optimizer,
            device,
            num_epochs=1,
            eval_freq=args.eval_freq,
            eval_iter=1,
            is_classification=False,
            start_epoch=epoch,
        )
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(), args.model_path)
            print(f"已保存检查点（第 {epoch + 1} 轮）到 {args.model_path}", flush=True)

    # 保存模型权重
    torch.save(model.state_dict(), args.model_path)
    print(f"模型权重已保存到 {args.model_path}")
