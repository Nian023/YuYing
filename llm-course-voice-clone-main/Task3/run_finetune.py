"""
F5-TTS 声音克隆微调脚本
基于上海交通大学的 F5-TTS 模型，使用少量数据微调以更好地克隆目标声音。

运行前请确保：
1. 已安装 F5-TTS 及其依赖（pip install -e .）
2. 已安装 PyTorch（推荐 CUDA 版本以加速训练）
3. 已准备好训练数据（dataset/metadata.csv + dataset/wavs/*.wav）

使用方法：
    python run_finetune.py

注意：
- 微调需要较高的显存（建议至少 8GB GPU 显存）
- 如果显存不足，可以调小 batch_size 和 max_samples
- 2 分钟的训练数据属于极少数据微调，效果可能有限
- 对于 F5-TTS，通常 zero-shot 推理已能取得不错的效果
"""

import os
import sys

# 添加 F5-TTS 源码路径
f5_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "F5-TTS-main", "src")
if f5_src not in sys.path:
    sys.path.insert(0, f5_src)

import torch
from f5_tts.train.finetune_cli import main as finetune_main

# ========================== 用户配置区域 ==========================

# 数据集路径（包含 metadata.csv 和 wavs/ 子目录）
DATASET_PATH = r"E:\yuy\dataset"

# 数据集名称（用于保存检查点）
DATASET_NAME = "zhangxuefeng_clone"

# 预训练模型路径（None 表示自动下载官方 Base 模型）
PRETRAIN_CKPT = None

# 训练超参数
BATCH_SIZE = 2          # 如果显存不足请调小（如 1）
MAX_SAMPLES = 16        # 每步最大采样数
LEARNING_RATE = 1e-5    # 学习率
NUM_EPOCHS = 100        # 训练轮数（数据少可以多轮）
SAVE_EVERY = 50         # 每多少步保存一次

# 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =================================================================


def main():
    print("=" * 60)
    print("F5-TTS 声音克隆微调")
    print("=" * 60)
    print(f"使用设备: {DEVICE}")
    print(f"数据集路径: {DATASET_PATH}")
    print(f"数据集名称: {DATASET_NAME}")
    print("-" * 60)

    # 构建参数列表传递给 finetune_cli
    args = [
        "--dataset_name", DATASET_NAME,
        "--dataset_path", DATASET_PATH,
        "--batch_size", str(BATCH_SIZE),
        "--max_samples", str(MAX_SAMPLES),
        "--learning_rate", str(LEARNING_RATE),
        "--num_epochs", str(NUM_EPOCHS),
        "--save_every", str(SAVE_EVERY),
        "--finetune",
    ]

    if PRETRAIN_CKPT:
        args.extend(["--pretrain", PRETRAIN_CKPT])

    # 覆盖 sys.argv 并调用 finetune 主函数
    original_argv = sys.argv
    sys.argv = ["finetune_cli.py"] + args

    try:
        finetune_main()
    finally:
        sys.argv = original_argv

    print("=" * 60)
    print("微调完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
