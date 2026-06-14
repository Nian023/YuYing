"""
F5-TTS 声音克隆推理脚本
基于上海交通大学的 F5-TTS 模型，使用 zero-shot 方式进行声音克隆。

运行前请确保：
1. 已安装 F5-TTS 及其依赖（pip install -e .）
2. 已安装 PyTorch（CPU 或 CUDA 版本均可）
3. 模型权重会自动从 HuggingFace 下载（需网络连接）

使用方法：
    python run_inference.py
"""

import os
import sys
import json

# 添加 F5-TTS 源码路径
f5_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "F5-TTS-main", "src")
if f5_src not in sys.path:
    sys.path.insert(0, f5_src)

import torch
import soundfile as sf
from cached_path import cached_path
from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
    device as default_device,
)
from f5_tts.model import DiT

# ========================== 用户配置区域 ==========================

# 参考音频：用于声音克隆的样本音频（使用切割后的第一个片段或原始音频）
REF_AUDIO = r"E:\yuy\dataset\wavs\segment_000.wav"

# 参考音频对应的文本内容（必须与音频内容一致）
REF_TEXT = "大家好，我上学变得更快乐的张雪峰老师。就在上个月我也不知道我咋想的，就非得报一个全程马拉松比赛。"

# 待合成的文本文件路径
GEN_TEXT_FILE = r"E:\yuy\gen_text.txt"

# 输出音频文件路径
OUTPUT_WAV = r"E:\yuy\output_cloned_voice.wav"

# 推理参数（可根据需要调整）
NFE_STEP = 16              # 采样步数，越大质量越高但越慢（推荐 16-64）
CFG_STRENGTH = 2.0         # 分类器自由引导强度（推荐 1.5-3.0）
SWAY_SAMPLING_COEF = -1.0  # Sway Sampling 系数（保持默认即可）
SPEED = 1.0                # 语速倍率（1.0 为正常语速）
REMOVE_SILENCE = False     # 是否移除生成音频中的静音段

# 设备选择：优先 CUDA，其次 CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =================================================================


def main():
    print("=" * 60)
    print("F5-TTS 中文声音克隆推理")
    print("=" * 60)
    print(f"使用设备: {DEVICE}")
    print(f"参考音频: {REF_AUDIO}")
    print(f"合成文本文件: {GEN_TEXT_FILE}")
    print(f"输出文件: {OUTPUT_WAV}")
    print("-" * 60)

    # 读取待合成文本
    if not os.path.exists(GEN_TEXT_FILE):
        print(f"错误：待合成文本文件不存在: {GEN_TEXT_FILE}")
        sys.exit(1)

    with open(GEN_TEXT_FILE, "r", encoding="utf-8") as f:
        gen_text = f.read().strip()

    if not gen_text:
        print("错误：待合成文本为空")
        sys.exit(1)

    print(f"待合成文本长度: {len(gen_text)} 字符")
    print(f"文本预览: {gen_text[:60]}...")
    print("-" * 60)

    # 加载声码器（Vocoder）
    print("正在加载声码器...")
    vocoder = load_vocoder(vocoder_name="vocos", device=DEVICE)

    # 加载 F5-TTS 模型
    print("正在加载 F5-TTS 模型...")
    # 使用官方提供的预训练权重（会自动从 HuggingFace 下载）
    F5TTS_model_cfg = dict(
        dim=1024,
        depth=22,
        heads=16,
        ff_mult=2,
        text_dim=512,
        conv_layers=4,
    )
    ckpt_path = str(cached_path("hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"))
    ema_model = load_model(
        DiT,
        F5TTS_model_cfg,
        ckpt_path=ckpt_path,
        mel_spec_type="vocos",
        vocab_file="",
        ode_method="euler",
        use_ema=True,
        device=DEVICE,
    )
    print("模型加载完成")
    print("-" * 60)

    # 预处理参考音频和文本
    print("正在预处理参考音频...")
    ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(
        REF_AUDIO, REF_TEXT
    )

    # 执行推理
    print("正在生成语音，请稍候...")
    audio_segment, final_sample_rate, spectrogram = infer_process(
        ref_audio_processed,
        ref_text_processed,
        gen_text,
        ema_model,
        vocoder,
        mel_spec_type="vocos",
        target_rms=0.1,
        cross_fade_duration=0.15,
        nfe_step=NFE_STEP,
        cfg_strength=CFG_STRENGTH,
        sway_sampling_coef=SWAY_SAMPLING_COEF,
        speed=SPEED,
        fix_duration=None,
        device=DEVICE,
    )

    # 保存音频
    sf.write(OUTPUT_WAV, audio_segment, final_sample_rate)
    print(f"音频已保存: {OUTPUT_WAV}")
    print(f"采样率: {final_sample_rate} Hz")
    print(f"时长: {len(audio_segment) / final_sample_rate:.2f} 秒")

    # 可选：移除静音
    if REMOVE_SILENCE:
        print("正在移除静音...")
        remove_silence_for_generated_wav(OUTPUT_WAV)
        print("静音移除完成")

    print("=" * 60)
    print("声音克隆推理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
