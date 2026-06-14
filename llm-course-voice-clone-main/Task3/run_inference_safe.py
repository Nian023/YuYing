"""
F5-TTS 声音克隆推理脚本（内存安全版本）
分批次推理，避免内存溢出
"""

import os
import sys
import json
import re

# 添加 F5-TTS 源码路径
f5_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "F5-TTS-main", "src")
if f5_src not in sys.path:
    sys.path.insert(0, f5_src)

import torch
import numpy as np
from cached_path import cached_path
from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
)
from f5_tts.model import DiT

# ========================== 用户配置区域 ==========================

REF_AUDIO = r"E:\yuy\dataset\wavs\segment_000.wav"
REF_TEXT = "大家好，我上学变得更快乐的张雪峰老师。就在上个月我也不知道我咋想的，就非得报一个全程马拉松比赛。"
GEN_TEXT_FILE = r"E:\yuy\gen_text.txt"
OUTPUT_WAV = r"E:\yuy\output_cloned_voice.wav"

NFE_STEP = 16
CFG_STRENGTH = 2.0
SWAY_SAMPLING_COEF = -1.0
SPEED = 1.0
DEVICE = "cpu"

# 每批最大字符数（手动设置，避免自动计算过大）
MAX_CHARS_PER_BATCH = 80

# =================================================================


def split_text_into_batches(text, max_chars=80):
    """按句子分割文本为批次，保留原始标点和空格，确保可精确还原"""
    batches = []
    current_batch = ""
    current_bytes = 0
    # Find all sentences including trailing whitespace
    pattern = re.compile(r"[^。！？.!?]*[。！？.!?]\s*")
    sentences = pattern.findall(text)
    # Check if there's remaining text after last match
    last_end = 0
    for m in pattern.finditer(text):
        last_end = m.end()
    remaining = text[last_end:]
    if remaining:
        sentences.append(remaining)

    for sent in sentences:
        if not sent.strip():
            continue
        sent_bytes = len(sent.encode("utf-8"))
        if current_bytes + sent_bytes <= max_chars:
            current_batch += sent
            current_bytes += sent_bytes
        else:
            if current_batch:
                batches.append(current_batch)
            current_batch = sent
            current_bytes = sent_bytes
    if current_batch:
        batches.append(current_batch)
    return batches


def main():
    print("=" * 60)
    print("F5-TTS 中文声音克隆推理（内存安全版本）")
    print("=" * 60)
    print(f"使用设备: {DEVICE}")
    print(f"参考音频: {REF_AUDIO}")
    print(f"合成文本文件: {GEN_TEXT_FILE}")
    print(f"输出文件: {OUTPUT_WAV}")
    print("-" * 60)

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

    # 加载声码器
    print("正在加载声码器...")
    vocoder = load_vocoder(vocoder_name="vocos", device=DEVICE)
    print("声码器加载完成")

    # 加载 F5-TTS 模型
    print("正在加载 F5-TTS 模型...")
    F5TTS_model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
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
    ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(REF_AUDIO, REF_TEXT)
    print("预处理完成")
    print("-" * 60)

    # 分批次处理
    batches = split_text_into_batches(gen_text, MAX_CHARS_PER_BATCH)
    print(f"文本已分为 {len(batches)} 个批次进行推理")
    for i, b in enumerate(batches):
        print(f"  批次 {i+1}: {len(b)} 字符")
    print("-" * 60)

    # 逐批推理并收集音频
    all_waves = []
    final_sample_rate = 24000
    for i, batch_text in enumerate(batches):
        print(f"\n正在推理批次 {i+1}/{len(batches)}...")
        try:
            audio_segment, final_sample_rate, _ = infer_process(
                ref_audio_processed,
                ref_text_processed,
                batch_text,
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
            all_waves.append(audio_segment)
            print(f"  批次 {i+1} 完成，时长: {len(audio_segment) / final_sample_rate:.2f} 秒")
        except Exception as e:
            print(f"  批次 {i+1} 失败: {e}")
            import traceback
            traceback.print_exc()

    # 合并所有音频（numpy 拼接）
    if all_waves:
        print("\n正在合并所有批次音频...")
        combined = np.concatenate(all_waves)
        # 使用 soundfile 保存
        import soundfile as sf
        sf.write(OUTPUT_WAV, combined, final_sample_rate)
        print(f"音频已保存: {OUTPUT_WAV}")
        print(f"采样率: {final_sample_rate} Hz")
        print(f"总时长: {len(combined) / final_sample_rate:.2f} 秒")
    else:
        print("没有生成任何音频")

    print("=" * 60)
    print("声音克隆推理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
