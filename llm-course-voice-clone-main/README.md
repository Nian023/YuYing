# LLM 课程音频处理与中文声音克隆项目

本项目完整实现了从英文课程音频到中文配音的端到端流程，涵盖语音识别、AI 翻译与优化、以及基于深度学习的个人声音克隆与语音合成。项目以斯坦福大学 CME 295《Transformer 与大语言模型》第一讲为处理对象，最终输出了带有个人声音特色的中文配音音频。

---

## 项目概述

整个项目分为三个核心阶段，对应三个 Task 目录：

| 阶段 | 任务 | 技术方案 | 输出 |
|------|------|---------|------|
| Task 1 | 英文音频转录 | OpenAI Whisper | 带时间戳的英文 Markdown 文字稿 |
| Task 2 | 翻译与文字优化 | DeepSeek API (deepseek-chat) | 优化后的中文 Markdown 文字稿 |
| Task 3 | 中文声音克隆与配音 | 上海交通大学 F5-TTS | 个人声音克隆后的 WAV 音频 |

---

## 目录结构

```
.
├── Task1/                          # 音频转录阶段
│   ├── 1.py                        # Whisper 转录脚本
│   └── output_transcript.md        # 英文原始文字稿（示例输出）
│
├── Task2/                          # 翻译优化阶段
│   ├── 2.py                        # DeepSeek 翻译脚本
│   └── output_transcript_zh.md     # 中文优化文字稿（示例输出）
│
├── Task3/                          # 声音克隆与配音阶段
│   ├── F5-TTS-main/                # F5-TTS 官方源码（子目录）
│   │   ├── src/f5_tts/             # 模型核心代码
│   │   ├── infer/                  # 推理相关文档
│   │   ├── train/                  # 训练相关文档
│   │   ├── pyproject.toml          # 项目依赖配置
│   │   └── README.md               # F5-TTS 官方说明
│   │
│   ├── dataset/                    # 个人声音训练数据
│   │   ├── wavs/                   # 录制的音频片段（10 段）
│   │   ├── metadata.csv            # 音频-文本对应表
│   │   └── prepare_data.py         # 数据集生成脚本
│   │
│   ├── gen_text.txt                # 待合成的中文文本（约 1000 字）
│   ├── output_cloned_voice.wav     # 最终配音输出（示例）
│   ├── run_finetune.py             # F5-TTS 微调脚本
│   ├── run_inference.py            # F5-TTS 推理脚本（完整版）
│   └── run_inference_safe.py       # F5-TTS 推理脚本（分批次安全版）
│
└── README.md                       # 本文件
```

---

## 环境要求

- **操作系统**: Windows / Linux / macOS
- **Python**: 3.9+
- **GPU**: NVIDIA GPU 推荐（CUDA 支持可大幅加速推理与微调）
- **显存**: 推理最低 4GB；微调建议 8GB+

### 主要依赖

```bash
# Task1: Whisper
pip install openai-whisper

# Task2: DeepSeek API
pip install openai

# Task3: F5-TTS
# 详见 Task3/F5-TTS-main/README.md，通常执行：
cd Task3/F5-TTS-main
pip install -e .
```

---

## 使用说明

### Task 1: 英文音频转录

使用 OpenAI Whisper 模型将课程音频转录为带时间戳的 Markdown 格式文字稿。

```bash
cd Task1
python 1.py
```

**脚本说明** (`1.py`):
- 加载 `whisper-medium` 模型（英文转录精度与速度的平衡选择）
- 自动识别音频语言为英语
- 输出每个句子的时间戳范围 `[HH:MM:SS → HH:MM:SS]`
- 生成 Markdown 文件便于后续阅读和翻译

**配置项**:
- `model = whisper.load_model("medium")` — 可根据硬件条件切换为 `tiny` / `base` / `small` / `large`
- `audio_path` — 修改为你的输入音频路径
- `output_md` — 修改为你的输出 Markdown 路径

---

### Task 2: 翻译与文字优化

调用 DeepSeek 大模型 API，将英文文字稿翻译为符合课程语境的中文，并进行口语化优化。

```bash
cd Task2
python 2.py
```

**脚本说明** (`2.py`):
- 按时间戳段落自动切分原文
- 逐段调用 DeepSeek API 翻译，失败自动重试（默认 3 次）
- 保留原始 Markdown 格式与时间戳不变
- 内置系统提示词（`SYSTEM_PROMPT`），要求：
  - 术语统一（LLM→大语言模型、token→词元、prompt→提示等）
  - 删减英文口语填充词（you know, kind of, like 等）
  - 长难句按中文习惯拆分，保持教学口吻

**配置项**:
- `DEEPSEEK_API_KEY` — 替换为你的 DeepSeek API 密钥
- `BASE_URL` — API 端点地址（默认 `https://api.deepseek.com`）
- `INPUT_MD` / `OUTPUT_MD` — 输入输出文件路径
- `temperature = 0.3` — 低温度保证术语翻译稳定
- `time.sleep(0.5)` — 控制请求速率，避免触发 RPM 限制

---

### Task 3: 中文声音克隆与配音

基于上海交通大学开源的 **F5-TTS** 模型，使用少量个人音频样本实现中文声音克隆，并合成最终配音。

#### 3.1 准备个人声音数据

录制 1-3 段个人中文音频（总时长约 2 分钟），放置于 `Task3/dataset/wavs/` 目录下。运行数据预处理脚本生成训练所需的 `metadata.csv`：

```bash
cd Task3/dataset
python prepare_data.py
```

`prepare_data.py` 会自动：
- 读取音频文件并计算总时长
- 按音频时长比例将完整文本分配给各音频片段
- 生成 `metadata.csv`（`audio_file|text` 格式）

#### 3.2 微调模型（可选）

如果希望进一步克隆个人音色，可对 F5-TTS 进行微调：

```bash
cd Task3
python run_finetune.py
```

**配置项** (`run_finetune.py`):
- `DATASET_PATH` — 数据集根目录（含 `metadata.csv` 和 `wavs/`）
- `DATASET_NAME` — 微调后的模型名称
- `BATCH_SIZE` — 根据显存调整（显存不足设为 1）
- `NUM_EPOCHS` — 训练轮数（数据少时可适当增大）

> **提示**: F5-TTS 的 zero-shot 能力已很强，少量数据下直接推理往往效果足够好，微调仅作为进阶选项。

#### 3.3 语音合成推理

将 Task2 翻译后的中文文本保存到 `gen_text.txt`，执行推理：

```bash
cd Task3
python run_inference.py
```

或如果内存/显存有限，使用分批次安全版本：

```bash
cd Task3
python run_inference_safe.py
```

**配置项** (`run_inference.py` 与 `run_inference_safe.py`):
- `REF_AUDIO` — 参考音频路径（用于音色克隆）
- `REF_TEXT` — 参考音频对应的准确文本（必须与音频内容一致）
- `GEN_TEXT_FILE` — 待合成的中文文本文件路径
- `OUTPUT_WAV` — 输出音频路径
- `NFE_STEP` — 采样步数（16~64，越大质量越高但越慢）
- `CFG_STRENGTH` — 分类器自由引导强度（1.5~3.0）
- `SPEED` — 语速倍率（1.0 为正常）

`run_inference_safe.py` 额外提供：
- `MAX_CHARS_PER_BATCH` — 每批次最大字符数，避免长文本导致内存溢出
- 自动按中文句读切分文本，批次间无缝拼接

---

## 技术细节

### Whisper 模型选择

| 模型 | 参数量 | 显存占用 | 适用场景 |
|------|--------|---------|---------|
| tiny | 39 M | ~1 GB | 快速测试 |
| base | 74 M | ~1 GB | 资源受限 |
| small | 244 M | ~2 GB | 平衡选择 |
| **medium** | **769 M** | **~5 GB** | **本项目选用，推荐** |
| large | 1550 M | ~10 GB | 最高精度 |

### F5-TTS 模型架构

F5-TTS 是上海交通大学开源的基于 **Flow Matching** 和 **Diffusion Transformer (DiT)** 的文本到语音（TTS）模型，特点包括：
- **Zero-shot 声音克隆**：仅需 10~15 秒参考音频即可克隆音色
- **高自然度**：采用流匹配训练目标，生成语音流畅自然
- **中文支持优秀**：训练数据包含大量中文语料，中文发音准确
- **实时因子高**：推理速度快，适合实际应用

模型配置（本项目使用的 `F5TTS_v1_Base`）：
- 维度 (dim): 1024
- 深度 (depth): 22
- 注意力头数 (heads): 16
- 预训练权重来源: HuggingFace `SWivid/F5-TTS`

---

## 输出示例

本项目以斯坦福大学 CME 295 第一讲为处理对象，最终输出如下：

- **英文原稿**: `Task1/output_transcript.md` — 完整英文转录，含精确时间戳
- **中文译稿**: `Task2/output_transcript_zh.md` — 经 DeepSeek 翻译与优化的中文稿，保留时间戳
- **配音音频**: `Task3/output_cloned_voice.wav` — 使用个人克隆声音朗读中文译稿的 WAV 文件（约 1000 字内容）

---

## 注意事项

1. **API 密钥安全**: 脚本中的 `DEEPSEEK_API_KEY` 为示例占位，请替换为自己的密钥，并避免将密钥提交到公开仓库。建议使用环境变量读取：
   ```python
   DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-key-here")
   ```

2. **路径配置**: 所有脚本中的绝对路径（如 `C:\Users\...` / `E:\yuy\...`）需根据你的实际环境修改。

3. **音频格式**: F5-TTS 参考音频建议使用 WAV 格式，采样率 24000Hz，单声道，音质清晰无噪声。

4. **参考文本准确性**: `REF_TEXT` 必须与 `REF_AUDIO` 的内容完全一致，否则会导致克隆音色失真或发音错误。

5. **虚拟环境**: 建议使用 Python 虚拟环境（venv / conda）管理依赖，避免包版本冲突。

---

## 相关资源

| 资源 | 链接 |
|------|------|
| OpenAI Whisper | https://github.com/openai/whisper |
| DeepSeek API | https://platform.deepseek.com |
| F5-TTS (上海交通大学) | https://github.com/SWivid/F5-TTS |
| 斯坦福大学 CME 295 | Stanford CME 295: Transformers and Large Language Models |

---

## 许可证

本项目中的原创脚本（`1.py`、`2.py`、`run_finetune.py`、`run_inference.py`、`run_inference_safe.py`、`prepare_data.py`）遵循 MIT 许可证。

F5-TTS 相关代码及模型权重遵循其官方许可证，详见 `Task3/F5-TTS-main/LICENSE`。

---

## 作者

本项目为个人学习与实践作品，旨在探索 AI 技术在音频处理、机器翻译与语音合成领域的综合应用。
