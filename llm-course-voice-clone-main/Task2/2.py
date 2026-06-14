import os
import re
import time
from openai import OpenAI

# ================= 配置区 =================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-6528f95fec5f4dcbac3ec7df8af6c24f")  # 替换为你的密钥
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"          # DeepSeek 对话模型
INPUT_MD = r"C:\Users\Administrator\PycharmProjects\pythonProject\output_transcript.md"
OUTPUT_MD = r"C:\Users\Administrator\PycharmProjects\pythonProject\output_transcript_zh.md"

# 翻译系统提示词（含优化要求）
SYSTEM_PROMPT = """
你是一位专业的英文学术课程翻译，尤其精通计算机科学和人工智能领域。
请将以下斯坦福大学 LLM 课程的文字稿，从英文翻译为流畅且专业的中文。
要求：
1. 严格保持原文的 Markdown 格式和时间戳 `**[MM:SS → MM:SS]**` 不变。
2. 术语统一：
   - LLM → 大语言模型
   - token → 词元 / 记（保留英文也欢迎）
   - prompt → 提示
   - fine-tuning → 微调
   - scaling laws → 缩放定律
   - emergent abilities → 涌现能力
   等其他专业术语需采用业内通用译法。
3. 文风优化：
   - 将口语化的填充词（如 you know, kind of, like, right?）适当删减或转化为自然中文口语。
   - 长难句按中文习惯拆分，保证语义清晰。
   - 保持授课者原意的教学口吻，避免过于书面化的死译。
4. 只输出翻译后的 Markdown 片段，不要添加任何额外解释。
"""

# 创建 OpenAI 客户端（适配 DeepSeek）
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL)

# ================= 主逻辑 =================
def split_segments(md_content: str):
    """
    将 Markdown 按段落切分，每个时间戳块作为一个独立单元。
    返回列表，每个元素为一个片段（包含时间戳行和文本行）。
    """
    # 使用正则按 "**[  " 开始的时间戳行作为分隔，简单但有效
    # 先保留标题和文件信息段
    segments = []
    lines = md_content.splitlines(keepends=True)
    current = []
    for line in lines:
        if re.match(r"^\*\*\[.+\]\*\*", line):  # 时间戳行，新段落开始
            if current:
                segments.append("".join(current))
            current = [line]
        else:
            if current:  # 紧跟时间戳后的文字
                current.append(line)
            else:
                # 在第一个时间戳之前的头部信息（标题、音频路径等）
                segments.append(line)
    if current:
        segments.append("".join(current))
    return segments

def translate_segment(text: str, retries=3):
    """调用 DeepSeek 翻译单个片段，失败自动重试"""
    for i in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text}
                ],
                temperature=0.3,   # 低随机性，保证术语稳定
                max_tokens=4096,
            )
            translated = response.choices[0].message.content
            return translated
        except Exception as e:
            print(f"翻译出错（第{i+1}次尝试）: {e}")
            time.sleep(2)
    # 如果全部失败，返回原文占位
    return f"[翻译失败] {text}"

def main():
    # 读取英文 MD
    with open(INPUT_MD, "r", encoding="utf-8") as f:
        content = f.read()

    # 切割段落
    parts = split_segments(content)

    # 翻译所有段落（头部信息直接保留，不需要翻译）
    translated_parts = []
    for i, part in enumerate(parts):
        if not re.match(r"^\*\*\[.+\]\*\*", part.strip()):
            # 非时间戳头部信息，原样保留
            translated_parts.append(part)
            print(f"跳过头部信息：{part[:50]}...")
        else:
            print(f"正在翻译第 {i+1}/{len(parts)} 段...")
            translated = translate_segment(part)
            translated_parts.append(translated)
            # 避免请求过快，DeepSeek 免费版有 RPM 限制
            time.sleep(0.5)

    # 合并写入输出文件
    final_md = "".join(translated_parts)
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(final_md)

    print(f"翻译完成！中文 MD 文件已保存至：{OUTPUT_MD}")

if __name__ == "__main__":
    main()