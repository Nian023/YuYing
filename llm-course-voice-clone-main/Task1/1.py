import whisper
from datetime import timedelta

# 1. 加载模型（tiny/base/small/medium/large，越大约占用资源但越准）
model = whisper.load_model("medium")  # 英文转录 medium 已足够好

# 2. 转录音频（不指定语言，让模型自动识别为英语）
audio_path = r"C:\Users\Administrator\PycharmProjects\pythonProject\output.m4a"
result = model.transcribe(audio_path, verbose=True)

# 3. 生成带时间戳的 Markdown 内容
md_lines = ["# 课程讲解原始文字（英文）\n"]
md_lines.append(f"**音频文件**：`{audio_path}`\n")
md_lines.append("---\n")

for segment in result["segments"]:
    start = str(timedelta(seconds=int(segment["start"])))
    end = str(timedelta(seconds=int(segment["end"])))
    text = segment["text"].strip()
    md_lines.append(f"**[{start} → {end}]**  {text}\n\n")

# 4. 写入 MD 文件
output_md = r"C:\Users\Administrator\PycharmProjects\pythonProject\output_transcript.md"
with open(output_md, "w", encoding="utf-8") as f:
    f.writelines(md_lines)

print(f"转录完成！Markdown 文件已保存至：{output_md}")