import os
import csv
import re
from pydub import AudioSegment

# Read the full text
text = """大家好，我上学变得更快乐的张雪峰老师。
就在上个月我也不知道我咋想的，就非得报一个全程马拉松比赛。
妈呀，42公里我到底能不能跑下来，我心里实在是没谱。
但是不管咱到时候能不能跑下来。
咱们态度得做到位。
咱平时得训练，看着没有跑步机。
咱平时在公司咱们就练起来。
看到吗？
就这个速度明显散步的速度每小时2公里，这个速度就是很轻松了？
我们可以在跑步机上做各种各样的事情全部耽误，
这个速度是每小时6公里，这就是我们传说中的快走。
平时大家你遛弯，可能还没有走我们这么快，
平时我们遛弯的速度是每小时5公里左右，这个是真真正正的快走，
十分钟走一公里，速度就算而不慢了，
这个叫做慢跑，每小时8公里。
你看我们可以扭着跑，
也可以看起来很认真的跑。
这个档次是每小时10公里，现在我可以称之为慢跑。
但是你要知道，当年我刚开始跑步的时候，这个。
组是很快的。
现在你们看到就是我平时训练的速度，每1小时12公里.
配速五分钟。
这个就是每。
小时14公里.
你就发现了。"""

# Remove newlines and normalize spaces
text = text.replace('\n', '').strip()

# Split into sentences roughly, preserving punctuation
parts = re.split(r'([。！？\.])', text)
segments = []
current = ""
for s in parts:
    current += s
    if s in '。！？.':
        segments.append(current)
        current = ""
if current:
    segments.append(current)

# Remove empty segments
segments = [s.strip() for s in segments if s.strip()]

script_dir = os.path.dirname(os.path.abspath(__file__))
audio_dir = os.path.join(script_dir, "wavs")
audio_files = sorted([f for f in os.listdir(audio_dir) if f.endswith('.wav')])

# Get duration of each audio file
audio_durations = []
for af in audio_files:
    path = os.path.join(audio_dir, af)
    audio = AudioSegment.from_file(path)
    audio_durations.append((af, len(audio)))

total_duration = sum(d for _, d in audio_durations)
total_text_len = sum(len(s) for s in segments)

# Distribute sentences sequentially by audio duration proportion
audio_text_pairs = []
seg_idx = 0

for af, duration in audio_durations:
    # Calculate target text length for this audio
    target_len = int(total_text_len * (duration / total_duration)) + 5
    current_text = ""
    while seg_idx < len(segments) and len(current_text) < target_len:
        current_text += segments[seg_idx]
        seg_idx += 1
    audio_text_pairs.append((af, current_text))

# If there are remaining segments, append to the last audio
if seg_idx < len(segments):
    af, txt = audio_text_pairs[-1]
    while seg_idx < len(segments):
        txt += segments[seg_idx]
        seg_idx += 1
    audio_text_pairs[-1] = (af, txt)

# Ensure every audio has at least something (copy from nearest previous if empty)
for i in range(len(audio_text_pairs)):
    if not audio_text_pairs[i][1]:
        for j in range(i - 1, -1, -1):
            if audio_text_pairs[j][1]:
                audio_text_pairs[i] = (audio_text_pairs[i][0], audio_text_pairs[j][1])
                break

# Write CSV
csv_path = os.path.join(script_dir, "metadata.csv")
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f, delimiter='|')
    writer.writerow(['audio_file', 'text'])
    for audio_file, text_content in audio_text_pairs:
        abs_path = os.path.join(audio_dir, audio_file)
        writer.writerow([abs_path, text_content])

print(f"CSV written to {csv_path}")
for af, txt in audio_text_pairs:
    print(f"{af}: {txt[:50]}...")
