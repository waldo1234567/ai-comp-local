import whisper
import os
ffmpeg_path = r"C:\Users\Waldo\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-essentials_build\bin"
os.environ["PATH"] += os.pathsep + ffmpeg_path
model = whisper.load_model("base")
audio_dir = "D:/wav_chunks"

with open("metadata.csv", "w", encoding="utf-8") as f:
    for filename in os.listdir(audio_dir):
        if filename.endswith(".wav"):
            result = model.transcribe(os.path.join(audio_dir, filename), fp16=False)
            f.write(f"{filename}|{result['text'].strip()}\n")
            print(f"Done: {filename}")