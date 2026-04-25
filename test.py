"""Smoke test for Qwen3-ASR-0.6B local inference."""
import torch
from qwen_asr import Qwen3ASRModel

MODEL_PATH = "./Qwen3-ASR-0.6B"

print(f"Loading model from {MODEL_PATH} ...")
model = Qwen3ASRModel.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_inference_batch_size=1,
    max_new_tokens=256,
)
print("Model loaded. VRAM in use:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

samples = [
    ("https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_zh.wav", "Chinese"),
    ("https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav", "English"),
]

for url, lang in samples:
    print(f"\n--- {lang} ---\n{url}")
    results = model.transcribe(audio=url, language=None)
    print("detected language:", results[0].language)
    print("text:", results[0].text)

print("\nPeak VRAM:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
