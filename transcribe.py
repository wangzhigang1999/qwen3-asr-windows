"""CLI: transcribe one or more local audio files with Qwen3-ASR-0.6B.

Usage:
  uv run python transcribe.py path\\to\\audio.wav
  uv run python transcribe.py file1.mp3 file2.wav --language Chinese
  uv run python transcribe.py audio.wav --timestamps
"""
import argparse
import sys
from pathlib import Path

import av
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

MODEL_PATH = "./Qwen3-ASR-0.6B"

# Formats soundfile can read directly; everything else gets decoded by PyAV.
NATIVE_EXTS = {".wav", ".flac", ".ogg", ".oga", ".opus"}


def decode_with_av(path: str) -> tuple[np.ndarray, int]:
    container = av.open(path)
    stream = container.streams.audio[0]
    sr = stream.rate
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
    samples: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            samples.append(resampled.to_ndarray().flatten())
    for resampled in resampler.resample(None):
        samples.append(resampled.to_ndarray().flatten())
    container.close()
    return np.concatenate(samples).astype(np.float32), sr


def load_audio(path: str):
    ext = Path(path).suffix.lower()
    if ext in NATIVE_EXTS:
        return path
    return decode_with_av(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", help="Local audio file path(s)")
    parser.add_argument(
        "--language",
        default=None,
        help="Force a language, e.g. Chinese / English. Default: auto-detect",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Return word/char-level timestamps (needs forced aligner ~600MB extra VRAM)",
    )
    args = parser.parse_args()

    audio_inputs = []
    display_names = []
    for p in args.audio:
        path = Path(p)
        if not path.exists():
            print(f"[error] file not found: {p}", file=sys.stderr)
            return 2
        resolved = str(path.resolve())
        display_names.append(resolved)
        audio_inputs.append(load_audio(resolved))

    print(f"Loading model from {MODEL_PATH} ...")
    kwargs = dict(
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=32768,
    )
    if args.timestamps:
        kwargs["forced_aligner"] = "Qwen/Qwen3-ForcedAligner-0.6B"
        kwargs["forced_aligner_kwargs"] = dict(
            dtype=torch.bfloat16, device_map="cuda:0"
        )
    model = Qwen3ASRModel.from_pretrained(MODEL_PATH, **kwargs)
    print(
        "Model loaded. VRAM:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB",
    )

    results = model.transcribe(
        audio=audio_inputs,
        language=args.language,
        return_time_stamps=args.timestamps,
    )

    for path, r in zip(display_names, results):
        print(f"\n=== {path} ===")
        print(f"language: {r.language}")
        print(f"text: {r.text}")
        if args.timestamps and r.time_stamps:
            print("timestamps (first 5):")
            for ts in r.time_stamps[0][:5]:
                print(f"  {ts.start_time:.2f}s - {ts.end_time:.2f}s : {ts.text}")

    print(
        "\nPeak VRAM:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GB",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
