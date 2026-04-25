# Qwen3-ASR Local (Windows native)

Local Qwen3-ASR-0.6B inference on Windows without WSL/Docker, managed by `uv`.

Verified on **Windows 11 + RTX 3060 Laptop (6GB) + Python 3.12 + PyTorch 2.6.0+cu124**.
Model loads at ~1.46 GB VRAM, peak ~1.75 GB during inference.

## Setup

Prerequisites: NVIDIA GPU + driver supporting CUDA 12.4+, [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Clone and enter
git clone <this-repo> qwen3-asr && cd qwen3-asr

# 2. Install deps (uv auto-installs Python 3.12)
uv sync

# 3. Download model weights (~1.8 GB) — pick one
#    a) ModelScope (faster from Mainland China)
uv run modelscope download --model Qwen/Qwen3-ASR-0.6B --local_dir ./Qwen3-ASR-0.6B
#    b) HuggingFace
uv run huggingface-cli download Qwen/Qwen3-ASR-0.6B --local-dir ./Qwen3-ASR-0.6B
```

### Optional: redirect caches off your system drive

uv, HuggingFace, ModelScope and Torch each have their own caches that default to your
user profile (often C: on Windows). Override with environment variables before running:

```bash
export UV_CACHE_DIR=/d/cache/uv
export UV_PYTHON_INSTALL_DIR=/d/cache/uv-python
export HF_HOME=/d/cache/hf
export MODELSCOPE_CACHE=/d/cache/modelscope
export TORCH_HOME=/d/cache/torch
export PYTHONUTF8=1                 # so CJK output renders in Windows terminal
```

## Usage

```bash
# Single file
uv run python transcribe.py "C:/path/to/audio.wav"

# Multiple files
uv run python transcribe.py file1.mp3 file2.wav file3.m4a

# Force language (skip auto-detect)
uv run python transcribe.py audio.wav --language Chinese

# With word/char timestamps (downloads ForcedAligner-0.6B on first run, ~600 MB extra VRAM)
uv run python transcribe.py audio.wav --timestamps
```

Supported formats: `.wav`, `.flac`, `.ogg`, `.opus` (native), plus `.mp3`, `.m4a`, `.aac` and
anything else PyAV can decode.

## Notes

- **vLLM backend is not used** — vLLM has no native Windows support. The `transformers`
  backend is used instead, which is plenty fast for 0.6B on a single user workload.
- **No flash-attn** — Windows has no official wheel; not needed at this VRAM headroom.
- **Audio length** — `max_new_tokens=32768` covers up to ~20 minutes of dense speech in a
  single pass. For longer files split at silence first.
- **1.7B model** — borderline on 6 GB VRAM; 0.6B is recommended for this GPU class.
