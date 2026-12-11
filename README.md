# maybe-lyrics

Neural lyrics synchronization CLI in Rust using **Mel-Band RoFormer (MBRoformer)** for vocal stem separation, **Qwen3-ForcedAligner-0.6B** (`monun/Qwen3-ForcedAligner-0.6B-ONNX-W8A16`), **MMS-300M CTC Forced Aligner** (`onnx-community/mms-300m-1130-forced-aligner-ONNX`), & **OpenAI Whisper** (`whisper.cpp` + DTW) for word-level alignment, and **Apple Music / W3C TTML** for timed lyrics output.

## Nix Setup

```bash
# Enter the development shell (Rust, Cargo, ONNX Runtime, FFmpeg, Vulkan SDK, clang/cmake)
nix develop

# Build the release package
nix build

# Build with Vulkan GPU acceleration for Whisper
nix build .#vulkan

# Build with full NVIDIA CUDA acceleration (MBRoformer ONNX CUDA + Whisper CUDA)
nix build .#cuda

# Run full flake checks (cargo test + clippy)
nix flake check
```

## Usage

### 1. Fetch model weights (with your own download manager)

Inspect the expected local paths, availability status, and upstream Hugging Face URLs:

```bash
maybe-lyrics models
# Or list every supported Whisper preset:
maybe-lyrics models --all
```

By default, `maybe-lyrics` looks in `~/.local/share/maybe-lyrics/models/` (override via `MAYBE_LYRICS_MODELS_DIR` or `--roformer-model` / `--qwen3-aligner-dir` / `--aligner-model` / `--whisper-model`, or environment variables `MAYBE_LYRICS_ROFORMER_MODEL` / `MAYBE_LYRICS_QWEN3_ALIGNER_DIR` / `MAYBE_LYRICS_ALIGNER_MODEL` / `MAYBE_LYRICS_WHISPER_MODEL`), automatically preferring `melband_roformer_vocals_fp16.onnx` if present and falling back to `melband_roformer_vocals.onnx`:

- **MBRoformer ONNX** (`melband_roformer_vocals.onnx`):
  `https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx`
- **Qwen3-ForcedAligner-0.6B W8A16 ONNX** (recommended 80 ms frame / subframe-refined aligner, placed inside `~/.local/share/maybe-lyrics/models/qwen3-forced-aligner/`):
  Base URL: `https://huggingface.co/monun/Qwen3-ForcedAligner-0.6B-ONNX-W8A16/resolve/main`
  Required files: `forced_aligner.onnx`, `forced_aligner.onnx.data`, `vocab.json`, `merges.txt`
- **MMS-300M CTC Aligner ONNX** (`model_fp16.onnx`, 20 ms forced aligner for Latin/romanized lyrics and fast CTC hints in `--aligner auto`):
  `https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_fp16.onnx`
- **OpenAI Whisper GGML** (e.g. `ggml-large-v3-turbo.bin`, `ggml-base.en.bin`):
  `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin`

Example with `rdm` (or `curl` / `aria2c`):

```bash
mkdir -p ~/.local/share/maybe-lyrics/models/qwen3-forced-aligner
rdm https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx -o ~/.local/share/maybe-lyrics/models/melband_roformer_vocals.onnx
for f in forced_aligner.onnx forced_aligner.onnx.data vocab.json merges.txt; do
  rdm "https://huggingface.co/monun/Qwen3-ForcedAligner-0.6B-ONNX-W8A16/resolve/main/$f" -o ~/.local/share/maybe-lyrics/models/qwen3-forced-aligner/"$f"
done
rdm https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_fp16.onnx -o ~/.local/share/maybe-lyrics/models/model_fp16.onnx
rdm https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin -o ~/.local/share/maybe-lyrics/models/ggml-large-v3-turbo.bin
```

#### Optional: FP16 MBRoformer conversion (recommended for 6-8 GiB GPUs)

The upstream FP32 MBRoformer ONNX graph allocates a single ~1.15 GiB attention buffer and ~470 MiB of weights, which can exceed free VRAM on 6 GiB GPUs (such as an RTX 4050 Laptop GPU). Converting only the transformer backbone to FP16 (~473 MiB total, keeping STFT/iSTFT and complex masking in FP32) cuts VRAM usage in half while preserving >67 dB SNR:

```bash
python3 scripts/convert_roformer_fp16.py
```

### 2. Synchronize lyrics to TTML
Guided alignment with known lyrics (supports plain `.txt` with optional `[Intro]`/`[Verse]`/`[Chorus]` headers as well as line-timed `.lrc` files). By default (`--aligner auto`), supported lyrics use `Qwen3-ForcedAligner-0.6B` (paired with fast MMS-300M CTC guidance anchors when `model_fp16.onnx` is also present for Latin/romanized lyrics), falling back to MMS-300M CTC or Whisper DTW; pass `--aligner qwen3`, `--aligner mms`, or `--aligner whisper` to require a specific backend:

```bash
maybe-lyrics sync song.flac --lyrics lyrics.txt --output song.ttml --vocals-out vocals.wav
maybe-lyrics sync song.flac --lyrics lyrics.lrc --output song.ttml
maybe-lyrics sync song.flac --lyrics lyrics.lrc --aligner qwen3 --output song.ttml
```

Automatic transcription + word-level TTML (when no `--lyrics` file is provided):

```bash
maybe-lyrics sync song.mp3 --language en --output song.ttml
```

With companion translations/transliterations and credits:

```bash
maybe-lyrics sync song.flac \
  --lyrics lyrics_ko.txt \
  --language ko \
  --translation en-US=lyrics_en.txt \
  --transliteration ko-Latn=lyrics_romaji.txt \
  --songwriter "Writer Name" \
  --output song.ttml
```

### 3. Validate TTML

```bash
maybe-lyrics validate song.ttml
```
