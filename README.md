# maybe-lyrics

Neural lyrics synchronization CLI in Rust using **Mel-Band RoFormer (MBRoformer)** for vocal stem separation, **MMS-300M CTC Forced Aligner** (`onnx-community/mms-300m-1130-forced-aligner-ONNX`) & **OpenAI Whisper** (`whisper.cpp` + DTW) for word-level alignment, and **Apple Music / W3C TTML** for timed lyrics output.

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

By default, `maybe-lyrics` looks in `~/.local/share/maybe-lyrics/models/` (override via `MAYBE_LYRICS_MODELS_DIR` or `--roformer-model` / `--aligner-model` / `--whisper-model`), automatically preferring `melband_roformer_vocals_fp16.onnx` if present and falling back to `melband_roformer_vocals.onnx`:

- **MBRoformer ONNX** (`melband_roformer_vocals.onnx`):
  `https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx`
- **MMS-300M CTC Aligner ONNX** (`model_fp16.onnx`, recommended 20 ms forced aligner for Latin/romanized lyrics):
  `https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_fp16.onnx`
- **OpenAI Whisper GGML** (e.g. `ggml-large-v3-turbo.bin`, `ggml-base.en.bin`):
  `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin`

Example with `rdm` (or `curl` / `aria2c`):

```bash
mkdir -p ~/.local/share/maybe-lyrics/models
rdm https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx -o ~/.local/share/maybe-lyrics/models/melband_roformer_vocals.onnx
rdm https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_fp16.onnx -o ~/.local/share/maybe-lyrics/models/model_fp16.onnx
rdm https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin -o ~/.local/share/maybe-lyrics/models/ggml-large-v3-turbo.bin
```

#### Optional: FP16 MBRoformer conversion (recommended for 6-8 GiB GPUs)

The upstream FP32 MBRoformer ONNX graph allocates a single ~1.15 GiB attention buffer and ~470 MiB of weights, which can exceed free VRAM on 6 GiB GPUs (such as an RTX 4050 Laptop GPU). Converting only the transformer backbone to FP16 (~473 MiB total, keeping STFT/iSTFT and complex masking in FP32) cuts VRAM usage in half while preserving >67 dB SNR:

```bash
python3 scripts/convert_roformer_fp16.py
```

### 2. Synchronize lyrics to TTML
Guided alignment with known lyrics (supports plain `.txt` with optional `[Intro]`/`[Verse]`/`[Chorus]` headers as well as line-timed `.lrc` files; uses 20 ms MMS-300M CTC forced alignment automatically when `model_fp16.onnx` is present and lyrics are Latin/romanized, falling back to Whisper DTW for non-Latin scripts or when `--aligner whisper` is selected):

```bash
maybe-lyrics sync song.flac --lyrics lyrics.txt --output song.ttml --vocals-out vocals.wav
maybe-lyrics sync song.flac --lyrics lyrics.lrc --output song.ttml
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
