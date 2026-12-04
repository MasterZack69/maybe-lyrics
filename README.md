# maybe-lyrics

Neural lyrics synchronization CLI in Rust using **Mel-Band RoFormer (MBRoformer)** for vocal stem separation, **OpenAI Whisper** (`whisper.cpp` + DTW) for word-level alignment, and **Apple Music / W3C TTML** for timed lyrics output.

## Nix Setup

```bash
# Enter the development shell (Rust, Cargo, ONNX Runtime, FFmpeg, Vulkan SDK, clang/cmake)
nix develop

# Build the release package
nix build

# Build with Vulkan GPU acceleration for Whisper
nix build .#vulkan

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

By default, `maybe-lyrics` looks in `~/.local/share/maybe-lyrics/models/` (override via `MAYBE_LYRICS_MODELS_DIR` or `--roformer-model` / `--whisper-model`):

- **MBRoformer ONNX** (`melband_roformer_vocals.onnx`):
  `https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx`
- **OpenAI Whisper GGML** (e.g. `ggml-large-v3-turbo.bin`, `ggml-base.en.bin`):
  `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin`

Example with `rdm` (or `curl` / `aria2c`):

```bash
mkdir -p ~/.local/share/maybe-lyrics/models
rdm https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx -o ~/.local/share/maybe-lyrics/models/melband_roformer_vocals.onnx
rdm https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin -o ~/.local/share/maybe-lyrics/models/ggml-large-v3-turbo.bin
```

### 2. Synchronize lyrics to TTML
Guided alignment with known lyrics (preserves exact lines, `[Intro]`/`[Verse]`/`[Chorus]` section parts, and supports translations/transliterations):

```bash
maybe-lyrics sync song.flac --lyrics lyrics.txt --output song.ttml --vocals-out vocals.wav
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
