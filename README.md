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

### 1. Download models
Downloads `melband_roformer_vocals.onnx` (44.1 kHz stereo vocal separator) and Whisper GGML weights (`ggml-large-v3-turbo.bin` by default) into `~/.local/share/maybe-lyrics/models`:

```bash
maybe-lyrics download
# Or pick a smaller Whisper model:
maybe-lyrics download --whisper base.en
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
