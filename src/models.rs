use std::path::{Path, PathBuf};

use crate::error::{LyricsError, Result};

pub const ROFORMER_MODEL_FILENAME: &str = "melband_roformer_vocals.onnx";
pub const ROFORMER_FP16_MODEL_FILENAME: &str = "melband_roformer_vocals_fp16.onnx";
pub const ROFORMER_MODEL_URL: &str = "https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx";

pub const MMS_ALIGNER_FP16_MODEL_FILENAME: &str = "mms-300m-1130-forced-aligner_fp16.onnx";
pub const MMS_ALIGNER_MODEL_FILENAME: &str = "model_fp16.onnx";
pub const MMS_ALIGNER_CANDIDATE_FILENAMES: &[&str] = &[
    MMS_ALIGNER_FP16_MODEL_FILENAME,
    "model_fp16.onnx",
    "mms-300m-1130-forced-aligner.onnx",
    "model.onnx",
    "model.fp32.onnx",
    "mms-300m-1130-forced-aligner_int8.onnx",
    "model_int8.onnx",
    "model.q8.onnx",
];
pub const MMS_ALIGNER_MODEL_URL: &str = "https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_fp16.onnx";

pub fn resolve_mms_aligner_model_in_dir(dir: &Path) -> PathBuf {
    for name in MMS_ALIGNER_CANDIDATE_FILENAMES {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return candidate;
        }
    }
    dir.join(MMS_ALIGNER_MODEL_FILENAME)
}

pub fn default_mms_aligner_model_path() -> PathBuf {
    resolve_mms_aligner_model_in_dir(&default_models_dir())
}

pub fn missing_mms_aligner_hint(expected_path: &Path) -> String {
    format!(
        "MMS-300M CTC aligner ONNX model not found at `{}`.\n\
         Download the FP16 ONNX model manually (recommended for CUDA GPUs, ~602 MiB):\n  \
           {MMS_ALIGNER_MODEL_URL}\n\
         and save it to:\n  \
           {}\n\
         Or pass `--aligner-model <PATH>` / set `MAYBE_LYRICS_ALIGNER_MODEL`.",
        expected_path.display(),
        expected_path.display()
    )
}

pub const QWEN3_ALIGNER_DIRNAME: &str = "qwen3-forced-aligner";
pub const QWEN3_ALIGNER_MODEL_FILENAME: &str = "forced_aligner.onnx";
pub const QWEN3_ALIGNER_DATA_FILENAME: &str = "forced_aligner.onnx.data";
pub const QWEN3_ALIGNER_VOCAB_FILENAME: &str = "vocab.json";
pub const QWEN3_ALIGNER_MERGES_FILENAME: &str = "merges.txt";
pub const QWEN3_ALIGNER_BASE_URL: &str =
    "https://huggingface.co/monun/Qwen3-ForcedAligner-0.6B-ONNX-W8A16/resolve/main";

pub fn qwen3_aligner_assets_present(dir: &Path) -> bool {
    [
        QWEN3_ALIGNER_MODEL_FILENAME,
        QWEN3_ALIGNER_DATA_FILENAME,
        QWEN3_ALIGNER_VOCAB_FILENAME,
        QWEN3_ALIGNER_MERGES_FILENAME,
    ]
    .iter()
    .all(|name| dir.join(name).is_file())
}

pub fn resolve_qwen3_aligner_dir_in_dir(dir: &Path) -> PathBuf {
    let sub = dir.join(QWEN3_ALIGNER_DIRNAME);
    if qwen3_aligner_assets_present(&sub) {
        return sub;
    }
    if qwen3_aligner_assets_present(dir) {
        return dir.to_path_buf();
    }
    sub
}

pub fn default_qwen3_aligner_dir() -> PathBuf {
    resolve_qwen3_aligner_dir_in_dir(&default_models_dir())
}

pub fn missing_qwen3_aligner_hint(expected_dir: &Path) -> String {
    format!(
        "Qwen3-ForcedAligner-0.6B W8A16 ONNX assets not found cleanly under `{}`.\n\
         Download all 4 files into `{}`:\n  \
           {QWEN3_ALIGNER_BASE_URL}/{QWEN3_ALIGNER_MODEL_FILENAME}\n  \
           {QWEN3_ALIGNER_BASE_URL}/{QWEN3_ALIGNER_DATA_FILENAME}\n  \
           {QWEN3_ALIGNER_BASE_URL}/{QWEN3_ALIGNER_VOCAB_FILENAME}\n  \
           {QWEN3_ALIGNER_BASE_URL}/{QWEN3_ALIGNER_MERGES_FILENAME}\n\
         Or pass `--qwen3-aligner-dir <DIR>` / set `MAYBE_LYRICS_QWEN3_ALIGNER_DIR`.",
        expected_dir.display(),
        expected_dir.display(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperModelKind {
    Tiny,
    TinyEn,
    Base,
    BaseEn,
    Small,
    SmallEn,
    Medium,
    MediumEn,
    LargeV1,
    LargeV2,
    LargeV3,
    LargeV3Turbo,
}

impl WhisperModelKind {
    pub const ALL: [Self; 12] = [
        Self::Tiny,
        Self::TinyEn,
        Self::Base,
        Self::BaseEn,
        Self::Small,
        Self::SmallEn,
        Self::Medium,
        Self::MediumEn,
        Self::LargeV1,
        Self::LargeV2,
        Self::LargeV3,
        Self::LargeV3Turbo,
    ];

    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tiny" => Ok(Self::Tiny),
            "tiny.en" => Ok(Self::TinyEn),
            "base" => Ok(Self::Base),
            "base.en" => Ok(Self::BaseEn),
            "small" => Ok(Self::Small),
            "small.en" => Ok(Self::SmallEn),
            "medium" => Ok(Self::Medium),
            "medium.en" => Ok(Self::MediumEn),
            "large-v1" | "large" => Ok(Self::LargeV1),
            "large-v2" => Ok(Self::LargeV2),
            "large-v3" => Ok(Self::LargeV3),
            "large-v3-turbo" | "turbo" => Ok(Self::LargeV3Turbo),
            other => Err(LyricsError::InvalidArgument(format!(
                "unknown Whisper model `{other}`; expected one of: tiny, tiny.en, base, base.en, small, small.en, medium, medium.en, large-v1, large-v2, large-v3, large-v3-turbo"
            ))),
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::TinyEn => "tiny.en",
            Self::Base => "base",
            Self::BaseEn => "base.en",
            Self::Small => "small",
            Self::SmallEn => "small.en",
            Self::Medium => "medium",
            Self::MediumEn => "medium.en",
            Self::LargeV1 => "large-v1",
            Self::LargeV2 => "large-v2",
            Self::LargeV3 => "large-v3",
            Self::LargeV3Turbo => "large-v3-turbo",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::Tiny => "ggml-tiny.bin",
            Self::TinyEn => "ggml-tiny.en.bin",
            Self::Base => "ggml-base.bin",
            Self::BaseEn => "ggml-base.en.bin",
            Self::Small => "ggml-small.bin",
            Self::SmallEn => "ggml-small.en.bin",
            Self::Medium => "ggml-medium.bin",
            Self::MediumEn => "ggml-medium.en.bin",
            Self::LargeV1 => "ggml-large-v1.bin",
            Self::LargeV2 => "ggml-large-v2.bin",
            Self::LargeV3 => "ggml-large-v3.bin",
            Self::LargeV3Turbo => "ggml-large-v3-turbo.bin",
        }
    }

    pub fn url(self) -> String {
        format!(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
            self.filename()
        )
    }
}

/// Returns the default directory where `maybe-lyrics` looks for model weights.
pub fn default_models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("MAYBE_LYRICS_MODELS_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }

    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("maybe-lyrics")
        .join("models")
}

pub fn default_roformer_fp16_model_path() -> PathBuf {
    default_models_dir().join(ROFORMER_FP16_MODEL_FILENAME)
}

pub fn default_roformer_fp32_model_path() -> PathBuf {
    default_models_dir().join(ROFORMER_MODEL_FILENAME)
}

/// Resolves the default MBRoformer ONNX path, preferring `melband_roformer_vocals_fp16.onnx` if present.
pub fn resolve_roformer_model_in_dir(dir: &Path) -> PathBuf {
    let fp16 = dir.join(ROFORMER_FP16_MODEL_FILENAME);
    if fp16.is_file() {
        fp16
    } else {
        dir.join(ROFORMER_MODEL_FILENAME)
    }
}

pub fn default_roformer_model_path() -> PathBuf {
    resolve_roformer_model_in_dir(&default_models_dir())
}

pub fn default_whisper_model_path(kind: WhisperModelKind) -> PathBuf {
    default_models_dir().join(kind.filename())
}

pub fn missing_roformer_hint(dest: &Path) -> String {
    format!(
        "Download `{ROFORMER_MODEL_URL}` and save it to `{}` (or convert to `{}` via `scripts/convert_roformer_fp16.py` for 6-8 GiB GPUs, or pass `--roformer-model <PATH>`). Run `maybe-lyrics models` for URLs and paths.",
        dest.display(),
        ROFORMER_FP16_MODEL_FILENAME
    )
}

pub fn missing_whisper_hint(dest: &Path, preset: Option<WhisperModelKind>) -> String {
    match preset {
        Some(kind) => format!(
            "Download `{}` and save it to `{}` (or pass `--whisper-model <PATH>`). Run `maybe-lyrics models` for all presets.",
            kind.url(),
            dest.display()
        ),
        None => format!(
            "Place a Whisper GGML model at `{}` (or pass `--whisper-model <PATH>`). Run `maybe-lyrics models` for URLs and paths.",
            dest.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_fp16_roformer_model_when_present() {
        let dir =
            std::env::temp_dir().join(format!("maybe_lyrics_models_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let fp32 = dir.join(ROFORMER_MODEL_FILENAME);
        std::fs::write(&fp32, b"fp32").unwrap();
        assert_eq!(resolve_roformer_model_in_dir(&dir), fp32);

        let fp16 = dir.join(ROFORMER_FP16_MODEL_FILENAME);
        std::fs::write(&fp16, b"fp16").unwrap();
        assert_eq!(resolve_roformer_model_in_dir(&dir), fp16);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_mms_aligner_candidates_preferring_fp16() {
        let dir =
            std::env::temp_dir().join(format!("maybe_lyrics_mms_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let int8 = dir.join("model_int8.onnx");
        std::fs::write(&int8, b"int8").unwrap();
        assert_eq!(resolve_mms_aligner_model_in_dir(&dir), int8);

        let hf_fp16 = dir.join("model_fp16.onnx");
        std::fs::write(&hf_fp16, b"fp16").unwrap();
        assert_eq!(resolve_mms_aligner_model_in_dir(&dir), hf_fp16);

        let named_fp16 = dir.join(MMS_ALIGNER_FP16_MODEL_FILENAME);
        std::fs::write(&named_fp16, b"named_fp16").unwrap();
        assert_eq!(resolve_mms_aligner_model_in_dir(&dir), named_fp16);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_qwen3_aligner_dir_checking_required_assets() {
        let dir =
            std::env::temp_dir().join(format!("maybe_lyrics_qwen3_test_{}", std::process::id()));
        let sub = dir.join(QWEN3_ALIGNER_DIRNAME);
        std::fs::create_dir_all(&sub).unwrap();

        assert!(!qwen3_aligner_assets_present(&sub));
        for name in [
            QWEN3_ALIGNER_MODEL_FILENAME,
            QWEN3_ALIGNER_DATA_FILENAME,
            QWEN3_ALIGNER_VOCAB_FILENAME,
            QWEN3_ALIGNER_MERGES_FILENAME,
        ] {
            std::fs::write(sub.join(name), b"test").unwrap();
        }
        assert!(qwen3_aligner_assets_present(&sub));
        assert_eq!(resolve_qwen3_aligner_dir_in_dir(&dir), sub);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
