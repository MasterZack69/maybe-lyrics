use std::path::{Path, PathBuf};

use crate::error::{LyricsError, Result};

pub const ROFORMER_MODEL_FILENAME: &str = "melband_roformer_vocals.onnx";
pub const ROFORMER_MODEL_URL: &str = "https://huggingface.co/smank/mel-band-roformer-vocals-onnx/resolve/main/melband_roformer_vocals.onnx";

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

pub fn default_roformer_model_path() -> PathBuf {
    default_models_dir().join(ROFORMER_MODEL_FILENAME)
}

pub fn default_whisper_model_path(kind: WhisperModelKind) -> PathBuf {
    default_models_dir().join(kind.filename())
}

pub fn missing_roformer_hint(dest: &Path) -> String {
    format!(
        "Download `{ROFORMER_MODEL_URL}` and save it to `{}` (or pass `--roformer-model <PATH>`). Run `maybe-lyrics models` for URLs and paths.",
        dest.display()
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
