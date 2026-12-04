use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use indicatif::{ProgressBar, ProgressStyle};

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

/// Returns the default directory for downloaded model weights.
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

/// Downloads a file atomically using a `.part` temporary file and a terminal progress bar.
pub fn download_file(url: &str, dest: &Path, label: &str, force: bool) -> Result<PathBuf> {
    if dest.exists() && !force {
        tracing::info!(path = %dest.display(), "Model already present, skipping download");
        return Ok(dest.to_path_buf());
    }

    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("maybe-lyrics/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| LyricsError::Download(format!("failed building HTTP client: {e}")))?;

    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| LyricsError::Download(format!("GET `{url}` failed: {e}")))?;

    if !resp.status().is_success() {
        return Err(LyricsError::Download(format!(
            "GET `{url}` returned HTTP {}",
            resp.status()
        )));
    }

    let total = resp.content_length().unwrap_or(0);
    let pb = if total > 0 {
        let pb = ProgressBar::new(total);
        pb.set_style(
            ProgressStyle::with_template(
                "{msg} [{elapsed_precise}] [{bar:32.green/white}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})",
            )
            .expect("valid template")
            .progress_chars("#>-"),
        );
        pb
    } else {
        ProgressBar::new_spinner()
    };
    pb.set_message(label.to_string());

    let part_path = dest.with_extension("part");
    let mut out = File::create(&part_path)?;
    let mut buf = vec![0u8; 64 * 1024];

    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| LyricsError::Download(format!("download stream error: {e}")))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        pb.inc(n as u64);
    }
    out.flush()?;
    drop(out);

    fs::rename(&part_path, dest)?;
    pb.finish_with_message(format!("{label} ready"));
    Ok(dest.to_path_buf())
}
