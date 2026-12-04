use std::path::PathBuf;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, LyricsError>;

#[derive(Debug, Error)]
pub enum LyricsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Audio decoding error: {0}")]
    AudioDecode(String),

    #[error("Audio resampling error: {0}")]
    AudioResample(String),

    #[error("WAV writing error: {0}")]
    WavWrite(#[from] hound::Error),

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("ONNX model schema mismatch: {0}")]
    ModelSchema(String),

    #[error("Model file not found at {path}: {hint}")]
    MissingModel { path: PathBuf, hint: String },

    #[error("Whisper error: {0}")]
    Whisper(String),

    #[error("TTML error: {0}")]
    Ttml(String),

    #[error("Lyrics alignment error: {0}")]
    Alignment(String),

    #[error("HTTP/model download error: {0}")]
    Download(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
}
