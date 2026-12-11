use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use maybe_lyrics::align::{
    align_parsed_lyrics_to_whisper, group_words_into_divs, parse_companion_lines,
    parse_lyrics_document,
};
use maybe_lyrics::audio::{
    ROFORMER_SAMPLE_RATE, WHISPER_SAMPLE_RATE, decode_audio, resample_mono, resample_stereo,
    write_wav_stereo,
};
use maybe_lyrics::ctc_align::{
    CtcAlignConfig, align_parsed_lyrics_ctc, alignable_word_fraction, parsed_lyrics_from_divs,
};
use maybe_lyrics::error::LyricsError;
use maybe_lyrics::models::{
    MMS_ALIGNER_MODEL_URL, QWEN3_ALIGNER_BASE_URL, QWEN3_ALIGNER_DATA_FILENAME,
    QWEN3_ALIGNER_MERGES_FILENAME, QWEN3_ALIGNER_MODEL_FILENAME, QWEN3_ALIGNER_VOCAB_FILENAME,
    ROFORMER_MODEL_URL, WhisperModelKind, default_mms_aligner_model_path, default_models_dir,
    default_qwen3_aligner_dir, default_roformer_model_path, default_whisper_model_path,
    missing_mms_aligner_hint, missing_qwen3_aligner_hint, qwen3_aligner_assets_present,
};
use maybe_lyrics::qwen3_align::{
    Qwen3AlignConfig, align_parsed_lyrics_qwen3, is_qwen3_supported_language,
};
use maybe_lyrics::roformer::{OrtExecutionProvider, RoformerConfig, separate_vocals};
use maybe_lyrics::ttml::{
    TimingMode, TranslationTrack, TransliterationTrack, TtmlDocument, format_ttml_time,
    render_ttml, validate_ttml,
};
use maybe_lyrics::whisper::{DtwPresetChoice, WhisperConfig, transcribe_words};

#[derive(Parser)]
#[command(
    name = "maybe-lyrics",
    version,
    about = "Neural lyrics synchronization using MBRoformer and OpenAI Whisper with TTML output"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Separate vocals with MBRoformer, align words with OpenAI Whisper, and emit TTML lyrics.
    Sync(Box<SyncArgs>),

    /// Run only MBRoformer vocal separation and export vocal/instrumental WAV stems.
    Separate(SeparateArgs),

    /// Show expected model paths, presence status, and upstream URLs for your download manager.
    Models(ModelsArgs),

    /// Validate a TTML file and inspect its sections, lines, words, and metadata.
    Validate {
        /// Path to the `.ttml` file to validate.
        path: PathBuf,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum TimingArg {
    Word,
    Line,
}

#[derive(Copy, Clone, ValueEnum, PartialEq, Eq)]
enum AlignerArg {
    /// Prefer Qwen3-ForcedAligner-0.6B when available for supported languages, then MMS-300M CTC, falling back to Whisper.
    Auto,
    /// Require Qwen3-ForcedAligner-0.6B ONNX forced alignment.
    Qwen3,
    /// Require MMS-300M CTC forced alignment.
    Mms,
    /// Use Whisper DTW + cross-attention alignment only.
    Whisper,
}

#[derive(Copy, Clone, ValueEnum)]
enum OrtEpArg {
    Auto,
    Cpu,
    Cuda,
    Openvino,
}

impl From<OrtEpArg> for OrtExecutionProvider {
    fn from(value: OrtEpArg) -> Self {
        match value {
            OrtEpArg::Auto => OrtExecutionProvider::Auto,
            OrtEpArg::Cpu => OrtExecutionProvider::Cpu,
            OrtEpArg::Cuda => OrtExecutionProvider::Cuda,
            OrtEpArg::Openvino => OrtExecutionProvider::OpenVino,
        }
    }
}

#[derive(Parser)]
struct SyncArgs {
    /// Input audio file (MP3, FLAC, WAV, M4A, OGG, Opus, etc.).
    audio: PathBuf,

    /// Optional reference lyrics file (`.txt` plain text or `.lrc` line-timed lyrics; preserves exact lines and `[Section]` headers).
    #[arg(short, long)]
    lyrics: Option<PathBuf>,

    /// Output `.ttml` file path (defaults to `<audio_stem>.ttml`).
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Optional path to write the MBRoformer-isolated vocals WAV.
    #[arg(long)]
    vocals_out: Option<PathBuf>,

    /// Optional path to write the MBRoformer-isolated instrumental WAV.
    #[arg(long)]
    instrumental_out: Option<PathBuf>,

    /// Skip MBRoformer separation and run Whisper directly on the input audio.
    #[arg(long)]
    skip_separation: bool,

    /// Path to Mel-Band RoFormer ONNX model (`melband_roformer_vocals.onnx`).
    #[arg(long, env = "MAYBE_LYRICS_ROFORMER_MODEL")]
    roformer_model: Option<PathBuf>,

    /// Path to Whisper GGML model (`ggml-*.bin`).
    #[arg(long, env = "MAYBE_LYRICS_WHISPER_MODEL")]
    whisper_model: Option<PathBuf>,

    /// Path to MMS-300M CTC aligner ONNX model (`model_fp16.onnx`).
    #[arg(long, env = "MAYBE_LYRICS_ALIGNER_MODEL")]
    aligner_model: Option<PathBuf>,

    /// Directory containing Qwen3-ForcedAligner-0.6B W8A16 ONNX assets.
    #[arg(long, env = "MAYBE_LYRICS_QWEN3_ALIGNER_DIR")]
    qwen3_aligner_dir: Option<PathBuf>,

    /// Word alignment backend (`auto`, `qwen3`, `mms`, `whisper`).
    #[arg(long, value_enum, default_value = "auto")]
    aligner: AlignerArg,

    /// Whisper model preset used when `--whisper-model` is omitted.
    #[arg(long, default_value = "large-v3-turbo")]
    whisper_preset: String,

    /// Path to `libonnxruntime.so` (defaults to `ORT_DYLIB_PATH`).
    #[arg(long, env = "ORT_DYLIB_PATH")]
    ort_dylib: Option<PathBuf>,

    /// ONNX Runtime execution provider.
    #[arg(long, value_enum, default_value = "auto")]
    ort_ep: OrtEpArg,

    /// MBRoformer overlap factor for chunk crossfading (`1` = no overlap, `2` = 50% overlap, `4` = 75%).
    #[arg(long, default_value_t = 2)]
    overlap: usize,

    /// Spoken/sung language ISO-639-1 code (or `auto` for automatic detection).
    #[arg(long, default_value = "en")]
    language: String,

    /// TTML timing granularity.
    #[arg(long, value_enum, default_value = "word")]
    timing: TimingArg,

    /// Whisper DTW alignment preset (`auto`, `none`, `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, ...).
    #[arg(long, default_value = "auto")]
    dtw: String,

    /// Use fast greedy decoding instead of beam search in Whisper.
    #[arg(long)]
    greedy: bool,

    /// Optional initial prompt hint for Whisper.
    #[arg(long)]
    prompt: Option<String>,

    /// Optional song title written to `<ttm:title>`.
    #[arg(long)]
    title: Option<String>,

    /// Optional primary vocalist written to `<ttm:agent>`.
    #[arg(long)]
    artist: Option<String>,

    /// Songwriter credit(s) written to `<songwriters>` (repeatable).
    #[arg(long = "songwriter")]
    songwriters: Vec<String>,

    /// Line-aligned translation file in `LANG=PATH` format (repeatable, e.g. `en-US=en.txt`).
    #[arg(long = "translation")]
    translations: Vec<String>,

    /// Line-aligned transliteration file in `LANG=PATH` format (repeatable, e.g. `ko-Latn=romaji.txt`).
    #[arg(long = "transliteration")]
    transliterations: Vec<String>,

    /// Leading silence metadata in milliseconds for `<iTunesMetadata leadingSilence="...">`.
    #[arg(long, default_value_t = 0)]
    leading_silence_ms: u64,

    /// Gap in milliseconds to split Whisper segments into separate lyric lines (free transcription mode).
    #[arg(long, default_value_t = 700)]
    line_gap_ms: u64,

    /// Maximum words per line when grouping free Whisper transcription.
    #[arg(long, default_value_t = 10)]
    max_words_per_line: usize,

    /// Save WAV stem outputs as 16-bit PCM instead of 32-bit float.
    #[arg(long)]
    pcm16: bool,

    /// Number of CPU inference threads.
    #[arg(long)]
    threads: Option<usize>,

    /// Disable GPU acceleration.
    #[arg(long)]
    no_gpu: bool,
}

#[derive(Parser)]
struct SeparateArgs {
    /// Input audio file.
    audio: PathBuf,

    /// Output path for isolated vocals WAV.
    #[arg(long, default_value = "vocals.wav")]
    vocals_out: PathBuf,

    /// Optional output path for instrumental accompaniment WAV.
    #[arg(long)]
    instrumental_out: Option<PathBuf>,

    /// Path to Mel-Band RoFormer ONNX model.
    #[arg(long, env = "MAYBE_LYRICS_ROFORMER_MODEL")]
    roformer_model: Option<PathBuf>,

    /// Path to `libonnxruntime.so`.
    #[arg(long, env = "ORT_DYLIB_PATH")]
    ort_dylib: Option<PathBuf>,

    /// ONNX Runtime execution provider.
    #[arg(long, value_enum, default_value = "auto")]
    ort_ep: OrtEpArg,

    /// MBRoformer overlap factor.
    #[arg(long, default_value_t = 2)]
    overlap: usize,

    /// Save WAV stem outputs as 16-bit PCM instead of 32-bit float.
    #[arg(long)]
    pcm16: bool,

    /// Number of CPU threads.
    #[arg(long)]
    threads: Option<usize>,

    /// Disable GPU acceleration.
    #[arg(long)]
    no_gpu: bool,
}

#[derive(Parser)]
struct ModelsArgs {
    /// Whisper model preset to highlight (`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, ...).
    #[arg(long, default_value = "large-v3-turbo")]
    whisper: String,

    /// List all supported Whisper presets and their download URLs.
    #[arg(long)]
    all: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .without_time()
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Sync(args) => cmd_sync(*args),
        Commands::Separate(args) => cmd_separate(args),
        Commands::Models(args) => cmd_models(args),
        Commands::Validate { path } => cmd_validate(path),
    }
}

fn cmd_models(args: ModelsArgs) -> Result<()> {
    let models_dir = default_models_dir();
    let roformer_dest = default_roformer_model_path();
    let aligner_dest = default_mms_aligner_model_path();
    let qwen3_dir = default_qwen3_aligner_dir();
    let selected_whisper = WhisperModelKind::from_name(&args.whisper)?;
    let whisper_dest = default_whisper_model_path(selected_whisper);

    println!("Models directory: {}", models_dir.display());
    println!(
        "(Override via MAYBE_LYRICS_MODELS_DIR or --roformer-model / --qwen3-aligner-dir / --aligner-model / --whisper-model)"
    );
    println!();
    println!(
        "MBRoformer [{}]:",
        if roformer_dest.exists() {
            "present"
        } else {
            "missing"
        }
    );
    println!("  URL  : {ROFORMER_MODEL_URL}");
    println!("  Path : {}", roformer_dest.display());
    println!();
    println!(
        "Qwen3-ForcedAligner-0.6B W8A16 [{}]:",
        if qwen3_aligner_assets_present(&qwen3_dir) {
            "present"
        } else {
            "missing"
        }
    );
    println!("  Dir  : {}", qwen3_dir.display());
    println!(
        "  Files: {QWEN3_ALIGNER_MODEL_FILENAME}, {QWEN3_ALIGNER_DATA_FILENAME}, {QWEN3_ALIGNER_VOCAB_FILENAME}, {QWEN3_ALIGNER_MERGES_FILENAME}"
    );
    println!("  Base : {QWEN3_ALIGNER_BASE_URL}");
    println!();
    println!(
        "MMS-300M CTC Aligner [{}]:",
        if aligner_dest.exists() {
            "present"
        } else {
            "missing"
        }
    );
    println!("  URL  : {MMS_ALIGNER_MODEL_URL}");
    println!("  Path : {}", aligner_dest.display());
    println!();
    println!(
        "Whisper ({}) [{}]:",
        selected_whisper.cli_name(),
        if whisper_dest.exists() {
            "present"
        } else {
            "missing"
        }
    );
    println!("  URL  : {}", selected_whisper.url());
    println!("  Path : {}", whisper_dest.display());

    if args.all {
        println!();
        println!("All supported Whisper GGML presets:");
        for kind in WhisperModelKind::ALL {
            let path = default_whisper_model_path(kind);
            let status = if path.exists() { "present" } else { "missing" };
            println!(
                "  {:<15} [{:<7}] {} -> {}",
                kind.cli_name(),
                status,
                kind.url(),
                path.display()
            );
        }
    }

    Ok(())
}

fn cmd_separate(args: SeparateArgs) -> Result<()> {
    let roformer_model = args
        .roformer_model
        .unwrap_or_else(default_roformer_model_path);
    let decoded = decode_audio(&args.audio)
        .with_context(|| format!("decoding `{}`", args.audio.display()))?;
    let audio_44k = resample_stereo(&decoded, ROFORMER_SAMPLE_RATE)?;

    let mut cfg = RoformerConfig {
        model_path: roformer_model,
        dylib_path: args.ort_dylib,
        overlap: args.overlap.max(1),
        execution_provider: args.ort_ep.into(),
        no_gpu: args.no_gpu,
        show_progress: true,
        ..Default::default()
    };
    if let Some(t) = args.threads {
        cfg.threads = t.max(1);
    }

    let result = separate_vocals(&audio_44k, &cfg)?;
    write_wav_stereo(&args.vocals_out, &result.vocals, args.pcm16)?;
    println!("Wrote vocals WAV: {}", args.vocals_out.display());

    if let Some(inst_path) = &args.instrumental_out {
        match &result.instrumental {
            Some(inst) => {
                write_wav_stereo(inst_path, inst, args.pcm16)?;
                println!("Wrote instrumental WAV: {}", inst_path.display());
            }
            None => {
                tracing::warn!(
                    "Loaded MBRoformer model only produced a vocals stem; skipping instrumental output"
                );
            }
        }
    }

    Ok(())
}

fn cmd_sync(args: SyncArgs) -> Result<()> {
    let whisper_kind = WhisperModelKind::from_name(&args.whisper_preset)?;
    let whisper_model = args
        .whisper_model
        .unwrap_or_else(|| default_whisper_model_path(whisper_kind));
    let roformer_model = if args.skip_separation {
        None
    } else {
        Some(
            args.roformer_model
                .unwrap_or_else(default_roformer_model_path),
        )
    };

    let aligner_model_path = args
        .aligner_model
        .clone()
        .unwrap_or_else(default_mms_aligner_model_path);
    if (args.aligner == AlignerArg::Mms || args.aligner_model.is_some())
        && !aligner_model_path.exists()
    {
        return Err(LyricsError::MissingModel {
            path: aligner_model_path.clone(),
            hint: missing_mms_aligner_hint(&aligner_model_path),
        }
        .into());
    }

    let qwen3_dir = args
        .qwen3_aligner_dir
        .clone()
        .unwrap_or_else(default_qwen3_aligner_dir);
    if (args.aligner == AlignerArg::Qwen3 || args.qwen3_aligner_dir.is_some())
        && !qwen3_aligner_assets_present(&qwen3_dir)
    {
        return Err(LyricsError::MissingModel {
            path: qwen3_dir.clone(),
            hint: missing_qwen3_aligner_hint(&qwen3_dir),
        }
        .into());
    }

    let dtw_preset = DtwPresetChoice::from_name(&args.dtw)?;
    let decoded = decode_audio(&args.audio)
        .with_context(|| format!("decoding `{}`", args.audio.display()))?;
    let total_duration_ms = decoded.duration_ms();

    let vocal_input_mono = if let Some(roformer_path) = roformer_model {
        let audio_44k = resample_stereo(&decoded, ROFORMER_SAMPLE_RATE)?;
        let mut r_cfg = RoformerConfig {
            model_path: roformer_path,
            dylib_path: args.ort_dylib.clone(),
            overlap: args.overlap.max(1),
            execution_provider: args.ort_ep.into(),
            no_gpu: args.no_gpu,
            show_progress: true,
            ..Default::default()
        };
        if let Some(t) = args.threads {
            r_cfg.threads = t.max(1);
        }

        let separated = separate_vocals(&audio_44k, &r_cfg)?;
        if let Some(vocals_path) = &args.vocals_out {
            write_wav_stereo(vocals_path, &separated.vocals, args.pcm16)?;
            println!("Wrote separated vocals: {}", vocals_path.display());
        }
        if let (Some(inst_path), Some(inst)) = (&args.instrumental_out, &separated.instrumental) {
            write_wav_stereo(inst_path, inst, args.pcm16)?;
            println!("Wrote separated instrumental: {}", inst_path.display());
        }

        let vocals_mono_44k = separated.vocals.to_mono();
        resample_mono(&vocals_mono_44k, ROFORMER_SAMPLE_RATE, WHISPER_SAMPLE_RATE)?
    } else {
        let mono = decoded.to_mono();
        resample_mono(&mono, decoded.sample_rate, WHISPER_SAMPLE_RATE)?
    };

    let language = if args.language.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(args.language.clone())
    };

    let ort_threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });
    let ctc_cfg = CtcAlignConfig {
        model_path: &aligner_model_path,
        dylib_path: args.ort_dylib.as_deref(),
        execution_provider: args.ort_ep.into(),
        no_gpu: args.no_gpu,
        threads: ort_threads,
        show_progress: true,
    };
    let qwen3_cfg = Qwen3AlignConfig {
        model_dir: &qwen3_dir,
        dylib_path: args.ort_dylib.as_deref(),
        execution_provider: args.ort_ep.into(),
        no_gpu: args.no_gpu,
        threads: ort_threads,
        show_progress: true,
    };

    let parsed_lyrics = if let Some(lyrics_path) = &args.lyrics {
        let raw_lyrics = fs::read_to_string(lyrics_path)
            .with_context(|| format!("reading lyrics `{}`", lyrics_path.display()))?;
        Some(parse_lyrics_document(&raw_lyrics))
    } else {
        None
    };

    let lrc_title = parsed_lyrics
        .as_ref()
        .and_then(|p| p.metadata.title.clone());
    let lrc_artist = parsed_lyrics
        .as_ref()
        .and_then(|p| p.metadata.artist.clone());

    let run_whisper = || -> Result<_> {
        let mut w_cfg = WhisperConfig {
            model_path: whisper_model.clone(),
            language: language.clone(),
            dtw_preset,
            no_gpu: args.no_gpu,
            greedy: args.greedy,
            initial_prompt: args.prompt.clone(),
            show_progress: true,
            ..Default::default()
        };
        if let Some(t) = args.threads {
            w_cfg.threads = t.max(1);
        }
        transcribe_words(&vocal_input_mono, &w_cfg).map_err(anyhow::Error::from)
    };

    let mut resolved_lang = language.clone().unwrap_or_else(|| String::from("en"));

    let divs = if let Some(parsed) = &parsed_lyrics {
        let lang_hint = language.as_deref();
        let can_qwen3 = qwen3_aligner_assets_present(&qwen3_dir)
            && is_qwen3_supported_language(lang_hint, parsed);
        let alignable_frac = alignable_word_fraction(parsed);

        match args.aligner {
            AlignerArg::Qwen3 => {
                if !is_qwen3_supported_language(lang_hint, parsed) {
                    return Err(LyricsError::Alignment(
                        "Qwen3-ForcedAligner supports en/zh/yue/ja/ko/de/es/fr/it/pt/ru; pass `--aligner auto` or `--aligner whisper` for other languages".into(),
                    )
                    .into());
                }
                let (divs, stats) = align_parsed_lyrics_qwen3(
                    &vocal_input_mono,
                    parsed,
                    total_duration_ms,
                    &qwen3_cfg,
                )?;
                println!(
                    "Qwen3-aligned {}/{} reference words directly ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Mms => {
                if alignable_frac < 0.5 {
                    return Err(LyricsError::Alignment(
                        "MMS-300M CTC aligner requires Latin/romanized lyrics; pass `--aligner whisper` for non-Latin scripts".into(),
                    )
                    .into());
                }
                let (divs, stats) = align_parsed_lyrics_ctc(
                    &vocal_input_mono,
                    parsed,
                    total_duration_ms,
                    &ctc_cfg,
                )?;
                println!(
                    "CTC-aligned {}/{} reference words directly ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Auto if can_qwen3 => {
                let mms_anchor_cfg =
                    (aligner_model_path.exists() && alignable_frac >= 0.5).then_some(&ctc_cfg);
                let (divs, stats) = align_auto_qwen3_with_optional_mms(
                    &vocal_input_mono,
                    parsed,
                    total_duration_ms,
                    &qwen3_cfg,
                    mms_anchor_cfg,
                )?;
                println!(
                    "Qwen3-aligned {}/{} reference words directly ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Auto if aligner_model_path.exists() && alignable_frac >= 0.5 => {
                let (divs, stats) = align_parsed_lyrics_ctc(
                    &vocal_input_mono,
                    parsed,
                    total_duration_ms,
                    &ctc_cfg,
                )?;
                println!(
                    "CTC-aligned {}/{} reference words directly ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Auto | AlignerArg::Whisper => {
                if args.aligner == AlignerArg::Auto {
                    tracing::info!(
                        "Using Whisper DTW alignment (no supported Qwen3/MMS aligner available for this language/script)"
                    );
                }
                let transcription = run_whisper()?;
                resolved_lang = language
                    .or(transcription.detected_language)
                    .unwrap_or_else(|| String::from("en"));
                let (divs, stats) = align_parsed_lyrics_to_whisper(
                    parsed,
                    &transcription.words,
                    total_duration_ms,
                )?;
                println!(
                    "Aligned {}/{} reference words via Whisper ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
        }
    } else {
        let transcription = run_whisper()?;
        resolved_lang = language
            .or(transcription.detected_language)
            .unwrap_or_else(|| String::from("en"));
        let whisper_divs = group_words_into_divs(
            &transcription.words,
            &transcription.segment_starts,
            args.line_gap_ms,
            args.max_words_per_line,
        );

        let temp_parsed = parsed_lyrics_from_divs(&whisper_divs);
        let qwen_ok = qwen3_aligner_assets_present(&qwen3_dir)
            && is_qwen3_supported_language(Some(&resolved_lang), &temp_parsed);
        let mms_ok = aligner_model_path.exists() && alignable_word_fraction(&temp_parsed) >= 0.5;

        match args.aligner {
            AlignerArg::Whisper => whisper_divs,
            AlignerArg::Qwen3 => {
                let (divs, stats) = align_parsed_lyrics_qwen3(
                    &vocal_input_mono,
                    &temp_parsed,
                    total_duration_ms,
                    &qwen3_cfg,
                )?;
                println!(
                    "Qwen3-polished {}/{} transcribed words ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Mms => {
                let (divs, stats) = align_parsed_lyrics_ctc(
                    &vocal_input_mono,
                    &temp_parsed,
                    total_duration_ms,
                    &ctc_cfg,
                )?;
                println!(
                    "CTC-polished {}/{} transcribed words ({} interpolated)",
                    stats.matched_words, stats.total_words, stats.interpolated_words
                );
                divs
            }
            AlignerArg::Auto if qwen_ok => {
                let mms_anchor_cfg = mms_ok.then_some(&ctc_cfg);
                match align_auto_qwen3_with_optional_mms(
                    &vocal_input_mono,
                    &temp_parsed,
                    total_duration_ms,
                    &qwen3_cfg,
                    mms_anchor_cfg,
                ) {
                    Ok((divs, stats)) => {
                        println!(
                            "Qwen3-polished {}/{} transcribed words ({} interpolated)",
                            stats.matched_words, stats.total_words, stats.interpolated_words
                        );
                        divs
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "Qwen3 polish failed; keeping Whisper timings");
                        whisper_divs
                    }
                }
            }
            AlignerArg::Auto if mms_ok => {
                match align_parsed_lyrics_ctc(
                    &vocal_input_mono,
                    &temp_parsed,
                    total_duration_ms,
                    &ctc_cfg,
                ) {
                    Ok((ctc_divs, stats)) => {
                        println!(
                            "CTC-polished {}/{} transcribed words ({} interpolated)",
                            stats.matched_words, stats.total_words, stats.interpolated_words
                        );
                        ctc_divs
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "MMS CTC polish failed; keeping Whisper timings");
                        whisper_divs
                    }
                }
            }
            AlignerArg::Auto => whisper_divs,
        }
    };

    let translations = parse_companion_tracks(&args.translations)?;
    let transliterations = parse_transliteration_tracks(&args.transliterations)?;

    let doc = TtmlDocument {
        lang: resolved_lang,
        timing: match args.timing {
            TimingArg::Word => TimingMode::Word,
            TimingArg::Line => TimingMode::Line,
        },
        title: args.title.or(lrc_title),
        artist: args.artist.or(lrc_artist),
        songwriters: args.songwriters,
        leading_silence_ms: args.leading_silence_ms,
        duration_ms: total_duration_ms,
        divs,
        translations: translations
            .into_iter()
            .map(|(lang, lines)| TranslationTrack { lang, lines })
            .collect(),
        transliterations: transliterations
            .into_iter()
            .map(|(lang, lines)| TransliterationTrack {
                lang,
                automatically_created: false,
                lines,
            })
            .collect(),
    };

    let xml = render_ttml(&doc)?;
    let report = validate_ttml(&xml)?;

    let output_path = args
        .output
        .unwrap_or_else(|| args.audio.with_extension("ttml"));
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&output_path, xml.as_bytes())?;

    println!(
        "Wrote TTML ({:?}, {} sections, {} lines, {} timed words, duration {}) -> {}",
        report.timing,
        report.div_count,
        report.line_count,
        report.word_count,
        format_ttml_time(total_duration_ms),
        output_path.display()
    );
    for warn in report.warnings {
        tracing::warn!("{warn}");
    }

    Ok(())
}

fn align_auto_qwen3_with_optional_mms(
    audio_16k: &[f32],
    parsed: &maybe_lyrics::align::ParsedLyrics,
    total_duration_ms: u64,
    qwen3_cfg: &Qwen3AlignConfig<'_>,
    ctc_cfg: Option<&CtcAlignConfig<'_>>,
) -> Result<(
    Vec<maybe_lyrics::ttml::LyricDiv>,
    maybe_lyrics::align::AlignmentStats,
)> {
    let hints = if let Some(ctc) = ctc_cfg {
        let mut anchor_cfg = ctc.clone();
        anchor_cfg.show_progress = false;
        match align_parsed_lyrics_ctc(audio_16k, parsed, total_duration_ms, &anchor_cfg) {
            Ok((anchor_divs, _)) => Some(maybe_lyrics::qwen3_align::hints_from_lyric_divs(
                &anchor_divs,
            )),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "MMS CTC anchor pass failed; running standalone Qwen3"
                );
                None
            }
        }
    } else {
        None
    };

    maybe_lyrics::qwen3_align::align_parsed_lyrics_qwen3_with_hints(
        audio_16k,
        parsed,
        total_duration_ms,
        qwen3_cfg,
        hints.as_ref(),
    )
    .map_err(anyhow::Error::from)
}

fn cmd_validate(path: PathBuf) -> Result<()> {
    let xml = fs::read_to_string(&path).with_context(|| format!("reading `{}`", path.display()))?;
    let report = validate_ttml(&xml)?;

    println!("Valid TTML: {}", path.display());
    println!("  Timing mode : {:?}", report.timing);
    println!(
        "  Language    : {}",
        report.lang.as_deref().unwrap_or("<unspecified>")
    );
    if let Some(dur) = report.duration_ms {
        println!("  Duration    : {}", format_ttml_time(dur));
    }
    println!("  Sections    : {}", report.div_count);
    println!("  Lines       : {}", report.line_count);
    println!("  Timed words : {}", report.word_count);
    if !report.translation_langs.is_empty() {
        println!("  Translations: {}", report.translation_langs.join(", "));
    }
    if !report.transliteration_langs.is_empty() {
        println!(
            "  Translit.   : {}",
            report.transliteration_langs.join(", ")
        );
    }
    for warning in &report.warnings {
        println!("  Warning     : {warning}");
    }
    Ok(())
}

fn parse_companion_tracks(specs: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    let mut tracks = Vec::with_capacity(specs.len());
    for spec in specs {
        let (lang, path) = spec
            .split_once('=')
            .with_context(|| format!("expected `LANG=PATH` for companion track, got `{spec}`"))?;
        let raw = fs::read_to_string(path).with_context(|| format!("reading `{path}`"))?;
        let lines = parse_companion_lines(&raw);
        tracks.push((lang.trim().to_string(), lines));
    }
    Ok(tracks)
}

fn parse_transliteration_tracks(specs: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    parse_companion_tracks(specs)
}
