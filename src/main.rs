use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use maybe_lyrics::align::{align_lyrics_to_whisper, group_words_into_divs};
use maybe_lyrics::audio::{
    ROFORMER_SAMPLE_RATE, WHISPER_SAMPLE_RATE, decode_audio, resample_mono, resample_stereo,
    write_wav_stereo,
};
use maybe_lyrics::models::{
    ROFORMER_MODEL_URL, WhisperModelKind, default_roformer_model_path, default_whisper_model_path,
    download_file,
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

    /// Download default MBRoformer ONNX and OpenAI Whisper GGML model weights.
    Download(DownloadArgs),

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

    /// Optional reference lyrics `.txt` file (preserves exact lines and `[Section]` headers).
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

    /// Whisper model preset used when `--whisper-model` is omitted or `--download-models` is set.
    #[arg(long, default_value = "large-v3-turbo")]
    whisper_preset: String,

    /// Automatically download missing default models from Hugging Face before syncing.
    #[arg(long)]
    download_models: bool,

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

    /// Automatically download the MBRoformer ONNX model if missing.
    #[arg(long)]
    download_models: bool,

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
struct DownloadArgs {
    /// Whisper model preset to download (`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, ...).
    #[arg(long, default_value = "large-v3-turbo")]
    whisper: String,

    /// Download only the MBRoformer ONNX model.
    #[arg(long)]
    roformer_only: bool,

    /// Download only the Whisper GGML model.
    #[arg(long)]
    whisper_only: bool,

    /// Re-download even if files already exist.
    #[arg(long)]
    force: bool,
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
        Commands::Download(args) => cmd_download(args),
        Commands::Validate { path } => cmd_validate(path),
    }
}

fn cmd_download(args: DownloadArgs) -> Result<()> {
    if !args.whisper_only {
        let roformer_dest = default_roformer_model_path();
        println!("Downloading MBRoformer -> {}", roformer_dest.display());
        download_file(ROFORMER_MODEL_URL, &roformer_dest, "MBRoformer", args.force)?;
    }
    if !args.roformer_only {
        let kind = WhisperModelKind::from_name(&args.whisper)?;
        let whisper_dest = default_whisper_model_path(kind);
        println!(
            "Downloading Whisper ({}) -> {}",
            kind.filename(),
            whisper_dest.display()
        );
        download_file(&kind.url(), &whisper_dest, kind.filename(), args.force)?;
    }
    Ok(())
}

fn cmd_separate(args: SeparateArgs) -> Result<()> {
    let roformer_model = resolve_roformer_model(args.roformer_model, args.download_models)?;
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
    let whisper_model =
        resolve_whisper_model(args.whisper_model, whisper_kind, args.download_models)?;
    let roformer_model = if args.skip_separation {
        None
    } else {
        Some(resolve_roformer_model(
            args.roformer_model,
            args.download_models,
        )?)
    };

    let dtw_preset = DtwPresetChoice::from_name(&args.dtw)?;
    let decoded = decode_audio(&args.audio)
        .with_context(|| format!("decoding `{}`", args.audio.display()))?;
    let total_duration_ms = decoded.duration_ms();

    let whisper_input_mono = if let Some(roformer_path) = roformer_model {
        let audio_44k = resample_stereo(&decoded, ROFORMER_SAMPLE_RATE)?;
        let mut r_cfg = RoformerConfig {
            model_path: roformer_path,
            dylib_path: args.ort_dylib,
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

    let mut w_cfg = WhisperConfig {
        model_path: whisper_model,
        language: language.clone(),
        dtw_preset,
        no_gpu: args.no_gpu,
        greedy: args.greedy,
        initial_prompt: args.prompt,
        show_progress: true,
        ..Default::default()
    };
    if let Some(t) = args.threads {
        w_cfg.threads = t.max(1);
    }

    let transcription = transcribe_words(&whisper_input_mono, &w_cfg)?;
    let resolved_lang = language
        .or(transcription.detected_language)
        .unwrap_or_else(|| String::from("en"));

    let divs = if let Some(lyrics_path) = &args.lyrics {
        let raw_lyrics = fs::read_to_string(lyrics_path)
            .with_context(|| format!("reading lyrics `{}`", lyrics_path.display()))?;
        let (divs, stats) =
            align_lyrics_to_whisper(&raw_lyrics, &transcription.words, total_duration_ms)?;
        println!(
            "Aligned {}/{} reference words directly ({} interpolated)",
            stats.matched_words, stats.total_words, stats.interpolated_words
        );
        divs
    } else {
        group_words_into_divs(
            &transcription.words,
            &transcription.segment_starts,
            args.line_gap_ms,
            args.max_words_per_line,
        )
    };

    let translations = parse_companion_tracks(&args.translations)?;
    let transliterations = parse_transliteration_tracks(&args.transliterations)?;

    let doc = TtmlDocument {
        lang: resolved_lang,
        timing: match args.timing {
            TimingArg::Word => TimingMode::Word,
            TimingArg::Line => TimingMode::Line,
        },
        title: args.title,
        artist: args.artist,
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

fn resolve_roformer_model(explicit: Option<PathBuf>, auto_download: bool) -> Result<PathBuf> {
    let path = explicit.unwrap_or_else(default_roformer_model_path);
    if !path.exists() && auto_download {
        download_file(ROFORMER_MODEL_URL, &path, "MBRoformer", false)?;
    }
    Ok(path)
}

fn resolve_whisper_model(
    explicit: Option<PathBuf>,
    kind: WhisperModelKind,
    auto_download: bool,
) -> Result<PathBuf> {
    let path = explicit.unwrap_or_else(|| default_whisper_model_path(kind));
    if !path.exists() && auto_download {
        download_file(&kind.url(), &path, kind.filename(), false)?;
    }
    Ok(path)
}

fn parse_companion_tracks(specs: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    let mut tracks = Vec::with_capacity(specs.len());
    for spec in specs {
        let (lang, path) = spec
            .split_once('=')
            .with_context(|| format!("expected `LANG=PATH` for companion track, got `{spec}`"))?;
        let raw = fs::read_to_string(path).with_context(|| format!("reading `{path}`"))?;
        let lines: Vec<String> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !(l.starts_with('[') && l.ends_with(']')))
            .map(str::to_string)
            .collect();
        tracks.push((lang.trim().to_string(), lines));
    }
    Ok(tracks)
}

fn parse_transliteration_tracks(specs: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    parse_companion_tracks(specs)
}
