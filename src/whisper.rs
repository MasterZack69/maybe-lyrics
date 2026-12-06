use std::collections::HashSet;
use std::path::{Path, PathBuf};

use indicatif::{ProgressBar, ProgressStyle};
use whisper_rs::{
    DtwMode, DtwModelPreset, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, get_lang_str,
};

use crate::error::{LyricsError, Result};
use crate::models::{WhisperModelKind, missing_whisper_hint};
use crate::ttml::TimedWord;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtwPresetChoice {
    Auto,
    None,
    TinyEn,
    Tiny,
    BaseEn,
    Base,
    SmallEn,
    Small,
    MediumEn,
    Medium,
    LargeV1,
    LargeV2,
    LargeV3,
    LargeV3Turbo,
}

impl DtwPresetChoice {
    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "none" | "off" => Ok(Self::None),
            "tiny.en" => Ok(Self::TinyEn),
            "tiny" => Ok(Self::Tiny),
            "base.en" => Ok(Self::BaseEn),
            "base" => Ok(Self::Base),
            "small.en" => Ok(Self::SmallEn),
            "small" => Ok(Self::Small),
            "medium.en" => Ok(Self::MediumEn),
            "medium" => Ok(Self::Medium),
            "large-v1" | "large" => Ok(Self::LargeV1),
            "large-v2" => Ok(Self::LargeV2),
            "large-v3" => Ok(Self::LargeV3),
            "large-v3-turbo" | "turbo" => Ok(Self::LargeV3Turbo),
            other => Err(LyricsError::InvalidArgument(format!(
                "unknown DTW preset `{other}`"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub model_path: PathBuf,
    pub language: Option<String>,
    pub dtw_preset: DtwPresetChoice,
    pub threads: usize,
    pub no_gpu: bool,
    pub greedy: bool,
    pub initial_prompt: Option<String>,
    pub show_progress: bool,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            language: Some(String::from("en")),
            dtw_preset: DtwPresetChoice::Auto,
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4),
            no_gpu: false,
            greedy: false,
            initial_prompt: None,
            show_progress: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub detected_language: Option<String>,
    pub words: Vec<TimedWord>,
    /// Indices in `words` where Whisper started a new segment.
    pub segment_starts: HashSet<usize>,
}

/// Raw Whisper token representation decoupled from FFI for unit testing.
#[derive(Debug, Clone)]
pub struct RawToken {
    pub bytes: Vec<u8>,
    pub t0_cs: i64,
    pub t1_cs: i64,
    pub t_dtw_cs: i64,
    pub is_special: bool,
}

/// Infers the appropriate `DtwMode` from the model path or explicit preset selection.
pub fn resolve_dtw_mode(choice: DtwPresetChoice, model_path: &Path) -> DtwMode<'static> {
    let preset = match choice {
        DtwPresetChoice::None => return DtwMode::None,
        DtwPresetChoice::TinyEn => Some(DtwModelPreset::TinyEn),
        DtwPresetChoice::Tiny => Some(DtwModelPreset::Tiny),
        DtwPresetChoice::BaseEn => Some(DtwModelPreset::BaseEn),
        DtwPresetChoice::Base => Some(DtwModelPreset::Base),
        DtwPresetChoice::SmallEn => Some(DtwModelPreset::SmallEn),
        DtwPresetChoice::Small => Some(DtwModelPreset::Small),
        DtwPresetChoice::MediumEn => Some(DtwModelPreset::MediumEn),
        DtwPresetChoice::Medium => Some(DtwModelPreset::Medium),
        DtwPresetChoice::LargeV1 => Some(DtwModelPreset::LargeV1),
        DtwPresetChoice::LargeV2 => Some(DtwModelPreset::LargeV2),
        DtwPresetChoice::LargeV3 => Some(DtwModelPreset::LargeV3),
        DtwPresetChoice::LargeV3Turbo => Some(DtwModelPreset::LargeV3Turbo),
        DtwPresetChoice::Auto => infer_dtw_preset_from_path(model_path),
    };

    match preset {
        Some(model_preset) => DtwMode::ModelPreset { model_preset },
        None => DtwMode::TopMost { n_top: 6 },
    }
}

fn infer_model_kind_from_path(path: &Path) -> Option<WhisperModelKind> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if name.contains("large-v3-turbo") || name.contains("large_v3_turbo") || name.contains("turbo")
    {
        Some(WhisperModelKind::LargeV3Turbo)
    } else if name.contains("large-v3") || name.contains("large_v3") {
        Some(WhisperModelKind::LargeV3)
    } else if name.contains("large-v2") || name.contains("large_v2") {
        Some(WhisperModelKind::LargeV2)
    } else if name.contains("large-v1") || name.contains("large_v1") || name.contains("large") {
        Some(WhisperModelKind::LargeV1)
    } else if name.contains("medium.en") {
        Some(WhisperModelKind::MediumEn)
    } else if name.contains("medium") {
        Some(WhisperModelKind::Medium)
    } else if name.contains("small.en") {
        Some(WhisperModelKind::SmallEn)
    } else if name.contains("small") {
        Some(WhisperModelKind::Small)
    } else if name.contains("base.en") {
        Some(WhisperModelKind::BaseEn)
    } else if name.contains("base") {
        Some(WhisperModelKind::Base)
    } else if name.contains("tiny.en") {
        Some(WhisperModelKind::TinyEn)
    } else if name.contains("tiny") {
        Some(WhisperModelKind::Tiny)
    } else {
        None
    }
}

fn infer_dtw_preset_from_path(path: &Path) -> Option<DtwModelPreset> {
    match infer_model_kind_from_path(path)? {
        WhisperModelKind::LargeV3Turbo => Some(DtwModelPreset::LargeV3Turbo),
        WhisperModelKind::LargeV3 => Some(DtwModelPreset::LargeV3),
        WhisperModelKind::LargeV2 => Some(DtwModelPreset::LargeV2),
        WhisperModelKind::LargeV1 => Some(DtwModelPreset::LargeV1),
        WhisperModelKind::MediumEn => Some(DtwModelPreset::MediumEn),
        WhisperModelKind::Medium => Some(DtwModelPreset::Medium),
        WhisperModelKind::SmallEn => Some(DtwModelPreset::SmallEn),
        WhisperModelKind::Small => Some(DtwModelPreset::Small),
        WhisperModelKind::BaseEn => Some(DtwModelPreset::BaseEn),
        WhisperModelKind::Base => Some(DtwModelPreset::Base),
        WhisperModelKind::TinyEn => Some(DtwModelPreset::TinyEn),
        WhisperModelKind::Tiny => Some(DtwModelPreset::Tiny),
    }
}

/// Runs OpenAI Whisper inference on 16 kHz mono f32 vocals audio and returns word-level timestamps.
pub fn transcribe_words(
    audio_16k_mono: &[f32],
    config: &WhisperConfig,
) -> Result<TranscriptionResult> {
    if !config.model_path.exists() {
        return Err(LyricsError::MissingModel {
            path: config.model_path.clone(),
            hint: missing_whisper_hint(
                &config.model_path,
                infer_model_kind_from_path(&config.model_path),
            ),
        });
    }
    if audio_16k_mono.is_empty() {
        return Ok(TranscriptionResult {
            detected_language: config.language.clone(),
            words: Vec::new(),
            segment_starts: HashSet::new(),
        });
    }

    whisper_rs::install_logging_hooks();

    let mut ctx_params = WhisperContextParameters::default();
    let gpu_compiled = cfg!(any(feature = "cuda", feature = "vulkan"));
    let use_gpu = gpu_compiled && !config.no_gpu;
    ctx_params.use_gpu(use_gpu);
    // DTW in whisper.cpp is disabled if flash_attn is true.
    ctx_params.flash_attn(false);
    ctx_params.dtw_parameters.mode = resolve_dtw_mode(config.dtw_preset, &config.model_path);

    tracing::info!(
        use_gpu,
        backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "vulkan") {
            "vulkan"
        } else {
            "cpu"
        },
        "Loading Whisper model"
    );

    let ctx = WhisperContext::new_with_params(&config.model_path, ctx_params).map_err(|e| {
        LyricsError::Whisper(format!(
            "failed loading Whisper model `{}`: {e}",
            config.model_path.display()
        ))
    })?;

    let mut state = ctx
        .create_state()
        .map_err(|e| LyricsError::Whisper(format!("failed creating Whisper state: {e}")))?;

    let strategy = if config.greedy {
        SamplingStrategy::Greedy { best_of: 5 }
    } else {
        SamplingStrategy::BeamSearch {
            beam_size: 5,
            patience: -1.0,
        }
    };

    let mut params = FullParams::new(strategy);
    params.set_n_threads(config.threads.max(1) as i32);
    params.set_translate(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_print_special(false);
    params.set_token_timestamps(true);
    params.set_split_on_word(true);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);

    match config.language.as_deref() {
        None | Some("auto") => {
            params.set_language(None);
            params.set_detect_language(true);
        }
        Some(lang) => {
            params.set_language(Some(lang));
        }
    }

    if let Some(prompt) = &config.initial_prompt {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            params.set_initial_prompt(trimmed);
        }
    }

    let progress = if config.show_progress {
        let pb = ProgressBar::new(100);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.magenta} [Whisper]    [{elapsed_precise}] [{bar:32.magenta/blue}] {pos}% ({eta})",
            )
            .expect("valid template")
            .progress_chars("#>-"),
        );
        let pb_clone = pb.clone();
        params.set_progress_callback_safe(move |pct: i32| {
            pb_clone.set_position(pct.clamp(0, 100) as u64);
        });
        Some(pb)
    } else {
        None
    };

    state
        .full(params, audio_16k_mono)
        .map_err(|e| LyricsError::Whisper(format!("Whisper inference failed: {e}")))?;

    if let Some(pb) = progress {
        pb.finish_with_message("transcription & DTW alignment complete");
    }

    let detected_language = get_lang_str(state.full_lang_id_from_state())
        .map(str::to_string)
        .or_else(|| config.language.clone());

    let eot_id = ctx.token_eot();
    let mut words = Vec::new();
    let mut segment_starts = HashSet::new();

    for segment in state.as_iter() {
        let seg_start_ms = centis_to_ms(segment.start_timestamp());
        let seg_end_ms = centis_to_ms(segment.end_timestamp()).max(seg_start_ms);

        let n_tokens = segment.n_tokens();
        let mut raw_tokens = Vec::with_capacity(n_tokens.max(0) as usize);

        for i in 0..n_tokens {
            let Some(tok) = segment.get_token(i) else {
                continue;
            };
            let data = tok.token_data();
            let is_special = tok.token_id() >= eot_id;
            let Ok(bytes) = tok.to_bytes() else {
                continue;
            };
            raw_tokens.push(RawToken {
                bytes: bytes.to_vec(),
                t0_cs: data.t0,
                t1_cs: data.t1,
                t_dtw_cs: data.t_dtw,
                is_special,
            });
        }

        let seg_words = aggregate_tokens_to_words(&raw_tokens, seg_start_ms, seg_end_ms);
        if !seg_words.is_empty() {
            segment_starts.insert(words.len());
            words.extend(seg_words);
        }
    }

    enforce_monotonic_words(&mut words);
    trim_words_to_vocal_energy(&mut words, audio_16k_mono);

    Ok(TranscriptionResult {
        detected_language,
        words,
        segment_starts,
    })
}

fn centis_to_ms(cs: i64) -> u64 {
    if cs <= 0 { 0 } else { (cs as u64) * 10 }
}

fn is_ascii_punctuation_bytes(bytes: &[u8]) -> bool {
    let trimmed = trim_ascii_whitespace(bytes);
    !trimmed.is_empty() && trimmed.iter().all(|b| b.is_ascii_punctuation())
}

fn token_dtw_ms(tok: &RawToken) -> Option<u64> {
    (tok.t_dtw_cs >= 0).then(|| centis_to_ms(tok.t_dtw_cs))
}

fn token_t0_ms(tok: &RawToken) -> Option<u64> {
    (tok.t0_cs >= 0).then(|| centis_to_ms(tok.t0_cs))
}

fn token_t1_ms(tok: &RawToken) -> Option<u64> {
    (tok.t1_cs >= 0).then(|| centis_to_ms(tok.t1_cs))
}

/// Resolves per-token `[start_ms, end_ms]` spans, accounting for Whisper DTW's
/// end-of-token bias on non-initial tokens while anchoring initial onset after pauses.
fn resolve_token_ranges(
    filtered: &[&RawToken],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> Vec<(u64, u64)> {
    let mut tok_ranges = Vec::with_capacity(filtered.len());
    let mut prev_spoken_end_ms: Option<u64> = None;

    for (idx, tok) in filtered.iter().enumerate() {
        // Standalone punctuation attaches to the preceding word without dragging its end
        // timestamp across breath pauses into the next phrase.
        if idx > 0 && is_ascii_punctuation_bytes(&tok.bytes) {
            let anchor = prev_spoken_end_ms.unwrap_or(seg_start_ms);
            tok_ranges.push((anchor, anchor));
            continue;
        }

        let is_segment_initial = prev_spoken_end_ms.is_none();
        let dtw_ms = token_dtw_ms(tok);
        let t0_ms = token_t0_ms(tok);
        let t1_ms = token_t1_ms(tok);

        let next_spoken_dtw = filtered[idx + 1..]
            .iter()
            .find(|t| !is_ascii_punctuation_bytes(&t.bytes))
            .and_then(|t| token_dtw_ms(t));

        let (mut start_ms, mut end_ms) = if is_segment_initial {
            // Segment-initial `t_dtw` anchors vocal onset after leading silence cleanly,
            // whereas `t0` often creeps early into silence.
            let onset = dtw_ms.or(t0_ms).unwrap_or(seg_start_ms);
            let next_continues_word = filtered.get(idx + 1).is_some_and(|next| {
                let norm = normalize_bpe_space_markers(&next.bytes);
                !norm.first().is_some_and(u8::is_ascii_whitespace)
                    && !is_ascii_punctuation_bytes(&next.bytes)
            });

            let offset = if let Some(next_dtw) = next_spoken_dtw {
                if let Some(t1) = t1_ms.filter(|&t1| t1 > onset + 40 && t1 <= next_dtw) {
                    t1
                } else if next_continues_word && next_dtw > onset {
                    next_dtw
                } else if next_dtw > onset + 60 {
                    // `dtw_ms` marks phrase onset while `next_dtw` often marks word 1's end;
                    // split the interval cleanly so token 0 keeps proportional duration.
                    onset + ((next_dtw - onset) * 45) / 100
                } else {
                    t1_ms.unwrap_or(seg_end_ms).max(onset + 40)
                }
            } else {
                t1_ms.unwrap_or(seg_end_ms).max(onset + 40)
            };
            (onset, offset)
        } else {
            let prev_end = prev_spoken_end_ms.unwrap_or(seg_start_ms);
            let start = prev_end.max(t0_ms.unwrap_or(prev_end).min(prev_end + 80));
            let end = match dtw_ms {
                Some(dtw) => dtw.max(start),
                None => t1_ms
                    .filter(|&t1| t1 > start)
                    .or_else(|| next_spoken_dtw.filter(|&nd| nd > start))
                    .unwrap_or(seg_end_ms.max(start + 30)),
            };
            (start, end)
        };

        if seg_end_ms > seg_start_ms {
            start_ms = start_ms.clamp(seg_start_ms, seg_end_ms);
            end_ms = end_ms.clamp(start_ms, seg_end_ms);
        }
        prev_spoken_end_ms = Some(end_ms);
        tok_ranges.push((start_ms, end_ms));
    }

    tok_ranges
}

/// Aggregates Whisper BPE tokens into clean display words with DTW/token timestamps.
///
/// Accumulates raw token bytes across subword boundaries before decoding UTF-8 so
/// multi-byte scripts (for example Devanagari or CJK) split across adjacent BPE
/// tokens reassemble without `U+FFFD` replacement characters.
pub fn aggregate_tokens_to_words(
    tokens: &[RawToken],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> Vec<TimedWord> {
    let filtered: Vec<&RawToken> = tokens
        .iter()
        .filter(|t| !t.is_special && !is_control_or_noise_bytes(&t.bytes))
        .collect();

    if filtered.is_empty() {
        return Vec::new();
    }

    let tok_ranges = resolve_token_ranges(&filtered, seg_start_ms, seg_end_ms);

    struct PendingWord {
        bytes: Vec<u8>,
        begin_ms: u64,
        end_ms: u64,
    }

    let flush_word = |words: &mut Vec<TimedWord>, pending: Option<PendingWord>| {
        if let Some(word) = pending {
            let text = String::from_utf8_lossy(&word.bytes).trim().to_string();
            if !text.is_empty() && !is_noise_phrase(&text) {
                words.push(TimedWord {
                    text,
                    begin_ms: word.begin_ms,
                    end_ms: word.end_ms,
                });
            }
        }
    };

    let mut words: Vec<TimedWord> = Vec::new();
    let mut current: Option<PendingWord> = None;
    let mut pending_word_break = false;

    for (tok, (start_ms, end_ms)) in filtered.iter().zip(tok_ranges) {
        let normalized = normalize_bpe_space_markers(&tok.bytes);
        let leading_ws = normalized.first().is_some_and(u8::is_ascii_whitespace);
        let trailing_ws = normalized.last().is_some_and(u8::is_ascii_whitespace);
        let starts_new_word = leading_ws || pending_word_break;
        let trimmed = trim_ascii_whitespace(&normalized);
        if trimmed.is_empty() {
            pending_word_break = true;
            continue;
        }
        pending_word_break = trailing_ws;

        let is_punct = is_ascii_punctuation_bytes(trimmed);
        if current.is_none() || (starts_new_word && !is_punct) {
            flush_word(&mut words, current.take());
            current = Some(PendingWord {
                bytes: trimmed.to_vec(),
                begin_ms: start_ms,
                end_ms: end_ms.max(start_ms + 30),
            });
        } else if let Some(word) = current.as_mut() {
            word.bytes.extend_from_slice(trimmed);
            if !is_punct {
                word.end_ms = word.end_ms.max(end_ms).max(word.begin_ms + 30);
            }
        }
    }
    flush_word(&mut words, current);

    words
}

fn normalize_bpe_space_markers(bytes: &[u8]) -> Vec<u8> {
    const GPT2_SPACE: &[u8] = "\u{0120}".as_bytes();
    const SPM_SPACE: &[u8] = "\u{2581}".as_bytes();

    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(GPT2_SPACE) {
            out.push(b' ');
            i += GPT2_SPACE.len();
        } else if bytes[i..].starts_with(SPM_SPACE) {
            out.push(b' ');
            i += SPM_SPACE.len();
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

fn trim_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map_or(start, |idx| idx + 1);
    &bytes[start..end]
}

fn is_control_or_noise_bytes(bytes: &[u8]) -> bool {
    let t = trim_ascii_whitespace(bytes);
    (t.starts_with(b"[_") && t.ends_with(b"]")) || (t.starts_with(b"<|") && t.ends_with(b"|>"))
}

fn is_noise_phrase(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let upper = t.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "[BLANK_AUDIO]" | "[MUSIC]" | "(MUSIC)" | "[APPLAUSE]" | "[SILENCE]" | "♪"
    )
}

fn enforce_monotonic_words(words: &mut [TimedWord]) {
    let mut prev_end = 0u64;
    for w in words.iter_mut() {
        if w.begin_ms < prev_end {
            w.begin_ms = prev_end;
        }
        if w.end_ms <= w.begin_ms {
            w.end_ms = w.begin_ms + 40;
        }
        prev_end = w.end_ms;
    }
}

/// Trims leading and trailing acoustic silence on phrase boundaries using 10 ms RMS energy.
///
/// Only trims edges adjoining an inter-word gap of at least 80 ms so connected
/// syllables mid-phrase are not fragmented at brief unvoiced consonants.
pub fn trim_words_to_vocal_energy(words: &mut [TimedWord], audio_16k: &[f32]) {
    const SAMPLES_PER_10MS: usize = 160;
    const MIN_GAP_FOR_TRIM_MS: u64 = 80;
    const ONSET_PREROLL_FRAMES: usize = 2; // 20 ms pre-roll for plosives/fricatives
    const RELEASE_TAIL_FRAMES: usize = 4; // 40 ms release tail
    const MIN_WORD_MS: u64 = 60;

    if words.is_empty() || audio_16k.len() < SAMPLES_PER_10MS {
        return;
    }

    let frame_rms: Vec<f32> = audio_16k
        .as_chunks::<SAMPLES_PER_10MS>()
        .0
        .iter()
        .map(|chunk| {
            let sum_sq = chunk.iter().map(|&s| s * s).sum::<f32>();
            (sum_sq / SAMPLES_PER_10MS as f32).sqrt()
        })
        .collect();
    if frame_rms.is_empty() {
        return;
    }

    let mut non_zero: Vec<f32> = frame_rms.iter().copied().filter(|&r| r > 1e-6).collect();
    if non_zero.is_empty() {
        return;
    }
    non_zero.sort_by(f32::total_cmp);
    let mut all_sorted = frame_rms.clone();
    all_sorted.sort_by(f32::total_cmp);

    let p90_speech = non_zero[(non_zero.len() * 9) / 10];
    let noise_p15 = all_sorted[(all_sorted.len() * 15) / 100];
    let active_thresh = (p90_speech * 0.05)
        .max(noise_p15 * 2.5)
        .max(0.002)
        .min((p90_speech * 0.25).max(0.002));

    let max_frame = frame_rms.len() - 1;
    for i in 0..words.len() {
        let gap_before = if i == 0 {
            words[0].begin_ms
        } else {
            words[i].begin_ms.saturating_sub(words[i - 1].end_ms)
        };
        let gap_after = words
            .get(i + 1)
            .map_or(u64::MAX, |n| n.begin_ms.saturating_sub(words[i].end_ms));

        let mut f_start = ((words[i].begin_ms / 10) as usize).min(max_frame);
        let mut f_end = ((words[i].end_ms / 10) as usize).min(max_frame);
        if f_end <= f_start {
            continue;
        }

        if gap_before >= MIN_GAP_FOR_TRIM_MS
            && let Some(rel) = frame_rms[f_start..=f_end]
                .iter()
                .position(|&r| r >= active_thresh)
        {
            let trimmed = (f_start + rel).saturating_sub(ONSET_PREROLL_FRAMES);
            if trimmed > f_start {
                f_start = trimmed.min(f_end);
            }
        }

        if gap_after >= MIN_GAP_FOR_TRIM_MS
            && let Some(rel) = frame_rms[f_start..=f_end]
                .iter()
                .rposition(|&r| r >= active_thresh)
        {
            let trimmed = (f_start + rel + 1 + RELEASE_TAIL_FRAMES).min(max_frame + 1);
            if trimmed < f_end {
                f_end = trimmed.max(f_start);
            }
        }

        let new_begin = (f_start as u64 * 10).max(words[i].begin_ms).min(
            words[i]
                .end_ms
                .saturating_sub(MIN_WORD_MS)
                .max(words[i].begin_ms),
        );
        let new_end = (f_end as u64 * 10)
            .min(words[i].end_ms)
            .max(new_begin + MIN_WORD_MS)
            .min(words[i].end_ms.max(words[i].begin_ms));
        words[i].begin_ms = new_begin;
        words[i].end_ms = new_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_dtw_presets_from_model_filenames() {
        assert!(matches!(
            infer_dtw_preset_from_path(Path::new("ggml-large-v3-turbo.bin")),
            Some(DtwModelPreset::LargeV3Turbo)
        ));
        assert!(matches!(
            infer_dtw_preset_from_path(Path::new("/models/ggml-base.en.bin")),
            Some(DtwModelPreset::BaseEn)
        ));
        assert!(matches!(
            infer_dtw_preset_from_path(Path::new("ggml-medium.bin")),
            Some(DtwModelPreset::Medium)
        ));
    }

    #[test]
    fn merges_bpe_subword_tokens_and_filters_specials() {
        // Real Whisper outputs `t_dtw` on phrase-initial token near onset and on
        // subsequent tokens near token offset, with standalone punctuation terminating
        // the preceding word without dragging across the following pause.
        let tokens = vec![
            RawToken {
                bytes: b"[_BEG_]".to_vec(),
                t0_cs: 0,
                t1_cs: 0,
                t_dtw_cs: -1,
                is_special: true,
            },
            RawToken {
                bytes: b" sync".to_vec(),
                t0_cs: 100,
                t1_cs: 130,
                t_dtw_cs: 102,
                is_special: false,
            },
            RawToken {
                bytes: b"hron".to_vec(),
                t0_cs: 130,
                t1_cs: 160,
                t_dtw_cs: 160,
                is_special: false,
            },
            RawToken {
                bytes: b"ization".to_vec(),
                t0_cs: 160,
                t1_cs: 210,
                t_dtw_cs: 210,
                is_special: false,
            },
            RawToken {
                bytes: b" rocks".to_vec(),
                t0_cs: 210,
                t1_cs: 260,
                t_dtw_cs: 266,
                is_special: false,
            },
            RawToken {
                bytes: b"!".to_vec(),
                t0_cs: 266,
                t1_cs: 280,
                t_dtw_cs: 290,
                is_special: false,
            },
        ];

        let mut words = aggregate_tokens_to_words(&tokens, 1000, 2900);
        enforce_monotonic_words(&mut words);

        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "synchronization");
        assert_eq!(words[0].begin_ms, 1020);
        assert_eq!(words[0].end_ms, 2100);
        assert_eq!(words[1].text, "rocks!");
        assert_eq!(words[1].begin_ms, 2100);
        assert_eq!(words[1].end_ms, 2660);
    }

    #[test]
    fn segment_final_word_does_not_collapse_to_stub_from_dtw_end_offset() {
        // Real Whisper token sequence for "... pretty face" at segment end:
        // " pretty": t0=8530, t1=9200, t_dtw=8680
        // " face":   t0=9200, t1=9680, t_dtw=9660
        let tokens = vec![
            RawToken {
                bytes: b" a".to_vec(),
                t0_cs: 842,
                t1_cs: 853,
                t_dtw_cs: 822,
                is_special: false,
            },
            RawToken {
                bytes: b" pretty".to_vec(),
                t0_cs: 853,
                t1_cs: 920,
                t_dtw_cs: 868,
                is_special: false,
            },
            RawToken {
                bytes: b" face".to_vec(),
                t0_cs: 920,
                t1_cs: 968,
                t_dtw_cs: 966,
                is_special: false,
            },
        ];

        let mut words = aggregate_tokens_to_words(&tokens, 8000, 9680);
        enforce_monotonic_words(&mut words);

        assert_eq!(words.len(), 3);
        assert_eq!(words[2].text, "face");
        assert!(words[2].begin_ms <= 9200);
        assert_eq!(words[2].end_ms, 9660);
        assert!(words[2].end_ms - words[2].begin_ms >= 400);
    }

    #[test]
    fn trims_leading_and_trailing_silence_via_rms_without_breaking_mid_phrase() {
        // 4 seconds at 16 kHz: silence 0..1000 ms, tone 1000..2000 ms, silence 2000..4000 ms
        let mut audio = vec![0.0f32; 16_000 * 4];
        for (i, sample) in audio[16_000..32_000].iter_mut().enumerate() {
            *sample = 0.25 * (i as f32 * 0.05).sin();
        }
        let mut words = vec![TimedWord {
            text: "Hey".into(),
            begin_ms: 400,
            end_ms: 2800,
        }];
        trim_words_to_vocal_energy(&mut words, &audio);
        assert!(words[0].begin_ms >= 950 && words[0].begin_ms <= 1050);
        assert!(words[0].end_ms >= 1980 && words[0].end_ms <= 2100);
    }

    #[test]
    fn merges_split_multibyte_utf8_tokens_without_replacement_char() {
        let word1 = " ख़ान्दानी".as_bytes();
        let word2 = " केसन".as_bytes();
        // Split right inside multi-byte Devanagari UTF-8 code points, including a standalone space token.
        let tokens = vec![
            RawToken {
                bytes: word1[..3].to_vec(), // space + first 2 bytes of 'ख'
                t0_cs: 10,
                t1_cs: 20,
                t_dtw_cs: 10,
                is_special: false,
            },
            RawToken {
                bytes: word1[3..8].to_vec(),
                t0_cs: 20,
                t1_cs: 35,
                t_dtw_cs: 20,
                is_special: false,
            },
            RawToken {
                bytes: word1[8..].to_vec(),
                t0_cs: 35,
                t1_cs: 50,
                t_dtw_cs: 35,
                is_special: false,
            },
            RawToken {
                bytes: b" ".to_vec(),
                t0_cs: 50,
                t1_cs: 55,
                t_dtw_cs: -1,
                is_special: false,
            },
            RawToken {
                bytes: word2[1..3].to_vec(), // starts with leading partial UTF-8 bytes after a whitespace token
                t0_cs: 55,
                t1_cs: 70,
                t_dtw_cs: 55,
                is_special: false,
            },
            RawToken {
                bytes: word2[3..].to_vec(),
                t0_cs: 70,
                t1_cs: 90,
                t_dtw_cs: 70,
                is_special: false,
            },
        ];

        let words = aggregate_tokens_to_words(&tokens, 0, 1000);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "ख़ान्दानी");
        assert_eq!(words[1].text, "केसन");
        assert!(!words.iter().any(|w| w.text.contains('\u{FFFD}')));
    }
}
