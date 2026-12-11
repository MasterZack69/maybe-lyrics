use std::borrow::Cow;
use std::path::Path;

use indicatif::{ProgressBar, ProgressStyle};
use ort::session::SessionInputValue;
use ort::value::{Tensor, ValueType};

use crate::align::{
    AlignmentStats, ParsedLyrics, ReferenceLine, split_display_words, split_lines_into_divs_by_gap,
};
use crate::error::{LyricsError, Result};
use crate::models::missing_mms_aligner_hint;
use crate::roformer::{OrtExecutionProvider, build_ort_run_options, build_ort_session};
use crate::ttml::{LyricDiv, LyricLine, TimedWord};

/// Sampling rate expected by `mms-300m-1130-forced-aligner`.
pub const MMS_SAMPLE_RATE: u32 = 16_000;
/// Wav2Vec2 feature-extractor stride in 16 kHz samples (20 ms per CTC frame).
pub const MMS_CONV_STRIDE: usize = 320;
/// Duration of one CTC frame in milliseconds.
pub const MMS_FRAME_MS: u64 = 20;
/// Tail samples needed past the last stride boundary so Wav2Vec2 conv layers yield exact frame counts.
const WAV2VEC2_RECEPTIVE_TAIL: usize = 80;
/// Maximum core frames per forward chunk (16.0 s = 800 frames).
const CORE_FRAMES_PER_CHUNK: usize = 800;
/// Context overlap frames on each side of a chunk (2.0 s = 100 frames).
const CONTEXT_FRAMES: usize = 100;

/// CTC blank token ID in MMS-300M `vocab.json`.
pub const MMS_BLANK_ID: u8 = 0;
/// Total vocabulary size in MMS-300M `vocab.json`.
pub const MMS_VOCAB_SIZE: usize = 31;

/// LRC pre-roll slack allowed before a line's `[mm:ss.xxx]` cue (ms).
const LRC_PRE_SLACK_MS: u64 = 2500;
/// LRC post-roll slack allowed after the next line's `[mm:ss.xxx]` cue (ms).
const LRC_POST_SLACK_MS: u64 = 900;

/// Penalty per additional frame spent staying in a blank state *within* a single word.
const INTRA_WORD_BLANK_STAY_PENALTY: f32 = 0.25;
/// Stronger intra-word blank stay penalty when vocal RMS is silent (prevents spanning pauses).
const INTRA_WORD_SILENT_BLANK_STAY_PENALTY: f32 = 0.90;
/// Gentle penalty on quiet blank frames between two tightly bound words of the same clause
/// (no punctuation separator), preventing isolated 1-letter words like `I` from floating away.
const INTRA_CLAUSE_SILENT_BLANK_STAY_PENALTY: f32 = 0.15;

const NEG_INF: f32 = -1.0e30;

/// Runtime options for MMS-300M CTC forced alignment.
#[derive(Debug, Clone)]
pub struct CtcAlignConfig<'a> {
    pub model_path: &'a Path,
    pub dylib_path: Option<&'a Path>,
    pub execution_provider: OrtExecutionProvider,
    pub no_gpu: bool,
    pub threads: usize,
    pub show_progress: bool,
}

/// Maps a normalized lowercase MMS token character to its `vocab.json` ID.
pub fn char_to_mms_id(ch: char) -> Option<u8> {
    let id = match ch {
        'a' => 4,
        'i' => 5,
        'e' => 6,
        'n' => 7,
        'o' => 8,
        'u' => 9,
        't' => 10,
        's' => 11,
        'r' => 12,
        'm' => 13,
        'k' => 14,
        'l' => 15,
        'd' => 16,
        'g' => 17,
        'h' => 18,
        'y' => 19,
        'b' => 20,
        'p' => 21,
        'w' => 22,
        'c' => 23,
        'v' => 24,
        'j' => 25,
        'z' => 26,
        'f' => 27,
        '\'' => 28,
        'q' => 29,
        'x' => 30,
        _ => return None,
    };
    Some(id)
}

fn push_folded_latin(ch: char, out: &mut String) {
    for lc in ch.to_lowercase() {
        match lc {
            'a'..='z' => out.push(lc),
            '\'' | '\u{2019}' | '\u{2018}' | '\u{02BC}' => out.push('\''),
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' => out.push('a'),
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => out.push('e'),
            'í' | 'ì' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => out.push('i'),
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' | 'ŏ' | 'ő' => out.push('o'),
            'ú' | 'ù' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => out.push('u'),
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => out.push('c'),
            'ñ' | 'ń' | 'ņ' | 'ň' => out.push('n'),
            'ś' | 'ŝ' | 'ş' | 'š' => out.push('s'),
            'ý' | 'ÿ' | 'ŷ' => out.push('y'),
            'ź' | 'ż' | 'ž' => out.push('z'),
            'ř' | 'ŕ' | 'ŗ' => out.push('r'),
            'ď' | 'đ' | 'ð' => out.push('d'),
            'ł' | 'ĺ' | 'ļ' | 'ľ' => out.push('l'),
            'ť' | 'ţ' | 'ŧ' => out.push('t'),
            'ğ' | 'ĝ' | 'ġ' | 'ģ' => out.push('g'),
            'ß' => out.push_str("ss"),
            'æ' => out.push_str("ae"),
            'œ' => out.push_str("oe"),
            'þ' => out.push_str("th"),
            _ => {}
        }
    }
}

/// Normalizes a single display word token into MMS-300M vocabulary IDs.
///
/// Outer apostrophes (e.g. `'cause`, `runnin'`) are trimmed while word-internal
/// apostrophes (e.g. `don't`, `tongue's`) are preserved.
pub fn normalize_word_for_mms(word: &str) -> Vec<u8> {
    let mut folded = String::with_capacity(word.len());
    for ch in word.chars() {
        push_folded_latin(ch, &mut folded);
    }
    let trimmed = folded.trim_matches('\'');
    trimmed.chars().filter_map(char_to_mms_id).collect()
}

/// Returns the fraction `[0.0, 1.0]` of reference lyric words that normalize to
/// at least one MMS-300M vocabulary token.
pub fn alignable_word_fraction(parsed: &ParsedLyrics) -> f32 {
    let mut total = 0usize;
    let mut alignable = 0usize;
    for section in &parsed.sections {
        for line in section {
            for raw_word in split_display_words(&line.text) {
                total += 1;
                if !normalize_word_for_mms(&raw_word).is_empty() {
                    alignable += 1;
                }
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        alignable as f32 / total as f32
    }
}

fn samples_for_frames(frames: usize) -> usize {
    frames * MMS_CONV_STRIDE + WAV2VEC2_RECEPTIVE_TAIL
}

/// Applies Wav2Vec2 zero-mean, unit-variance normalization (`(x - mean) / sqrt(var + 1e-7)`).
/// Leaves nearly silent signals untouched so instrumental noise floors are not amplified.
pub fn normalize_waveform_globally(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let n = samples.len() as f64;
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = samples
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    if var <= 1e-12 {
        return samples.to_vec();
    }
    let inv_std = 1.0 / (var + 1.0e-7).sqrt();
    samples
        .iter()
        .map(|&x| ((f64::from(x) - mean) * inv_std) as f32)
        .collect()
}

fn log_softmax_frame(logits: &[f32]) -> [f32; MMS_VOCAB_SIZE] {
    let mut out = [0.0f32; MMS_VOCAB_SIZE];
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += f64::from(v - max_v).exp();
    }
    let log_denom = f64::from(max_v) + sum_exp.ln();
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        *dst = (f64::from(v) - log_denom) as f32;
    }
    out
}

fn inspect_ctc_contract(
    session: &ort::session::Session,
) -> Result<(String, Option<String>, String)> {
    let inputs = session.inputs();
    let input_values_name = inputs
        .iter()
        .find(|i| i.name() == "input_values")
        .or_else(|| inputs.first())
        .ok_or_else(|| LyricsError::ModelSchema("MMS ONNX model has no inputs".into()))?
        .name()
        .to_string();

    let attention_mask_name = inputs
        .iter()
        .find(|i| i.name() == "attention_mask")
        .map(|i| i.name().to_string());

    let output = session
        .outputs()
        .first()
        .ok_or_else(|| LyricsError::ModelSchema("MMS ONNX model has no outputs".into()))?;
    let ValueType::Tensor { shape, .. } = output.dtype() else {
        return Err(LyricsError::ModelSchema(format!(
            "expected tensor output for `{}`, found non-tensor type",
            output.name()
        )));
    };
    if shape.len() != 3 || (shape[2] > 0 && shape[2] != MMS_VOCAB_SIZE as i64) {
        return Err(LyricsError::ModelSchema(format!(
            "expected `[batch, frames, {MMS_VOCAB_SIZE}]` logits output for `{}`, got {shape:?}",
            output.name()
        )));
    }

    Ok((
        input_values_name,
        attention_mask_name,
        output.name().to_string(),
    ))
}

fn extract_song_log_probs(
    audio_16k: &[f32],
    config: &CtcAlignConfig<'_>,
) -> Result<(Vec<[f32; MMS_VOCAB_SIZE]>, &'static str)> {
    if !config.model_path.exists() {
        return Err(LyricsError::MissingModel {
            path: config.model_path.to_path_buf(),
            hint: missing_mms_aligner_hint(config.model_path),
        });
    }

    let ort_handle = build_ort_session(
        config.model_path,
        "MMS-300M CTC Aligner",
        config.dylib_path,
        config.execution_provider,
        config.no_gpu,
        config.threads,
    )?;
    let mut session = ort_handle.session;
    let active_ep = ort_handle.active_ep_name;
    let run_options = build_ort_run_options(active_ep)?;

    let (input_values_name, attention_mask_name, output_name) = inspect_ctc_contract(&session)?;
    let normalized = normalize_waveform_globally(audio_16k);
    let total_frames = audio_16k.len().div_ceil(MMS_CONV_STRIDE).max(1);
    let total_chunks = total_frames.div_ceil(CORE_FRAMES_PER_CHUNK);

    let progress = if config.show_progress {
        let pb = ProgressBar::new(total_chunks as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.cyan} [MMS-CTC]    [{elapsed_precise}] [{bar:32.cyan/blue}] {pos}/{len} chunks ({eta})",
            )
            .expect("valid template")
            .progress_chars("#>-"),
        );
        Some(pb)
    } else {
        None
    };

    let mut song_log_probs = Vec::with_capacity(total_frames);
    let mut core_start_f = 0usize;

    while core_start_f < total_frames {
        let core_end_f = (core_start_f + CORE_FRAMES_PER_CHUNK).min(total_frames);
        let ctx_left_f = core_start_f.min(CONTEXT_FRAMES);
        let win_start_f = core_start_f - ctx_left_f;
        let win_end_f = (core_end_f + CONTEXT_FRAMES).min(total_frames);
        let win_frames = win_end_f - win_start_f;
        let req_samples = samples_for_frames(win_frames);

        let sample_start = win_start_f * MMS_CONV_STRIDE;
        let sample_end = (sample_start + req_samples).min(normalized.len());
        let mut chunk = vec![0.0f32; req_samples];
        if sample_start < sample_end {
            let copy_len = sample_end - sample_start;
            chunk[..copy_len].copy_from_slice(&normalized[sample_start..sample_end]);
        }

        let input_tensor = Tensor::from_array(([1usize, req_samples], chunk))
            .map_err(|e| LyricsError::Ort(format!("failed creating MMS input tensor: {e}")))?;

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(2);
        inputs.push((
            Cow::Borrowed(input_values_name.as_str()),
            input_tensor.into(),
        ));
        if let Some(mask_name) = &attention_mask_name {
            let mask_tensor = Tensor::from_array(([1usize, req_samples], vec![1i64; req_samples]))
                .map_err(|e| LyricsError::Ort(format!("failed creating MMS mask tensor: {e}")))?;
            inputs.push((Cow::Borrowed(mask_name.as_str()), mask_tensor.into()));
        }

        let outputs = session
            .run_with_options(inputs, &run_options)
            .map_err(|e| LyricsError::Ort(format!("MMS CTC inference failed: {e}")))?;

        let (shape, data) = outputs[output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| LyricsError::Ort(format!("failed extracting MMS logits tensor: {e}")))?;
        if shape.len() != 3 || shape[2] as usize != MMS_VOCAB_SIZE {
            return Err(LyricsError::ModelSchema(format!(
                "unexpected MMS output tensor shape {shape:?}"
            )));
        }

        let out_frames = shape[1].max(0) as usize;
        let want_frames = core_end_f - core_start_f;
        let take_end_f = (ctx_left_f + want_frames).min(out_frames);
        for f in ctx_left_f..take_end_f {
            let base = f * MMS_VOCAB_SIZE;
            song_log_probs.push(log_softmax_frame(&data[base..base + MMS_VOCAB_SIZE]));
        }

        if let Some(pb) = &progress {
            pb.inc(1);
        }
        core_start_f = core_end_f;
    }

    if let Some(pb) = progress {
        pb.finish_with_message("CTC emissions ready");
    }

    Ok((song_log_probs, active_ep))
}

#[derive(Debug, Clone, Copy)]
struct WordTargetInfo {
    flat_line_idx: usize,
    word_idx: usize,
    char_start: usize,
    char_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct CharSpanFrames {
    start_frame: usize,
    end_frame: usize,
}

fn build_feasible_state_bounds(
    targets: &[u8],
    char_windows: &[(usize, usize)],
    total_frames: usize,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let num_chars = targets.len();
    if num_chars == 0 || total_frames == 0 {
        return Err(LyricsError::Alignment(
            "cannot run CTC alignment on empty targets or audio".into(),
        ));
    }

    let repeat_gaps: Vec<usize> = (1..num_chars)
        .map(|i| usize::from(targets[i] == targets[i - 1]))
        .collect();
    let min_frames_needed = num_chars + repeat_gaps.iter().sum::<usize>();
    if total_frames < min_frames_needed {
        return Err(LyricsError::Alignment(format!(
            "audio too short for CTC alignment: need at least {min_frames_needed} frames ({} ms), got {total_frames} frames ({} ms)",
            min_frames_needed as u64 * MMS_FRAME_MS,
            total_frames as u64 * MMS_FRAME_MS
        )));
    }

    let mut global_min_f = vec![0usize; num_chars];
    for c in 1..num_chars {
        let step = 1 + repeat_gaps[c - 1];
        global_min_f[c] = global_min_f[c - 1] + step;
    }
    let mut global_max_f = vec![0usize; num_chars];
    global_max_f[num_chars - 1] = total_frames - 1;
    for c in (0..num_chars - 1).rev() {
        let step = 1 + repeat_gaps[c];
        global_max_f[c] = global_max_f[c + 1] - step;
    }

    let mut char_lo = Vec::with_capacity(num_chars);
    let mut char_hi = Vec::with_capacity(num_chars);
    for c in 0..num_chars {
        let (raw_lo, raw_hi) = char_windows[c];
        let lo = raw_lo.clamp(global_min_f[c], global_max_f[c]);
        let hi = raw_hi.clamp(lo, global_max_f[c]);
        char_lo.push(lo);
        char_hi.push(hi);
    }

    for c in 1..num_chars {
        let step = 1 + repeat_gaps[c - 1];
        char_lo[c] = char_lo[c].max(char_lo[c - 1] + step);
        if char_hi[c] < char_lo[c] {
            char_hi[c] = char_lo[c];
        }
    }
    for c in (0..num_chars - 1).rev() {
        let step = 1 + repeat_gaps[c];
        char_hi[c] = char_hi[c].min(char_hi[c + 1] - step);
        if char_lo[c] > char_hi[c] {
            char_lo[c] = char_hi[c];
        }
    }

    let num_states = num_chars * 2 + 1;
    let mut state_lo = vec![0usize; num_states];
    let mut state_hi = vec![0usize; num_states];

    state_lo[0] = 0;
    state_hi[0] = char_hi[0];
    for c in 0..num_chars {
        state_lo[2 * c + 1] = char_lo[c];
        state_hi[2 * c + 1] = char_hi[c];
        if c + 1 < num_chars {
            state_lo[2 * c + 2] = char_lo[c] + 1;
            state_hi[2 * c + 2] = char_hi[c + 1] - 1;
        }
    }
    state_lo[num_states - 1] = (char_lo[num_chars - 1] + 1).min(total_frames - 1);
    state_hi[num_states - 1] = total_frames - 1;

    Ok((state_lo, state_hi))
}

fn compute_quiet_frame_flags(audio_16k: &[f32], total_frames: usize) -> Vec<bool> {
    if audio_16k.is_empty() || total_frames == 0 {
        return vec![false; total_frames];
    }
    let mut rms = Vec::with_capacity(total_frames);
    for f in 0..total_frames {
        let start = (f * MMS_CONV_STRIDE).min(audio_16k.len());
        let end = (start + MMS_CONV_STRIDE).min(audio_16k.len());
        if end <= start {
            rms.push(0.0);
        } else {
            let sum_sq: f32 = audio_16k[start..end].iter().map(|&x| x * x).sum();
            rms.push((sum_sq / (end - start) as f32).sqrt());
        }
    }

    let mut non_zero: Vec<f32> = rms.iter().copied().filter(|&r| r > 1e-6).collect();
    if non_zero.is_empty() {
        return vec![false; total_frames];
    }
    non_zero.sort_by(f32::total_cmp);
    let mut all_sorted = rms.clone();
    all_sorted.sort_by(f32::total_cmp);

    let p90_speech = non_zero[(non_zero.len() * 9) / 10];
    let noise_p15 = all_sorted[(all_sorted.len() * 15) / 100];
    let active_thresh = (p90_speech * 0.03)
        .max(noise_p15 * 2.5)
        .max(0.0015)
        .min((p90_speech * 0.15).max(0.0015));

    rms.into_iter().map(|r| r < active_thresh).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlankKind {
    PhraseBoundary,
    IntraClause,
    IntraWord,
}

fn ctc_viterbi_align_windowed(
    log_probs: &[[f32; MMS_VOCAB_SIZE]],
    targets: &[u8],
    char_word_ids: &[usize],
    word_allows_pause_before: &[bool],
    char_windows: &[(usize, usize)],
    quiet_frames: &[bool],
) -> Result<Vec<CharSpanFrames>> {
    let total_frames = log_probs.len();
    let num_chars = targets.len();
    let num_states = num_chars * 2 + 1;
    let (state_lo, state_hi) = build_feasible_state_bounds(targets, char_windows, total_frames)?;

    let mut states = Vec::with_capacity(num_states);
    let mut blank_kinds = vec![BlankKind::PhraseBoundary; num_states];
    for s in 0..num_states {
        if s % 2 == 0 {
            states.push(MMS_BLANK_ID);
            if s > 0 && s + 1 < num_states {
                let c_prev = (s / 2) - 1;
                let c_next = s / 2;
                let w_prev = char_word_ids[c_prev];
                let w_next = char_word_ids[c_next];
                if w_prev == w_next {
                    blank_kinds[s] = BlankKind::IntraWord;
                } else if !word_allows_pause_before[w_next] {
                    blank_kinds[s] = BlankKind::IntraClause;
                }
            }
        } else {
            states.push(targets[s / 2]);
        }
    }

    let mut frame_s_lo = vec![0usize; total_frames];
    let mut frame_s_hi = vec![0usize; total_frames];
    let mut p_lo = 0usize;
    let mut p_hi = 0usize;
    for f in 0..total_frames {
        while p_lo < num_states && state_hi[p_lo] < f {
            p_lo += 1;
        }
        while p_hi + 1 < num_states && state_lo[p_hi + 1] <= f {
            p_hi += 1;
        }
        frame_s_lo[f] = p_lo;
        frame_s_hi[f] = p_hi.max(p_lo);
    }

    let total_cells: usize = (0..total_frames)
        .map(|f| frame_s_hi[f] - frame_s_lo[f] + 1)
        .sum();
    let mut bp = vec![0u8; total_cells];
    let mut frame_offsets = Vec::with_capacity(total_frames);

    let mut prev_scores = vec![NEG_INF; num_states];
    let mut curr_scores = vec![NEG_INF; num_states];

    frame_offsets.push(0usize);
    prev_scores[0] = log_probs[0][MMS_BLANK_ID as usize];
    if num_states > 1 && frame_s_lo[0] <= 1 && 1 <= frame_s_hi[0] {
        prev_scores[1] = log_probs[0][states[1] as usize];
    }

    let mut cell_cursor = frame_s_hi[0] - frame_s_lo[0] + 1;
    for f in 1..total_frames {
        let lp = &log_probs[f];
        let is_quiet = quiet_frames.get(f).copied().unwrap_or(false);
        let intra_word_pen = if is_quiet {
            INTRA_WORD_SILENT_BLANK_STAY_PENALTY
        } else {
            INTRA_WORD_BLANK_STAY_PENALTY
        };
        let intra_clause_pen = if is_quiet {
            INTRA_CLAUSE_SILENT_BLANK_STAY_PENALTY
        } else {
            0.0
        };

        let s_lo = frame_s_lo[f];
        let s_hi = frame_s_hi[f];
        let prev_lo = frame_s_lo[f - 1];
        let prev_hi = frame_s_hi[f - 1];
        frame_offsets.push(cell_cursor);

        for s in s_lo..=s_hi {
            let mut best_step = 0u8;
            let mut best_score = if s >= prev_lo && s <= prev_hi {
                let stay_pen = match blank_kinds[s] {
                    BlankKind::IntraWord => intra_word_pen,
                    BlankKind::IntraClause => intra_clause_pen,
                    BlankKind::PhraseBoundary => 0.0,
                };
                prev_scores[s] - stay_pen
            } else {
                NEG_INF
            };

            if s > 0 && s > prev_lo && s - 1 <= prev_hi && prev_scores[s - 1] > best_score {
                best_score = prev_scores[s - 1];
                best_step = 1;
            }

            if s > 1
                && states[s] != MMS_BLANK_ID
                && states[s] != states[s - 2]
                && s - 2 >= prev_lo
                && s - 2 <= prev_hi
                && prev_scores[s - 2] > best_score
            {
                best_score = prev_scores[s - 2];
                best_step = 2;
            }

            curr_scores[s] = best_score + lp[states[s] as usize];
            bp[cell_cursor + (s - s_lo)] = best_step;
        }

        prev_scores[prev_lo..=prev_hi].fill(NEG_INF);
        prev_scores[s_lo..=s_hi].copy_from_slice(&curr_scores[s_lo..=s_hi]);
        curr_scores[s_lo..=s_hi].fill(NEG_INF);
        cell_cursor += s_hi - s_lo + 1;
    }

    let last_f = total_frames - 1;
    let last_lo = frame_s_lo[last_f];
    let last_hi = frame_s_hi[last_f];
    let mut state = (num_states - 1).clamp(last_lo, last_hi);
    if num_states > 1
        && num_states - 2 >= last_lo
        && num_states - 2 <= last_hi
        && prev_scores[num_states - 2] > prev_scores[state]
    {
        state = num_states - 2;
    }

    let mut state_path = vec![0usize; total_frames];
    state_path[last_f] = state;
    for f in (1..total_frames).rev() {
        let step = bp[frame_offsets[f] + (state - frame_s_lo[f])] as usize;
        state = state.saturating_sub(step);
        state_path[f - 1] = state;
    }

    let mut char_first = vec![usize::MAX; num_chars];
    let mut char_last = vec![0usize; num_chars];
    for (f, &s) in state_path.iter().enumerate() {
        if s % 2 == 1 {
            let c = s / 2;
            char_first[c] = char_first[c].min(f);
            char_last[c] = f + 1;
        }
    }

    let mut spans = Vec::with_capacity(num_chars);
    for c in 0..num_chars {
        if char_first[c] == usize::MAX {
            return Err(LyricsError::Alignment(format!(
                "CTC alignment dropped target character at index {c}"
            )));
        }
        spans.push(CharSpanFrames {
            start_frame: char_first[c],
            end_frame: char_last[c],
        });
    }
    Ok(spans)
}

fn compute_lrc_line_frame_windows(
    lines: &[&ReferenceLine],
    has_lrc_timestamps: bool,
    total_frames: usize,
    total_duration_ms: u64,
) -> Vec<(usize, usize)> {
    let last_frame = total_frames.saturating_sub(1);
    if !has_lrc_timestamps {
        return vec![(0, last_frame); lines.len()];
    }

    let ms_to_frame = |ms: u64| ((ms / MMS_FRAME_MS) as usize).min(last_frame);
    let mut next_ts_ms = vec![total_duration_ms; lines.len()];
    let mut seen_ts = total_duration_ms;
    for idx in (0..lines.len()).rev() {
        if let Some(ts) = lines[idx].begin_hint_ms {
            next_ts_ms[idx] = seen_ts;
            seen_ts = ts;
        } else {
            next_ts_ms[idx] = seen_ts;
        }
    }

    let mut windows = Vec::with_capacity(lines.len());
    let mut prev_start_ms = 0u64;
    for (idx, line) in lines.iter().enumerate() {
        let start_ms = line.begin_hint_ms.unwrap_or(prev_start_ms);
        prev_start_ms = start_ms;
        let end_ms = line
            .end_hint_ms
            .unwrap_or_else(|| next_ts_ms[idx].max(start_ms))
            .min(total_duration_ms);
        let win_lo_ms = start_ms.saturating_sub(LRC_PRE_SLACK_MS);
        let win_hi_ms = end_ms
            .saturating_add(LRC_POST_SLACK_MS)
            .min(total_duration_ms);
        windows.push((ms_to_frame(win_lo_ms), ms_to_frame(win_hi_ms)));
    }
    windows
}

fn fill_unalignable_words_in_line(
    words: &mut [Option<TimedWord>],
    raw_words: &[String],
    fallback_start_ms: u64,
    fallback_end_ms: u64,
) -> Vec<TimedWord> {
    let mut resolved = Vec::with_capacity(words.len());
    let mut prev_end = fallback_start_ms;

    let mut i = 0usize;
    while i < words.len() {
        if let Some(tw) = words[i].take() {
            prev_end = tw.end_ms.max(prev_end);
            resolved.push(tw);
            i += 1;
            continue;
        }

        let run_start = i;
        while i < words.len() && words[i].is_none() {
            i += 1;
        }
        let next_begin = words[i..]
            .iter()
            .flatten()
            .next()
            .map(|w| w.begin_ms)
            .unwrap_or(fallback_end_ms)
            .max(prev_end);
        let span_start = prev_end;
        let count = (i - run_start) as u64;
        let span_end = next_begin.max(span_start + 40 * count);
        for offset in 0..count {
            let b = span_start + ((span_end - span_start) * offset) / count;
            let e = (span_start + ((span_end - span_start) * (offset + 1)) / count).max(b + 40);
            resolved.push(TimedWord {
                text: raw_words[run_start + offset as usize].clone(),
                begin_ms: b,
                end_ms: e,
            });
            prev_end = e;
        }
    }

    resolved
}

/// Aligns structured reference lyrics (`.txt` or line-timed `.lrc`) directly against
/// 16 kHz mono vocals using MMS-300M CTC forced alignment, returning TTML sections.
pub fn align_parsed_lyrics_ctc(
    audio_16k: &[f32],
    parsed: &ParsedLyrics,
    total_duration_ms: u64,
    config: &CtcAlignConfig<'_>,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    let flat_lines: Vec<(usize, &ReferenceLine)> = parsed
        .sections
        .iter()
        .enumerate()
        .flat_map(|(sec_idx, lines)| lines.iter().map(move |l| (sec_idx, l)))
        .collect();
    if flat_lines.is_empty() {
        return Err(LyricsError::Alignment("reference lyrics are empty".into()));
    }

    let (log_probs, active_ep) = extract_song_log_probs(audio_16k, config)?;
    tracing::info!(
        execution_provider = active_ep,
        frames = log_probs.len(),
        "Extracted MMS-300M CTC emissions"
    );

    let refs: Vec<&ReferenceLine> = flat_lines.iter().map(|&(_, l)| l).collect();
    let line_windows = compute_lrc_line_frame_windows(
        &refs,
        parsed.has_lrc_timestamps,
        log_probs.len(),
        total_duration_ms,
    );

    let mut line_raw_words: Vec<Vec<String>> = Vec::with_capacity(flat_lines.len());
    let mut line_timed_slots: Vec<Vec<Option<TimedWord>>> = Vec::with_capacity(flat_lines.len());
    let mut word_infos: Vec<WordTargetInfo> = Vec::new();
    let mut word_allows_pause_before: Vec<bool> = Vec::new();
    let mut targets: Vec<u8> = Vec::new();
    let mut char_word_ids: Vec<usize> = Vec::new();
    let mut char_windows: Vec<(usize, usize)> = Vec::new();
    let mut total_words = 0usize;

    for (flat_idx, &(_, line)) in flat_lines.iter().enumerate() {
        let raw_words = split_display_words(&line.text);
        let slots = vec![None; raw_words.len()];
        let win = line_windows[flat_idx];
        let mut prev_ended_with_pause_punct = true;
        for (word_idx, raw) in raw_words.iter().enumerate() {
            total_words += 1;
            let starts_with_open_group = raw.starts_with('(') || raw.starts_with('[');
            let ends_with_pause_punct =
                raw.ends_with([',', '.', '!', '?', ';', ':', ')', ']', '—']);
            let norm = normalize_word_for_mms(raw);
            if norm.is_empty() {
                prev_ended_with_pause_punct = true;
                continue;
            }
            let global_word_id = word_infos.len();
            word_allows_pause_before
                .push(word_idx == 0 || prev_ended_with_pause_punct || starts_with_open_group);
            let char_start = targets.len();
            targets.extend_from_slice(&norm);
            let char_end = targets.len();
            char_word_ids.resize(char_end, global_word_id);
            char_windows.resize(char_end, win);
            word_infos.push(WordTargetInfo {
                flat_line_idx: flat_idx,
                word_idx,
                char_start,
                char_end,
            });
            prev_ended_with_pause_punct = ends_with_pause_punct;
        }
        line_raw_words.push(raw_words);
        line_timed_slots.push(slots);
    }

    if word_infos.is_empty() {
        return Err(LyricsError::Alignment(
            "reference lyrics produced zero alignable MMS CTC tokens".into(),
        ));
    }

    let quiet_frames = compute_quiet_frame_flags(audio_16k, log_probs.len());
    let char_spans = ctc_viterbi_align_windowed(
        &log_probs,
        &targets,
        &char_word_ids,
        &word_allows_pause_before,
        &char_windows,
        &quiet_frames,
    )?;

    for info in &word_infos {
        let start_f = char_spans[info.char_start].start_frame;
        let end_f = char_spans[info.char_end - 1].end_frame;
        let begin_ms = (start_f as u64) * MMS_FRAME_MS;
        let end_ms = ((end_f as u64) * MMS_FRAME_MS).max(begin_ms + MMS_FRAME_MS);
        let display = line_raw_words[info.flat_line_idx][info.word_idx].clone();
        line_timed_slots[info.flat_line_idx][info.word_idx] = Some(TimedWord {
            text: display,
            begin_ms,
            end_ms,
        });
    }

    finalize_aligned_divs(
        parsed,
        &flat_lines,
        &line_raw_words,
        &mut line_timed_slots,
        total_duration_ms,
        total_words,
    )
}

pub(crate) fn finalize_aligned_divs(
    parsed: &ParsedLyrics,
    flat_lines: &[(usize, &ReferenceLine)],
    line_raw_words: &[Vec<String>],
    line_timed_slots: &mut [Vec<Option<TimedWord>>],
    total_duration_ms: u64,
    total_words: usize,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    let matched_words: usize = line_timed_slots
        .iter()
        .flat_map(|row| row.iter())
        .filter(|slot| slot.is_some())
        .count();

    let mut section_buckets: Vec<Vec<LyricLine>> = vec![Vec::new(); parsed.sections.len()];
    let mut cursor_ms = 0u64;
    let mut line_counter = 1usize;

    for (flat_idx, &(sec_idx, line_ref)) in flat_lines.iter().enumerate() {
        let fallback_start = line_ref.begin_hint_ms.unwrap_or(cursor_ms).max(cursor_ms);
        let next_start = line_timed_slots[flat_idx + 1..]
            .iter()
            .flat_map(|s| s.iter().flatten())
            .next()
            .map(|w| w.begin_ms)
            .or_else(|| {
                flat_lines
                    .get(flat_idx + 1)
                    .and_then(|(_, l)| l.begin_hint_ms)
            })
            .unwrap_or(total_duration_ms);

        let words = fill_unalignable_words_in_line(
            &mut line_timed_slots[flat_idx],
            &line_raw_words[flat_idx],
            fallback_start,
            next_start,
        );
        if words.is_empty() {
            continue;
        }
        let begin_ms = words.first().map_or(fallback_start, |w| w.begin_ms);
        let end_ms = words.last().map_or(begin_ms, |w| w.end_ms);
        cursor_ms = end_ms;

        section_buckets[sec_idx].push(LyricLine {
            key: format!("L{line_counter}"),
            agent: String::from("v1"),
            begin_ms,
            end_ms,
            words,
        });
        line_counter += 1;
    }

    let mut divs = Vec::new();
    for (sec_idx, section_lines) in section_buckets.into_iter().enumerate() {
        if section_lines.is_empty() {
            continue;
        }
        let song_part = parsed.sections[sec_idx]
            .first()
            .map_or_else(|| String::from("Verse"), |l| l.section.clone());
        if parsed.has_lrc_timestamps && !parsed.has_explicit_sections {
            divs.extend(split_lines_into_divs_by_gap(
                section_lines,
                &song_part,
                3500,
            ));
        } else {
            let begin_ms = section_lines.first().map_or(0, |l| l.begin_ms);
            let end_ms = section_lines.last().map_or(begin_ms, |l| l.end_ms);
            divs.push(LyricDiv {
                song_part,
                begin_ms,
                end_ms,
                lines: section_lines,
            });
        }
    }

    let interpolated_words = total_words.saturating_sub(matched_words);
    Ok((
        divs,
        AlignmentStats {
            total_words,
            matched_words,
            interpolated_words,
        },
    ))
}

/// Converts already-grouped untimed TTML divs (e.g. from Whisper) into a temporary
/// `ParsedLyrics` using each line's `[begin_ms, end_ms]` as window hints for CTC polish.
pub fn parsed_lyrics_from_divs(divs: &[LyricDiv]) -> ParsedLyrics {
    let sections = divs
        .iter()
        .map(|div| {
            div.lines
                .iter()
                .map(|line| ReferenceLine {
                    section: div.song_part.clone(),
                    text: line
                        .words
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                    begin_hint_ms: Some(line.begin_ms),
                    end_hint_ms: Some(line.end_ms),
                })
                .collect()
        })
        .collect();
    ParsedLyrics {
        sections,
        metadata: Default::default(),
        has_lrc_timestamps: true,
        has_explicit_sections: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_english_contractions_punctuation_and_diacritics() {
        assert_eq!(normalize_word_for_mms("don't"), vec![16, 8, 7, 28, 10]);
        assert_eq!(normalize_word_for_mms("(I’m)"), vec![5, 28, 13]);
        assert_eq!(normalize_word_for_mms("'cause"), vec![23, 4, 9, 11, 6]);
        assert_eq!(normalize_word_for_mms("café"), vec![23, 4, 27, 6]);
        assert_eq!(
            normalize_word_for_mms("let-down"),
            vec![15, 6, 10, 16, 8, 22, 7]
        );
        assert!(normalize_word_for_mms("ख़ान्दानी").is_empty());
        assert!(normalize_word_for_mms("—").is_empty());
    }

    #[test]
    fn alignable_fraction_distinguishes_latin_and_non_latin() {
        let latin = ParsedLyrics {
            sections: vec![vec![ReferenceLine {
                section: "Verse".into(),
                text: "Hey baby, why don't you smile?".into(),
                begin_hint_ms: Some(4615),
                end_hint_ms: None,
            }]],
            ..Default::default()
        };
        assert!((alignable_word_fraction(&latin) - 1.0).abs() < 1e-6);

        let devanagari = ParsedLyrics {
            sections: vec![vec![ReferenceLine {
                section: "Verse".into(),
                text: "ख़ान्दानी केसन बा".into(),
                begin_hint_ms: None,
                end_hint_ms: None,
            }]],
            ..Default::default()
        };
        assert_eq!(alignable_word_fraction(&devanagari), 0.0);
    }

    #[test]
    fn windowed_viterbi_recovers_exact_synthetic_spans_including_repeats() {
        let mut log_probs = vec![[-10.0f32; MMS_VOCAB_SIZE]; 10];
        let mut set_peak = |f: usize, id: u8| {
            log_probs[f][id as usize] = -0.05;
        };
        set_peak(0, MMS_BLANK_ID);
        set_peak(1, MMS_BLANK_ID);
        set_peak(2, 4);
        set_peak(3, 4);
        set_peak(4, 15);
        set_peak(5, MMS_BLANK_ID);
        set_peak(6, 15);
        set_peak(7, 15);
        set_peak(8, MMS_BLANK_ID);
        set_peak(9, MMS_BLANK_ID);

        let targets = vec![4u8, 15, 15];
        let word_ids = vec![0usize; 3];
        let allows_pause = vec![true];
        let windows = vec![(0, 9); 3];
        let quiet = vec![false; 10];
        let spans = ctc_viterbi_align_windowed(
            &log_probs,
            &targets,
            &word_ids,
            &allows_pause,
            &windows,
            &quiet,
        )
        .expect("aligned");
        assert_eq!(spans.len(), 3);
        assert_eq!((spans[0].start_frame, spans[0].end_frame), (2, 4));
        assert_eq!((spans[1].start_frame, spans[1].end_frame), (4, 5));
        assert_eq!((spans[2].start_frame, spans[2].end_frame), (6, 8));
    }

    #[test]
    fn lrc_window_prevents_drift_into_earlier_identical_chorus() {
        let mut log_probs = vec![[-10.0f32; MMS_VOCAB_SIZE]; 12];
        for (f, lp) in log_probs.iter_mut().enumerate() {
            lp[MMS_BLANK_ID as usize] = -0.1;
            if f == 1 || f == 8 {
                lp[18] = -0.01;
            }
            if f == 2 || f == 9 {
                lp[5] = -0.01;
            }
        }
        let targets = vec![18u8, 5];
        let word_ids = vec![0usize; 2];
        let allows_pause = vec![true];
        let windows = vec![(6, 11), (6, 11)];
        let quiet = vec![false; 12];
        let spans = ctc_viterbi_align_windowed(
            &log_probs,
            &targets,
            &word_ids,
            &allows_pause,
            &windows,
            &quiet,
        )
        .expect("aligned");
        assert_eq!(spans[0].start_frame, 8);
        assert_eq!(spans[1].start_frame, 9);
    }

    #[test]
    fn tight_lrc_windows_widen_cleanly_without_infeasibility() {
        let mut log_probs = vec![[-10.0f32; MMS_VOCAB_SIZE]; 10];
        for lp in &mut log_probs {
            lp[MMS_BLANK_ID as usize] = -0.5;
            lp[4] = -1.0;
        }
        let targets = vec![4u8, 4, 4];
        let word_ids = vec![0usize; 3];
        let allows_pause = vec![true];
        let windows = vec![(2, 3); 3];
        let quiet = vec![false; 10];
        let spans = ctc_viterbi_align_windowed(
            &log_probs,
            &targets,
            &word_ids,
            &allows_pause,
            &windows,
            &quiet,
        )
        .expect("widened");
        assert_eq!(spans.len(), 3);
        assert!(spans[0].end_frame < spans[1].start_frame);
        assert!(spans[1].end_frame < spans[2].start_frame);
    }

    #[test]
    fn intra_word_blank_penalty_keeps_word_clustered_across_silence() {
        let mut log_probs = vec![[-10.0f32; MMS_VOCAB_SIZE]; 13];
        for (f, lp) in log_probs.iter_mut().enumerate() {
            lp[MMS_BLANK_ID as usize] = -0.05;
            if f == 1 || f == 10 {
                lp[8] = -0.01;
            }
            if f == 11 {
                lp[18] = -0.01;
            }
        }
        let targets = vec![8u8, 18];
        let word_ids = vec![0usize; 2];
        let allows_pause = vec![true];
        let windows = vec![(0, 12); 2];
        let mut quiet = vec![true; 13];
        quiet[10] = false;
        quiet[11] = false;

        let spans = ctc_viterbi_align_windowed(
            &log_probs,
            &targets,
            &word_ids,
            &allows_pause,
            &windows,
            &quiet,
        )
        .expect("aligned");
        assert_eq!(spans[0].start_frame, 10);
        assert_eq!(spans[1].start_frame, 11);
    }
}
