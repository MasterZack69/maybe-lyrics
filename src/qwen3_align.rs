use std::collections::HashMap;
use std::fs;
use std::path::Path;

use indicatif::{ProgressBar, ProgressStyle};
use ort::value::{Tensor, ValueType};

use crate::align::{AlignmentStats, ParsedLyrics, ReferenceLine, split_display_words};
use crate::ctc_align::finalize_aligned_divs;
use crate::error::{LyricsError, Result};
use crate::models::{
    QWEN3_ALIGNER_DATA_FILENAME, QWEN3_ALIGNER_MERGES_FILENAME, QWEN3_ALIGNER_MODEL_FILENAME,
    QWEN3_ALIGNER_VOCAB_FILENAME, missing_qwen3_aligner_hint, qwen3_aligner_assets_present,
};
use crate::roformer::{OrtExecutionProvider, build_ort_run_options, build_ort_session};
use crate::ttml::{LyricDiv, TimedWord};

/// Sampling rate expected by Qwen3-ForcedAligner-0.6B's Whisper encoder.
pub const QWEN3_SAMPLE_RATE: u32 = 16_000;
const WHISPER_N_FFT: usize = 400;
const WHISPER_HOP_LEN: usize = 160;
const WHISPER_N_MELS: usize = 128;
const WHISPER_FFT_BINS: usize = WHISPER_N_FFT / 2 + 1;

const AUDIO_START_TOKEN_ID: i64 = 151_669;
const AUDIO_END_TOKEN_ID: i64 = 151_670;
const AUDIO_PAD_TOKEN_ID: i64 = 151_676;
const TIMESTAMP_TOKEN_ID: i64 = 151_705;
const TIMESTAMP_STEP_MS: u64 = 80;

/// Soft / hard targets for splitting line-timed LRC chunks so attention stays sharp and adjacent lines do not bleed.
const TARGET_LRC_CHUNK_MS: u64 = 8_500;
const MAX_LRC_CHUNK_MS: u64 = 15_000;
const CHUNK_PRE_PAD_MS: u64 = 450;
const FIRST_CHUNK_PRE_PAD_MS: u64 = 1_200;
const CHUNK_END_MARGIN_MS: u64 = 80;

const NEG_INF: f32 = -1.0e30;

/// Optional per-word alignment anchor in milliseconds (for hybrid Qwen3 + CTC guidance).
#[derive(Debug, Clone, Copy)]
pub struct WordAnchorHint {
    pub begin_ms: u64,
    pub end_ms: u64,
}

/// Optional line and word timing hints passed to Qwen3 (e.g. from fast MMS-300M CTC anchors).
#[derive(Debug, Clone, Default)]
pub struct Qwen3ConfigHints {
    pub line_bounds_ms: Vec<(u64, u64)>,
    pub line_words: Vec<Vec<Option<WordAnchorHint>>>,
}

/// Extracts `Qwen3ConfigHints` matching flattened `ParsedLyrics` lines from pre-aligned `LyricDiv`s.
pub fn hints_from_lyric_divs(divs: &[LyricDiv]) -> Qwen3ConfigHints {
    let mut line_bounds_ms = Vec::new();
    let mut line_words = Vec::new();
    for div in divs {
        for line in &div.lines {
            line_bounds_ms.push((line.begin_ms, line.end_ms));
            let words = line
                .words
                .iter()
                .map(|w| {
                    Some(WordAnchorHint {
                        begin_ms: w.begin_ms,
                        end_ms: w.end_ms,
                    })
                })
                .collect();
            line_words.push(words);
        }
    }
    Qwen3ConfigHints {
        line_bounds_ms,
        line_words,
    }
}

/// Runtime options for Qwen3-ForcedAligner-0.6B ONNX inference.
#[derive(Debug, Clone)]
pub struct Qwen3AlignConfig<'a> {
    pub model_dir: &'a Path,
    pub dylib_path: Option<&'a Path>,
    pub execution_provider: OrtExecutionProvider,
    pub no_gpu: bool,
    pub threads: usize,
    pub show_progress: bool,
}

/// Checks whether Qwen3-ForcedAligner natively supports the requested language / script.
pub fn is_qwen3_supported_language(language: Option<&str>, parsed: &ParsedLyrics) -> bool {
    if let Some(lang) = language {
        let norm = lang.trim().to_ascii_lowercase();
        if norm != "auto" && !norm.is_empty() {
            return matches!(
                norm.as_str(),
                "en" | "english"
                    | "zh"
                    | "zh-cn"
                    | "zh-tw"
                    | "zh-hans"
                    | "zh-hant"
                    | "cmn"
                    | "chinese"
                    | "yue"
                    | "cantonese"
                    | "de"
                    | "german"
                    | "es"
                    | "spanish"
                    | "fr"
                    | "french"
                    | "it"
                    | "italian"
                    | "pt"
                    | "portuguese"
                    | "ru"
                    | "russian"
                    | "ko"
                    | "korean"
                    | "ja"
                    | "japanese"
            );
        }
    }

    let mut total_alpha = 0usize;
    let mut supported_alpha = 0usize;
    for section in &parsed.sections {
        for line in section {
            for ch in line.text.chars() {
                if !ch.is_alphabetic() {
                    continue;
                }
                total_alpha += 1;
                if is_supported_script_char(ch) {
                    supported_alpha += 1;
                }
            }
        }
    }
    total_alpha > 0 && (supported_alpha as f32 / total_alpha as f32) >= 0.75
}

fn is_supported_script_char(ch: char) -> bool {
    let cp = ch as u32;
    ch.is_ascii_alphabetic()
        || matches!(cp, 0x00C0..=0x024F | 0x0400..=0x04FF | 0x1E00..=0x1EFF)
        || is_cjk_or_kana(ch)
        || matches!(cp, 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F)
}

fn is_cjk_or_kana(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x309F | 0x30A0..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
    )
}

/// Normalizes a raw display token into Qwen3 alignment units (stripping punctuation while keeping
/// internal apostrophes, splitting hyphenated English compounds, and separating CJK characters).
pub fn normalize_word_for_qwen3(raw: &str) -> Vec<String> {
    let mut units = Vec::new();
    for part in raw.split(['-', '\u{2013}', '\u{2014}']) {
        let mut current = String::new();
        for ch in part.chars() {
            if is_cjk_or_kana(ch) {
                flush_trimmed_unit(&mut current, &mut units);
                units.push(ch.to_string());
            } else if ch.is_alphanumeric() {
                current.push(ch);
            } else if matches!(ch, '\'' | '\u{2019}' | '\u{2018}' | '\u{02BC}') {
                current.push('\'');
            }
        }
        flush_trimmed_unit(&mut current, &mut units);
    }
    units
}

fn flush_trimmed_unit(buf: &mut String, out: &mut Vec<String>) {
    if buf.is_empty() {
        return;
    }
    let trimmed = buf.trim_matches('\'');
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    buf.clear();
}

/// Builds GPT-2's invertible 256-byte -> Unicode char lookup table used by Qwen2 BPE.
fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        is_direct[b as usize] = true;
        table[b as usize] = char::from(b);
    }
    let mut next_cp = 256u32;
    for b in 0u16..=255u16 {
        if !is_direct[b as usize] {
            table[b as usize] = char::from_u32(next_cp).expect("valid Unicode scalar");
            next_cp += 1;
        }
    }
    table
}

fn parse_json_string(raw: &str, pos: &mut usize) -> Result<String> {
    let bytes = raw.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return Err(LyricsError::Alignment(
            "expected JSON string opening quote".into(),
        ));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= bytes.len() {
                break;
            }
            match bytes[*pos] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if *pos + 4 >= bytes.len() {
                        return Err(LyricsError::Alignment(
                            "truncated \\u escape in vocab.json".into(),
                        ));
                    }
                    let hex_str =
                        std::str::from_utf8(&bytes[*pos + 1..*pos + 5]).map_err(|_| {
                            LyricsError::Alignment("invalid UTF-8 in \\u escape".into())
                        })?;
                    let code = u16::from_str_radix(hex_str, 16).map_err(|_| {
                        LyricsError::Alignment(format!("invalid hex escape `\\u{hex_str}`"))
                    })?;
                    *pos += 4;
                    if (0xD800..=0xDBFF).contains(&code)
                        && *pos + 6 < bytes.len()
                        && bytes[*pos + 1] == b'\\'
                        && bytes[*pos + 2] == b'u'
                    {
                        let lo_str =
                            std::str::from_utf8(&bytes[*pos + 3..*pos + 7]).unwrap_or("0000");
                        if let Ok(lo) = u16::from_str_radix(lo_str, 16)
                            && (0xDC00..=0xDFFF).contains(&lo)
                        {
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(combined) {
                                out.push(ch);
                                *pos += 7;
                                continue;
                            }
                        }
                    }
                    if let Some(ch) = char::from_u32(code as u32) {
                        out.push(ch);
                    }
                }
                other => out.push(char::from(other)),
            }
            *pos += 1;
            continue;
        }
        if b < 0x80 {
            out.push(char::from(b));
            *pos += 1;
        } else {
            let ch = raw[*pos..].chars().next().expect("valid UTF-8 slice");
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err(LyricsError::Alignment(
        "unterminated string in vocab.json".into(),
    ))
}

fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

/// Parses a flat JSON object (`{"token": id, ...}`) without external serde crates.
fn parse_vocab_json(raw: &str) -> Result<HashMap<String, i64>> {
    let bytes = raw.as_bytes();
    let mut pos = 0usize;
    skip_json_ws(bytes, &mut pos);
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return Err(LyricsError::Alignment(
            "vocab.json must be a JSON object".into(),
        ));
    }
    pos += 1;

    let mut vocab = HashMap::with_capacity(152_000);
    loop {
        skip_json_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return Err(LyricsError::Alignment(
                "unexpected EOF in vocab.json".into(),
            ));
        }
        if bytes[pos] == b'}' {
            break;
        }
        let key = parse_json_string(raw, &mut pos)?;
        skip_json_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err(LyricsError::Alignment(
                "expected `:` after vocab key".into(),
            ));
        }
        pos += 1;
        skip_json_ws(bytes, &mut pos);
        let id_start = pos;
        if pos < bytes.len() && bytes[pos] == b'-' {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let id_str = std::str::from_utf8(&bytes[id_start..pos])
            .map_err(|_| LyricsError::Alignment("invalid integer in vocab.json".into()))?;
        let id: i64 = id_str.parse().map_err(|_| {
            LyricsError::Alignment(format!("failed parsing token ID `{id_str}` in vocab.json"))
        })?;
        vocab.insert(key, id);

        skip_json_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        } else if pos < bytes.len() && bytes[pos] == b'}' {
            break;
        } else {
            return Err(LyricsError::Alignment(
                "expected `,` or `}` in vocab.json".into(),
            ));
        }
    }
    Ok(vocab)
}

fn parse_merges_txt(raw: &str) -> HashMap<(String, String), usize> {
    let mut merges = HashMap::with_capacity(152_000);
    let mut rank = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() || trimmed.starts_with("#version:") {
            continue;
        }
        if let Some((a, b)) = trimmed.split_once(' ') {
            merges.insert((a.to_string(), b.to_string()), rank);
            rank += 1;
        }
    }
    merges
}

/// Splits a normalized word into Qwen2 pre-token slices (contraction suffixes & single digits).
fn qwen2_pretokenize_word(word: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut cur_start = 0usize;
    let bytes = word.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &word[i..];
        let lower_match = ["'re", "'ve", "'ll"]
            .iter()
            .find(|pat| {
                rest.len() >= 3 && rest.is_char_boundary(3) && rest[..3].eq_ignore_ascii_case(pat)
            })
            .map(|_| 3usize)
            .or_else(|| {
                ["'s", "'t", "'m", "'d"]
                    .iter()
                    .find(|pat| {
                        rest.len() >= 2
                            && rest.is_char_boundary(2)
                            && rest[..2].eq_ignore_ascii_case(pat)
                    })
                    .map(|_| 2usize)
            });

        if let Some(len) = lower_match {
            if i > cur_start {
                parts.push(&word[cur_start..i]);
            }
            parts.push(&word[i..i + len]);
            i += len;
            cur_start = i;
            continue;
        }

        let ch = rest.chars().next().expect("valid UTF-8");
        if ch.is_numeric() {
            if i > cur_start {
                parts.push(&word[cur_start..i]);
            }
            parts.push(&word[i..i + ch.len_utf8()]);
            i += ch.len_utf8();
            cur_start = i;
            continue;
        }

        i += ch.len_utf8();
    }
    if cur_start < word.len() {
        parts.push(&word[cur_start..]);
    }
    parts
}

/// Minimal pure-Rust Qwen2 byte-level BPE tokenizer for forced alignment prompts.
#[derive(Debug)]
pub struct Qwen2Tokenizer {
    vocab: HashMap<String, i64>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
}

impl Qwen2Tokenizer {
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let vocab_raw = fs::read_to_string(dir.join(QWEN3_ALIGNER_VOCAB_FILENAME))
            .map_err(|e| LyricsError::Alignment(format!("failed reading vocab.json: {e}")))?;
        let merges_raw = fs::read_to_string(dir.join(QWEN3_ALIGNER_MERGES_FILENAME))
            .map_err(|e| LyricsError::Alignment(format!("failed reading merges.txt: {e}")))?;
        Ok(Self {
            vocab: parse_vocab_json(&vocab_raw)?,
            merges: parse_merges_txt(&merges_raw),
            byte_encoder: build_gpt2_byte_encoder(),
        })
    }

    pub fn from_raw(vocab_json: &str, merges_txt: &str) -> Result<Self> {
        Ok(Self {
            vocab: parse_vocab_json(vocab_json)?,
            merges: parse_merges_txt(merges_txt),
            byte_encoder: build_gpt2_byte_encoder(),
        })
    }

    fn bpe_encode_piece(&self, piece: &str) -> Vec<String> {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].to_string())
            .collect();
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                if let Some(&rank) = self.merges.get(&(pair[0].clone(), pair[1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some((pair[0].clone(), pair[1].clone()));
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };

            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut combined = String::with_capacity(first.len() + second.len());
                    combined.push_str(&first);
                    combined.push_str(&second);
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    /// Encodes an alignment unit (e.g. `"don't"`) into Qwen2 token IDs.
    pub fn encode_word(&self, word: &str) -> Vec<i64> {
        let mut ids = Vec::new();
        for piece in qwen2_pretokenize_word(word) {
            for bpe_tok in self.bpe_encode_piece(piece) {
                if let Some(&id) = self.vocab.get(&bpe_tok) {
                    ids.push(id);
                } else {
                    for ch in bpe_tok.chars() {
                        let single = ch.to_string();
                        if let Some(&id) = self.vocab.get(&single) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        ids
    }

    /// Builds `<|audio_start|> + <|audio_pad|>*N + <|audio_end|> + word<timestamp><timestamp>...`.
    pub fn build_alignment_prompt_ids(&self, audio_tokens: usize, units: &[String]) -> Vec<i64> {
        let mut ids = Vec::with_capacity(audio_tokens + units.len() * 4 + 2);
        ids.push(AUDIO_START_TOKEN_ID);
        ids.extend(std::iter::repeat_n(AUDIO_PAD_TOKEN_ID, audio_tokens));
        ids.push(AUDIO_END_TOKEN_ID);
        for unit in units {
            ids.extend(self.encode_word(unit));
            ids.push(TIMESTAMP_TOKEN_ID);
            ids.push(TIMESTAMP_TOKEN_ID);
        }
        ids
    }
}

/// Computes `WhisperFeatureExtractor`-compatible 128-bin Slaney log-mel spectrograms.
struct WhisperMelExtractor {
    windowed_cos: Vec<f32>,
    windowed_sin: Vec<f32>,
    mel_filters: Vec<f32>,
}

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4f64.ln() / 27.0;
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_SP * mel
    }
}

fn reflect_index(mut i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let max = (len - 1) as isize;
    loop {
        if i < 0 {
            i = -i;
        } else if i > max {
            i = 2 * max - i;
        } else {
            return i as usize;
        }
    }
}

impl WhisperMelExtractor {
    fn new() -> Self {
        let mut windowed_cos = vec![0.0f32; WHISPER_FFT_BINS * WHISPER_N_FFT];
        let mut windowed_sin = vec![0.0f32; WHISPER_FFT_BINS * WHISPER_N_FFT];
        let hann: Vec<f64> = (0..WHISPER_N_FFT)
            .map(|n| {
                0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / WHISPER_N_FFT as f64).cos())
            })
            .collect();

        for k in 0..WHISPER_FFT_BINS {
            let row_off = k * WHISPER_N_FFT;
            for n in 0..WHISPER_N_FFT {
                let ang = 2.0 * std::f64::consts::PI * (k * n) as f64 / WHISPER_N_FFT as f64;
                windowed_cos[row_off + n] = (hann[n] * ang.cos()) as f32;
                windowed_sin[row_off + n] = (hann[n] * ang.sin()) as f32;
            }
        }

        let mel_min = hz_to_mel_slaney(0.0);
        let mel_max = hz_to_mel_slaney(f64::from(QWEN3_SAMPLE_RATE) / 2.0);
        let filter_freqs: Vec<f64> = (0..WHISPER_N_MELS + 2)
            .map(|i| {
                mel_to_hz_slaney(
                    mel_min + (mel_max - mel_min) * i as f64 / (WHISPER_N_MELS + 1) as f64,
                )
            })
            .collect();
        let fft_freqs: Vec<f64> = (0..WHISPER_FFT_BINS)
            .map(|k| k as f64 * (f64::from(QWEN3_SAMPLE_RATE) / WHISPER_N_FFT as f64))
            .collect();

        let mut mel_filters = vec![0.0f32; WHISPER_N_MELS * WHISPER_FFT_BINS];
        for m in 0..WHISPER_N_MELS {
            let f_lo = filter_freqs[m];
            let f_mid = filter_freqs[m + 1];
            let f_hi = filter_freqs[m + 2];
            let enorm = 2.0 / (f_hi - f_lo);
            let row_off = m * WHISPER_FFT_BINS;
            for (k, &freq) in fft_freqs.iter().enumerate() {
                let down = (freq - f_lo) / (f_mid - f_lo);
                let up = (f_hi - freq) / (f_hi - f_mid);
                mel_filters[row_off + k] = (down.min(up).max(0.0) * enorm) as f32;
            }
        }

        Self {
            windowed_cos,
            windowed_sin,
            mel_filters,
        }
    }

    /// Extracts planar `[128, num_frames]` Whisper log-mel features and returns `(data, num_frames)`.
    fn extract(&self, audio_16k: &[f32]) -> (Vec<f32>, usize) {
        let max_abs = audio_16k.iter().fold(1.0f32, |acc, &x| acc.max(x.abs()));
        let inv_scale = 1.0 / max_abs;
        let num_frames = (audio_16k.len() / WHISPER_HOP_LEN).max(1);

        let half_fft = (WHISPER_N_FFT / 2) as isize;
        let mut frame_buf = [0.0f32; WHISPER_N_FFT];
        let mut power = [0.0f32; WHISPER_FFT_BINS];
        let mut mel_planar = vec![0.0f32; WHISPER_N_MELS * num_frames];
        let mut global_max = f32::NEG_INFINITY;

        for t in 0..num_frames {
            let center = (t * WHISPER_HOP_LEN) as isize;
            for (n, dst) in frame_buf.iter_mut().enumerate() {
                let src_idx = reflect_index(center - half_fft + n as isize, audio_16k.len().max(1));
                *dst = audio_16k.get(src_idx).copied().unwrap_or(0.0) * inv_scale;
            }

            for (k, power_k) in power.iter_mut().enumerate().take(WHISPER_FFT_BINS) {
                let row_off = k * WHISPER_N_FFT;
                let cos_row = &self.windowed_cos[row_off..row_off + WHISPER_N_FFT];
                let sin_row = &self.windowed_sin[row_off..row_off + WHISPER_N_FFT];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..WHISPER_N_FFT {
                    let s = frame_buf[n];
                    re += s * cos_row[n];
                    im += s * sin_row[n];
                }
                *power_k = re * re + im * im;
            }

            for m in 0..WHISPER_N_MELS {
                let f_off = m * WHISPER_FFT_BINS;
                let filt = &self.mel_filters[f_off..f_off + WHISPER_FFT_BINS];
                let mut e = 0.0f32;
                for k in 0..WHISPER_FFT_BINS {
                    e += filt[k] * power[k];
                }
                let log_val = e.max(1.0e-10).log10();
                if log_val > global_max {
                    global_max = log_val;
                }
                mel_planar[m * num_frames + t] = log_val;
            }
        }

        let floor = global_max - 8.0;
        for val in &mut mel_planar {
            *val = (val.max(floor) + 4.0) / 4.0;
        }

        (mel_planar, num_frames)
    }
}

fn qwen3_audio_token_count(num_frames: usize) -> usize {
    let chunks = num_frames / 100;
    let rem = num_frames % 100;
    13 * chunks + rem.div_ceil(8)
}

#[derive(Debug, Clone, Copy)]
struct SlotPrior {
    min_dur_bins: usize,
    soft_min_bin: usize,
    soft_max_bin: usize,
    anchor_bin: Option<usize>,
    anchor_weight: f32,
    suppress_start_edge: bool,
    suppress_end_edge: bool,
}

#[cfg(test)]
fn decode_monotonic_subframe_timestamps(timestamp_logits: &[&[f32]], max_bin: usize) -> Vec<u64> {
    decode_guided_subframe_timestamps(timestamp_logits, max_bin, None)
}

/// Decodes monotonically non-decreasing `[t_0 .. t_{K-1}]` timestamps (ms) from `[K, B]` logits
/// via guided prefix-max Viterbi DP, refined within `+-40 ms` from local bin softmax probabilities.
fn decode_guided_subframe_timestamps(
    timestamp_logits: &[&[f32]],
    max_bin: usize,
    priors: Option<&[SlotPrior]>,
) -> Vec<u64> {
    let k_count = timestamp_logits.len();
    if k_count == 0 {
        return Vec::new();
    }
    let b_len = (max_bin + 1).min(timestamp_logits[0].len()).max(1);

    let mut log_probs = Vec::with_capacity(k_count);
    let mut adj_scores = Vec::with_capacity(k_count);
    for (t, &row) in timestamp_logits.iter().enumerate() {
        let slice = &row[..b_len];
        let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f64;
        for &v in slice {
            sum_exp += f64::from(v - max_v).exp();
        }
        let log_denom = f64::from(max_v) + sum_exp.ln();
        let lp: Vec<f32> = slice
            .iter()
            .map(|&v| (f64::from(v) - log_denom) as f32)
            .collect();
        let max_prob = (f64::from(max_v) - log_denom).exp() as f32;

        let adj = if let Some(prior_slice) = priors {
            let p = prior_slice[t];
            let s_min = p.soft_min_bin.min(b_len.saturating_sub(1));
            let s_max = p.soft_max_bin.min(b_len.saturating_sub(1)).max(s_min);
            let mut row_adj = lp.clone();
            for (b, val) in row_adj.iter_mut().enumerate() {
                if b < s_min {
                    *val -= 0.45 * (s_min - b) as f32;
                } else if b > s_max {
                    *val -= 0.45 * (b - s_max) as f32;
                }
                if p.suppress_start_edge {
                    if b <= 1 && s_min > 2 {
                        *val -= 4.0;
                    } else if b == 0 {
                        *val -= 2.0;
                    }
                }
                if p.suppress_end_edge && b + 1 >= b_len && s_max + 2 < b_len {
                    *val -= 4.0;
                }
                if let Some(ab) = p.anchor_bin {
                    let ab_clamped = ab.min(b_len - 1);
                    let threshold = if p.min_dur_bins >= 2 { 0.26 } else { 0.24 };
                    let trust = ((threshold - max_prob) / threshold).clamp(0.0, 1.0);
                    if trust > 0.0 {
                        let dist = (b as f32 - ab_clamped as f32) / 5.0;
                        *val -= trust * trust * p.anchor_weight * (dist * dist).min(6.0);
                    }
                }
            }
            row_adj
        } else {
            lp.clone()
        };

        log_probs.push(lp);
        adj_scores.push(adj);
    }

    // DP[t][b] = adj_score[t][b] + max_{p <= b} (DP[t - 1][p] - short_dur_penalty(b - p))
    let mut bp = vec![0u16; k_count * b_len];
    let mut prev_dp = adj_scores[0].clone();
    let mut curr_dp = vec![NEG_INF; b_len];

    for (t, row_scores) in adj_scores.iter().enumerate().skip(1) {
        let min_d = priors
            .map_or(0, |ps| ps[t].min_dur_bins.min(2))
            .min(b_len.saturating_sub(1));
        let row_off = t * b_len;
        if min_d == 0 {
            let mut running_best = NEG_INF;
            let mut running_idx = 0usize;
            for (b, (&prev_val, &sc)) in prev_dp.iter().zip(row_scores.iter()).enumerate() {
                if prev_val > running_best {
                    running_best = prev_val;
                    running_idx = b;
                }
                curr_dp[b] = sc + running_best;
                bp[row_off + b] = running_idx as u16;
            }
        } else if min_d == 1 {
            let mut delayed_best = NEG_INF;
            let mut delayed_idx = 0usize;
            for (b, &sc) in row_scores.iter().enumerate() {
                if b >= 1 && prev_dp[b - 1] > delayed_best {
                    delayed_best = prev_dp[b - 1];
                    delayed_idx = b - 1;
                }
                let same_cand = prev_dp[b] - 2.0;
                let (best_prev, best_idx) = if delayed_best >= same_cand {
                    (delayed_best, delayed_idx)
                } else {
                    (same_cand, b)
                };
                curr_dp[b] = sc + best_prev;
                bp[row_off + b] = best_idx as u16;
            }
        } else {
            let mut delayed_best = NEG_INF;
            let mut delayed_idx = 0usize;
            for (b, &sc) in row_scores.iter().enumerate() {
                if b >= 2 && prev_dp[b - 2] > delayed_best {
                    delayed_best = prev_dp[b - 2];
                    delayed_idx = b - 2;
                }
                let mut best_prev = delayed_best;
                let mut best_idx = delayed_idx;
                if b >= 1 {
                    let cand1 = prev_dp[b - 1] - 1.8;
                    if cand1 > best_prev {
                        best_prev = cand1;
                        best_idx = b - 1;
                    }
                }
                let cand0 = prev_dp[b] - 3.5;
                if cand0 > best_prev {
                    best_prev = cand0;
                    best_idx = b;
                }
                curr_dp[b] = sc + best_prev;
                bp[row_off + b] = best_idx as u16;
            }
        }
        std::mem::swap(&mut prev_dp, &mut curr_dp);
    }

    let mut best_end_b = 0usize;
    let mut best_end_score = NEG_INF;
    for (b, &score) in prev_dp.iter().enumerate() {
        if score > best_end_score {
            best_end_score = score;
            best_end_b = b;
        }
    }

    let mut chosen_bins = vec![0usize; k_count];
    chosen_bins[k_count - 1] = best_end_b;
    let mut cur_b = best_end_b;
    for t in (1..k_count).rev() {
        cur_b = bp[t * b_len + cur_b] as usize;
        chosen_bins[t - 1] = cur_b;
    }

    // Refine discrete 80 ms bins within +-40 ms using local neighbor probabilities.
    let mut times_ms = Vec::with_capacity(k_count);
    let mut prev_ms = 0u64;
    for (t, &b) in chosen_bins.iter().enumerate() {
        let base_ms = (b as f64) * (TIMESTAMP_STEP_MS as f64);
        let p_c = f64::from(log_probs[t][b]).exp();
        let p_l = if b > 0 {
            f64::from(log_probs[t][b - 1]).exp()
        } else {
            0.0
        };
        let p_r = if b + 1 < b_len {
            f64::from(log_probs[t][b + 1]).exp()
        } else {
            0.0
        };
        let denom = p_l + p_c + p_r;
        let delta_ms = if denom > 1.0e-12 {
            (((p_r - p_l) / denom) * (TIMESTAMP_STEP_MS as f64)).clamp(-40.0, 40.0)
        } else {
            0.0
        };
        let refined = (base_ms + delta_ms).round().max(0.0) as u64;
        let monotonic = refined.max(prev_ms);
        prev_ms = monotonic;
        times_ms.push(monotonic);
    }
    times_ms
}

#[derive(Debug, Clone, Copy)]
struct LineChunk {
    line_start: usize,
    line_end: usize, // exclusive
    win_start_ms: u64,
    win_end_ms: u64,
}

/// Computes 50 ms frame RMS energy over 16 kHz mono audio and returns `(rms_frames, peak_rms)`.
fn compute_rms_50ms(audio_16k: &[f32]) -> (Vec<f32>, f32) {
    const HOP_50MS: usize = (QWEN3_SAMPLE_RATE as usize) / 20;
    if audio_16k.is_empty() {
        return (Vec::new(), 0.0);
    }
    let mut rms = Vec::with_capacity(audio_16k.len().div_ceil(HOP_50MS));
    let mut peak = 0.0f32;
    for chunk in audio_16k.chunks(HOP_50MS) {
        let mean_sq = chunk.iter().map(|&x| x * x).sum::<f32>() / (chunk.len() as f32);
        let val = mean_sq.sqrt();
        if val > peak {
            peak = val;
        }
        rms.push(val);
    }
    (rms, peak)
}

/// Splits untimed audio into `~14..20 s` windows anchored at quiet vocal dips so Qwen3 stays
/// comfortably inside its `<= 30 s` encoder budget without overflowing on full songs.
fn partition_untimed_chunks(
    flat_lines: &[(usize, &ReferenceLine)],
    audio_16k: &[f32],
    total_duration_ms: u64,
) -> Vec<LineChunk> {
    if total_duration_ms <= MAX_LRC_CHUNK_MS || flat_lines.len() <= 1 {
        return vec![LineChunk {
            line_start: 0,
            line_end: flat_lines.len(),
            win_start_ms: 0,
            win_end_ms: total_duration_ms,
        }];
    }

    let (rms_50ms, peak_rms) = compute_rms_50ms(audio_16k);
    let active_thresh = (peak_rms * 0.015).max(1.0e-5);
    let first_active_frame = rms_50ms
        .iter()
        .position(|&v| v >= active_thresh)
        .unwrap_or(0);
    let last_active_frame = rms_50ms
        .iter()
        .rposition(|&v| v >= active_thresh)
        .unwrap_or_else(|| rms_50ms.len().saturating_sub(1));

    let active_start_ms = ((first_active_frame as u64) * 50).saturating_sub(400);
    let active_end_ms = (((last_active_frame as u64 + 1) * 50) + 500).min(total_duration_ms);
    let active_span_ms = active_end_ms.saturating_sub(active_start_ms).max(1);

    let line_weights: Vec<usize> = flat_lines
        .iter()
        .map(|(_, l)| {
            l.text
                .chars()
                .filter(|c| c.is_alphanumeric())
                .count()
                .max(1)
        })
        .collect();
    let total_weight: usize = line_weights.iter().sum::<usize>().max(1);

    let target_chunks = (active_span_ms.div_ceil(12_000) as usize)
        .max(2)
        .min(flat_lines.len());
    let mut chunks = Vec::with_capacity(target_chunks);
    let mut start_line = 0usize;
    let mut cum_weight = 0usize;

    for chunk_idx in 0..target_chunks {
        let mut end_line = if chunk_idx + 1 == target_chunks {
            flat_lines.len()
        } else {
            let target_w = ((chunk_idx + 1) * total_weight) / target_chunks;
            let mut end = start_line + 1;
            let mut running = cum_weight + line_weights[start_line];
            while end < flat_lines.len() && running < target_w {
                running += line_weights[end];
                end += 1;
            }
            end
        };
        if end_line <= start_line {
            end_line = (start_line + 1).min(flat_lines.len());
        }

        let start_frac = cum_weight as f64 / total_weight as f64;
        let end_weight: usize =
            cum_weight + line_weights[start_line..end_line].iter().sum::<usize>();
        let end_frac = end_weight as f64 / total_weight as f64;

        let raw_start = active_start_ms + (active_span_ms as f64 * start_frac).round() as u64;
        let raw_end = active_start_ms + (active_span_ms as f64 * end_frac).round() as u64;
        let mut win_start_ms = if chunk_idx == 0 {
            0
        } else {
            raw_start.saturating_sub(3_000)
        };
        let mut win_end_ms = if end_line >= flat_lines.len() {
            total_duration_ms
        } else {
            (raw_end + 3_000).min(total_duration_ms)
        };

        // Nudge non-edge split boundaries onto quiet nearby RMS valleys when available.
        if chunk_idx > 0 && !rms_50ms.is_empty() {
            let f_lo = (win_start_ms / 50) as usize;
            let f_hi =
                ((win_start_ms + 1_500) / 50).min(rms_50ms.len().saturating_sub(1) as u64) as usize;
            if f_lo < f_hi {
                let best_f = (f_lo..=f_hi)
                    .min_by(|&a, &b| rms_50ms[a].total_cmp(&rms_50ms[b]))
                    .unwrap_or(f_lo);
                win_start_ms = (best_f as u64) * 50;
            }
        }
        if win_end_ms.saturating_sub(win_start_ms) > MAX_LRC_CHUNK_MS + 4_000 {
            win_end_ms = (win_start_ms + MAX_LRC_CHUNK_MS + 4_000).min(total_duration_ms);
        }

        chunks.push(LineChunk {
            line_start: start_line,
            line_end: end_line,
            win_start_ms,
            win_end_ms: win_end_ms.max(win_start_ms + 200).min(total_duration_ms),
        });
        cum_weight = end_weight;
        start_line = end_line;
        if start_line >= flat_lines.len() {
            break;
        }
    }

    chunks
}

/// Groups timed (or hint-anchored) lines into compact windows (`<= 20 s`) breaking cleanly at
/// inter-line gaps without bleeding into distant next phrases.
fn partition_alignment_chunks(
    flat_lines: &[(usize, &ReferenceLine)],
    has_lrc_timestamps: bool,
    audio_16k: &[f32],
    total_duration_ms: u64,
    hints: Option<&Qwen3ConfigHints>,
) -> Vec<LineChunk> {
    if flat_lines.is_empty() {
        return Vec::new();
    }
    let valid_hints = hints.filter(|h| h.line_bounds_ms.len() == flat_lines.len());
    if !has_lrc_timestamps && valid_hints.is_none() {
        return partition_untimed_chunks(flat_lines, audio_16k, total_duration_ms);
    }

    let line_cues: Vec<u64> = {
        let mut cues = Vec::with_capacity(flat_lines.len());
        let mut last = 0u64;
        for (idx, (_, l)) in flat_lines.iter().enumerate() {
            let ts = if has_lrc_timestamps {
                l.begin_hint_ms
            } else {
                valid_hints.map(|h| h.line_bounds_ms[idx].0)
            }
            .unwrap_or(last);
            last = ts;
            cues.push(ts);
        }
        cues
    };

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < flat_lines.len() {
        let chunk_origin_ms = line_cues[start];
        let mut end = start + 1;
        let mut best_split = None;
        let mut best_gap = 0u64;

        while end < flat_lines.len() {
            let span = line_cues[end].saturating_sub(chunk_origin_ms);
            let gap = line_cues[end].saturating_sub(line_cues[end - 1]);
            if span >= TARGET_LRC_CHUNK_MS && gap >= 600 {
                break;
            }
            if span >= TARGET_LRC_CHUNK_MS && gap >= best_gap {
                best_gap = gap;
                best_split = Some(end);
            }
            if span >= MAX_LRC_CHUNK_MS {
                end = best_split.unwrap_or(end);
                break;
            }
            end += 1;
        }

        let win_start_ms = if start == 0 {
            chunk_origin_ms.saturating_sub(FIRST_CHUNK_PRE_PAD_MS)
        } else {
            let prev_end = valid_hints
                .map(|h| h.line_bounds_ms[start - 1].1)
                .unwrap_or(line_cues[start - 1]);
            let anchor_start = valid_hints
                .map(|h| h.line_bounds_ms[start].0.min(chunk_origin_ms))
                .unwrap_or(chunk_origin_ms);
            let prev_gap = anchor_start.saturating_sub(prev_end);
            let pre_pad = CHUNK_PRE_PAD_MS.min((prev_gap / 2).max(120));
            anchor_start.saturating_sub(pre_pad)
        };
        let win_end_ms = if end < flat_lines.len() {
            if let Some(h) = valid_hints {
                let prev_line_end = h.line_bounds_ms[end - 1].1;
                let next_line_start = h.line_bounds_ms[end].0.max(prev_line_end);
                let gap = next_line_start.saturating_sub(prev_line_end);
                if gap > 2_500 {
                    // Long break (instrumental/verse gap): leave room for sustained final vowels,
                    // while stopping cleanly before the next phrase's vocal onset.
                    prev_line_end
                        .saturating_add(6_500)
                        .min(next_line_start.saturating_sub(120))
                        .min(total_duration_ms)
                } else {
                    // Back-to-back lines: grant slight overlap margin so trailing syllables don't clip.
                    prev_line_end
                        .max(line_cues[end])
                        .saturating_add(220)
                        .min(total_duration_ms)
                }
            } else {
                let gap = line_cues[end].saturating_sub(line_cues[end - 1]);
                if gap <= 3_500 {
                    line_cues[end].saturating_add(200).min(total_duration_ms)
                } else {
                    line_cues[end]
                        .saturating_sub(CHUNK_END_MARGIN_MS)
                        .min(total_duration_ms)
                }
            }
        } else {
            total_duration_ms
        };
        chunks.push(LineChunk {
            line_start: start,
            line_end: end,
            win_start_ms,
            win_end_ms: win_end_ms.max(win_start_ms + 200).min(total_duration_ms),
        });
        start = end;
    }

    chunks
}

struct WordUnitSpan {
    flat_line_idx: usize,
    word_idx: usize,
    unit_start: usize,
    unit_end: usize,
}

fn ms_to_bin(ms: u64) -> usize {
    (ms / TIMESTAMP_STEP_MS) as usize
}

struct ChunkPriorContext<'a> {
    word_spans: &'a [WordUnitSpan],
    flat_lines: &'a [(usize, &'a ReferenceLine)],
    line_word_units: &'a [Vec<Vec<String>>],
    has_lrc_timestamps: bool,
    hints: Option<&'a Qwen3ConfigHints>,
}

fn build_chunk_slot_priors(
    chunk: LineChunk,
    ctx: &ChunkPriorContext<'_>,
    max_bin: usize,
    total_slots: usize,
) -> Vec<SlotPrior> {
    let ChunkPriorContext {
        word_spans,
        flat_lines,
        line_word_units,
        has_lrc_timestamps,
        hints,
    } = *ctx;
    let mut priors = vec![
        SlotPrior {
            min_dur_bins: 0,
            soft_min_bin: 0,
            soft_max_bin: max_bin,
            anchor_bin: None,
            anchor_weight: 0.0,
            suppress_start_edge: false,
            suppress_end_edge: false,
        };
        total_slots
    ];
    let valid_hints = hints.filter(|h| h.line_bounds_ms.len() == flat_lines.len());

    for ws in word_spans {
        let units = &line_word_units[ws.flat_line_idx][ws.word_idx];
        let words_in_line = line_word_units[ws.flat_line_idx].len().max(1);
        let word_hint = valid_hints.and_then(|h| {
            h.line_words
                .get(ws.flat_line_idx)
                .and_then(|lw| lw.get(ws.word_idx))
                .and_then(|opt| *opt)
        });

        let (
            soft_min_bin,
            soft_max_start_bin,
            soft_max_end_bin,
            anchor_start_bin,
            anchor_end_bin,
            anchor_start_weight,
            anchor_end_weight,
            suppress_start_edge,
            suppress_end_edge,
        ) = if let Some(wh) = word_hint {
            let line_hint = valid_hints.expect("checked").line_bounds_ms[ws.flat_line_idx];
            let cue_ms = flat_lines[ws.flat_line_idx]
                .1
                .begin_hint_ms
                .map(|c| c.min(line_hint.0))
                .unwrap_or(line_hint.0);
            let next_cue_opt = flat_lines
                .get(ws.flat_line_idx + 1)
                .and_then(|(_, l)| l.begin_hint_ms);
            let next_anchor_ms = valid_hints
                .and_then(|h| h.line_bounds_ms.get(ws.flat_line_idx + 1))
                .map(|b| b.0)
                .unwrap_or(chunk.win_end_ms);
            let next_bound_ms = match next_cue_opt {
                Some(c) => next_anchor_ms.max(c),
                None => next_anchor_ms,
            };
            let min_abs = cue_ms
                .min(wh.begin_ms)
                .saturating_sub(1_200)
                .max(chunk.win_start_ms);
            let max_end_abs = if ws.flat_line_idx + 1 < flat_lines.len() {
                let cap = line_hint.1.saturating_add(6_200);
                next_bound_ms
                    .saturating_add(400)
                    .min(cap)
                    .min(chunk.win_end_ms)
            } else {
                chunk.win_end_ms
            };
            let onset_budget_ms = ((ws.word_idx as u64 + 1) * 750 + 2_200).max(3_200);
            let max_start_abs = cue_ms
                .saturating_add(onset_budget_ms)
                .max(wh.end_ms.saturating_add(1_800))
                .min(max_end_abs)
                .max(min_abs);
            let s_min = ms_to_bin(min_abs.saturating_sub(chunk.win_start_ms)).min(max_bin);
            let s_max_start = ms_to_bin(max_start_abs.saturating_sub(chunk.win_start_ms))
                .min(max_bin)
                .max(s_min);
            let s_max_end = ms_to_bin(max_end_abs.saturating_sub(chunk.win_start_ms))
                .min(max_bin)
                .max(s_min);
            let a_start = ms_to_bin(
                wh.begin_ms
                    .clamp(chunk.win_start_ms, chunk.win_end_ms)
                    .saturating_sub(chunk.win_start_ms),
            )
            .min(max_bin);
            let a_end = ms_to_bin(
                wh.end_ms
                    .clamp(chunk.win_start_ms, chunk.win_end_ms)
                    .saturating_sub(chunk.win_start_ms),
            )
            .min(max_bin);
            let next_word_begin_ms = valid_hints.and_then(|h| {
                h.line_words
                    .get(ws.flat_line_idx)
                    .and_then(|lw| lw.get(ws.word_idx + 1))
                    .and_then(|opt| *opt)
                    .map(|nw| nw.begin_ms)
            });
            let has_sustain_room_after = match next_word_begin_ms {
                Some(ns) => ns.saturating_sub(wh.end_ms) > 800,
                None => true,
            };
            (
                s_min,
                s_max_start,
                s_max_end,
                Some(a_start),
                Some(a_end),
                1.8f32,
                if has_sustain_room_after {
                    0.0f32
                } else {
                    1.6f32
                },
                ws.flat_line_idx > chunk.line_start || chunk.win_start_ms > 0,
                true,
            )
        } else if has_lrc_timestamps {
            let cue_ms = flat_lines[ws.flat_line_idx]
                .1
                .begin_hint_ms
                .unwrap_or(chunk.win_start_ms);
            let next_cue_ms = flat_lines
                .get(ws.flat_line_idx + 1)
                .and_then(|(_, l)| l.begin_hint_ms)
                .unwrap_or(chunk.win_end_ms);
            let min_abs = cue_ms.saturating_sub(900).max(chunk.win_start_ms);
            let line_gap_ms = next_cue_ms.saturating_sub(cue_ms);
            let max_end_abs = if ws.flat_line_idx + 1 < flat_lines.len() {
                let tail_cap = cue_ms.saturating_add((words_in_line as u64) * 850 + 4_500);
                next_cue_ms
                    .saturating_add(160)
                    .min(tail_cap)
                    .min(chunk.win_end_ms)
            } else {
                chunk.win_end_ms
            };
            let onset_budget_ms = ((ws.word_idx as u64 + 1) * 750 + 2_200).max(3_200);
            let max_start_abs = cue_ms
                .saturating_add(onset_budget_ms)
                .min(max_end_abs)
                .max(min_abs);
            let use_prop_anchor = ws.flat_line_idx + 1 < flat_lines.len() && line_gap_ms <= 5_500;
            let (a_start, a_end, a_weight) = if use_prop_anchor {
                let active_span_ms = line_gap_ms.min((words_in_line as u64) * 550 + 1_200);
                let prop_start_abs =
                    cue_ms + (active_span_ms * ws.word_idx as u64) / (words_in_line as u64);
                let prop_end_abs =
                    cue_ms + (active_span_ms * (ws.word_idx as u64 + 1)) / (words_in_line as u64);
                (
                    Some(
                        ms_to_bin(
                            prop_start_abs
                                .clamp(chunk.win_start_ms, chunk.win_end_ms)
                                .saturating_sub(chunk.win_start_ms),
                        )
                        .min(max_bin),
                    ),
                    Some(
                        ms_to_bin(
                            prop_end_abs
                                .clamp(chunk.win_start_ms, chunk.win_end_ms)
                                .saturating_sub(chunk.win_start_ms),
                        )
                        .min(max_bin),
                    ),
                    0.85,
                )
            } else {
                (None, None, 0.0)
            };

            let s_min = ms_to_bin(min_abs.saturating_sub(chunk.win_start_ms)).min(max_bin);
            let s_max_start = ms_to_bin(max_start_abs.saturating_sub(chunk.win_start_ms))
                .min(max_bin)
                .max(s_min);
            let s_max_end = ms_to_bin(max_end_abs.saturating_sub(chunk.win_start_ms))
                .min(max_bin)
                .max(s_min);
            (
                s_min,
                s_max_start,
                s_max_end,
                a_start,
                a_end,
                a_weight,
                a_weight,
                ws.flat_line_idx > chunk.line_start || chunk.win_start_ms > 0,
                true,
            )
        } else {
            (
                0,
                max_bin,
                max_bin,
                None,
                None,
                0.0,
                0.0,
                chunk.win_start_ms > 0,
                false,
            )
        };

        for (u_offset, unit) in units.iter().enumerate() {
            let slot_start = (ws.unit_start + u_offset) * 2;
            let slot_end = slot_start + 1;
            if slot_end >= total_slots {
                break;
            }
            let char_len = unit.chars().count();
            let min_dur_bins = if char_len >= 6 { 2 } else { 0 };
            priors[slot_start] = SlotPrior {
                min_dur_bins: 0,
                soft_min_bin,
                soft_max_bin: soft_max_start_bin,
                anchor_bin: anchor_start_bin,
                anchor_weight: anchor_start_weight,
                suppress_start_edge,
                suppress_end_edge,
            };
            priors[slot_end] = SlotPrior {
                min_dur_bins,
                soft_min_bin,
                soft_max_bin: soft_max_end_bin,
                anchor_bin: anchor_end_bin,
                anchor_weight: anchor_end_weight,
                suppress_start_edge,
                suppress_end_edge,
            };
        }
    }

    priors
}

fn inspect_qwen3_contract(session: &ort::session::Session) -> Result<(usize, usize, String)> {
    let inputs = session.inputs();
    let features_rank = inputs
        .iter()
        .find(|i| i.name() == "input_features")
        .and_then(|i| match i.dtype() {
            ValueType::Tensor { shape, .. } => Some(shape.len()),
            _ => None,
        })
        .unwrap_or(3);

    let output = session
        .outputs()
        .iter()
        .find(|o| o.name() == "logits")
        .or_else(|| session.outputs().first())
        .ok_or_else(|| LyricsError::ModelSchema("Qwen3 ONNX model has no outputs".into()))?;
    let ValueType::Tensor { shape, .. } = output.dtype() else {
        return Err(LyricsError::ModelSchema(format!(
            "expected tensor logits output for `{}`, found non-tensor type",
            output.name()
        )));
    };
    if shape.len() != 3 {
        return Err(LyricsError::ModelSchema(format!(
            "expected rank-3 `[batch, seq_len, classes]` output for `{}`, got {shape:?}",
            output.name()
        )));
    }
    let num_classes = if shape[2] > 0 {
        shape[2] as usize
    } else {
        5000
    };
    Ok((features_rank, num_classes, output.name().to_string()))
}

/// Aligns structured reference lyrics against 16 kHz mono vocals using Qwen3-ForcedAligner-0.6B ONNX.
pub fn align_parsed_lyrics_qwen3(
    audio_16k: &[f32],
    parsed: &ParsedLyrics,
    total_duration_ms: u64,
    config: &Qwen3AlignConfig<'_>,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    align_parsed_lyrics_qwen3_with_hints(audio_16k, parsed, total_duration_ms, config, None)
}

/// Aligns structured reference lyrics using Qwen3-ForcedAligner-0.6B with optional acoustic word/line anchors.
pub fn align_parsed_lyrics_qwen3_with_hints(
    audio_16k: &[f32],
    parsed: &ParsedLyrics,
    total_duration_ms: u64,
    config: &Qwen3AlignConfig<'_>,
    hints: Option<&Qwen3ConfigHints>,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    if !qwen3_aligner_assets_present(config.model_dir) {
        return Err(LyricsError::MissingModel {
            path: config.model_dir.to_path_buf(),
            hint: missing_qwen3_aligner_hint(config.model_dir),
        });
    }

    let flat_lines: Vec<(usize, &ReferenceLine)> = parsed
        .sections
        .iter()
        .enumerate()
        .flat_map(|(sec_idx, lines)| lines.iter().map(move |l| (sec_idx, l)))
        .collect();
    if flat_lines.is_empty() {
        return Err(LyricsError::Alignment("reference lyrics are empty".into()));
    }

    let tokenizer = Qwen2Tokenizer::from_model_dir(config.model_dir)?;
    let mel_extractor = WhisperMelExtractor::new();
    let model_path = config.model_dir.join(QWEN3_ALIGNER_MODEL_FILENAME);
    if !config.model_dir.join(QWEN3_ALIGNER_DATA_FILENAME).is_file() {
        return Err(LyricsError::MissingModel {
            path: config.model_dir.to_path_buf(),
            hint: missing_qwen3_aligner_hint(config.model_dir),
        });
    }

    let ort_handle = build_ort_session(
        &model_path,
        "Qwen3-ForcedAligner-0.6B",
        config.dylib_path,
        config.execution_provider,
        config.no_gpu,
        config.threads,
    )?;
    let mut session = ort_handle.session;
    let active_ep = ort_handle.active_ep_name;
    let run_options = build_ort_run_options(active_ep)?;
    let (features_rank, num_classes, output_name) = inspect_qwen3_contract(&session)?;

    let mut line_raw_words = Vec::with_capacity(flat_lines.len());
    let mut line_word_units: Vec<Vec<Vec<String>>> = Vec::with_capacity(flat_lines.len());
    let mut total_words = 0usize;
    let mut total_units = 0usize;
    for &(_, line) in &flat_lines {
        let raw_words = split_display_words(&line.text);
        let mut units_for_line = Vec::with_capacity(raw_words.len());
        for raw in &raw_words {
            total_words += 1;
            let u = normalize_word_for_qwen3(raw);
            total_units += u.len();
            units_for_line.push(u);
        }
        line_raw_words.push(raw_words);
        line_word_units.push(units_for_line);
    }
    if total_units == 0 {
        return Err(LyricsError::Alignment(
            "reference lyrics produced zero alignable Qwen3 tokens".into(),
        ));
    }

    let chunks = partition_alignment_chunks(
        &flat_lines,
        parsed.has_lrc_timestamps,
        audio_16k,
        total_duration_ms,
        hints,
    );
    let progress = if config.show_progress {
        let pb = ProgressBar::new(chunks.len() as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.yellow} [Qwen3-FA]   [{elapsed_precise}] [{bar:32.yellow/blue}] {pos}/{len} chunks ({eta})",
            )
            .expect("valid template")
            .progress_chars("#>-"),
        );
        Some(pb)
    } else {
        None
    };

    let mut line_timed_slots: Vec<Vec<Option<TimedWord>>> =
        line_raw_words.iter().map(|w| vec![None; w.len()]).collect();
    let mut global_cursor_ms = 0u64;

    for chunk in &chunks {
        let mut chunk_units: Vec<String> = Vec::new();
        let mut word_spans: Vec<WordUnitSpan> = Vec::new();
        for (flat_idx, line_units) in line_word_units
            .iter()
            .enumerate()
            .take(chunk.line_end)
            .skip(chunk.line_start)
        {
            for (word_idx, u) in line_units.iter().enumerate() {
                if u.is_empty() {
                    continue;
                }
                let unit_start = chunk_units.len();
                chunk_units.extend(u.iter().cloned());
                let unit_end = chunk_units.len();
                word_spans.push(WordUnitSpan {
                    flat_line_idx: flat_idx,
                    word_idx,
                    unit_start,
                    unit_end,
                });
            }
        }
        if chunk_units.is_empty() {
            if let Some(pb) = &progress {
                pb.inc(1);
            }
            continue;
        }

        let start_sample = ((chunk.win_start_ms as usize) * (QWEN3_SAMPLE_RATE as usize)) / 1000;
        let end_sample = (((chunk.win_end_ms as usize) * (QWEN3_SAMPLE_RATE as usize)) / 1000)
            .min(audio_16k.len())
            .max(start_sample.min(audio_16k.len()));
        let audio_slice = &audio_16k[start_sample..end_sample];
        let chunk_dur_ms = ((audio_slice.len() as u64) * 1000) / u64::from(QWEN3_SAMPLE_RATE);

        let (mel_data, num_frames) = mel_extractor.extract(audio_slice);
        let audio_tokens = qwen3_audio_token_count(num_frames);
        let input_ids = tokenizer.build_alignment_prompt_ids(audio_tokens, &chunk_units);
        let seq_len = input_ids.len();

        let ts_positions: Vec<usize> = input_ids
            .iter()
            .enumerate()
            .filter_map(|(pos, &id)| (id == TIMESTAMP_TOKEN_ID).then_some(pos))
            .collect();

        let input_ids_tensor = Tensor::from_array(([1usize, seq_len], input_ids)).map_err(|e| {
            LyricsError::Ort(format!("failed creating Qwen3 input_ids tensor: {e}"))
        })?;
        let attn_mask_tensor = Tensor::from_array(([1usize, seq_len], vec![1i64; seq_len]))
            .map_err(|e| {
                LyricsError::Ort(format!("failed creating Qwen3 attention_mask tensor: {e}"))
            })?;
        let features_tensor = if features_rank == 2 {
            Tensor::from_array(([WHISPER_N_MELS, num_frames], mel_data))
        } else {
            Tensor::from_array(([1usize, WHISPER_N_MELS, num_frames], mel_data))
        }
        .map_err(|e| {
            LyricsError::Ort(format!("failed creating Qwen3 input_features tensor: {e}"))
        })?;
        let feat_mask_tensor = Tensor::from_array(([1usize, num_frames], vec![1i64; num_frames]))
            .map_err(|e| {
            LyricsError::Ort(format!(
                "failed creating Qwen3 feature_attention_mask tensor: {e}"
            ))
        })?;

        let outputs = session
            .run_with_options(
                ort::inputs![
                    "input_ids" => input_ids_tensor,
                    "attention_mask" => attn_mask_tensor,
                    "input_features" => features_tensor,
                    "feature_attention_mask" => feat_mask_tensor,
                ],
                &run_options,
            )
            .map_err(|e| LyricsError::Ort(format!("Qwen3 ForcedAligner inference failed: {e}")))?;

        let (shape, logits_data) = outputs[output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| LyricsError::Ort(format!("failed extracting Qwen3 logits tensor: {e}")))?;
        if shape.len() != 3 || (shape[1] as usize) < seq_len {
            return Err(LyricsError::ModelSchema(format!(
                "unexpected Qwen3 logits shape {shape:?} for seq_len={seq_len}"
            )));
        }
        let stride_vocab = shape[2].max(1) as usize;
        let valid_classes = stride_vocab.min(num_classes);
        let max_bin = (((chunk_dur_ms + TIMESTAMP_STEP_MS / 2) / TIMESTAMP_STEP_MS) as usize)
            .min(valid_classes.saturating_sub(1));

        let ts_rows: Vec<&[f32]> = ts_positions
            .iter()
            .map(|&pos| &logits_data[pos * stride_vocab..pos * stride_vocab + valid_classes])
            .collect();
        tracing::debug!(
            lines = ?(chunk.line_start..chunk.line_end),
            win_start_ms = chunk.win_start_ms,
            win_end_ms = chunk.win_end_ms,
            num_frames,
            audio_tokens,
            "Aligning Qwen3 chunk"
        );
        let prior_ctx = ChunkPriorContext {
            word_spans: &word_spans,
            flat_lines: &flat_lines,
            line_word_units: &line_word_units,
            has_lrc_timestamps: parsed.has_lrc_timestamps,
            hints,
        };
        let slot_priors = build_chunk_slot_priors(*chunk, &prior_ctx, max_bin, ts_rows.len());
        let rel_times_ms = decode_guided_subframe_timestamps(&ts_rows, max_bin, Some(&slot_priors));

        for ws in word_spans {
            let s_rel = rel_times_ms[ws.unit_start * 2];
            let e_rel = rel_times_ms[(ws.unit_end - 1) * 2 + 1];
            let begin_ms = (chunk.win_start_ms + s_rel).max(global_cursor_ms);
            let end_ms = (chunk.win_start_ms + e_rel).max(begin_ms + 20);
            global_cursor_ms = end_ms;

            line_timed_slots[ws.flat_line_idx][ws.word_idx] = Some(TimedWord {
                text: line_raw_words[ws.flat_line_idx][ws.word_idx].clone(),
                begin_ms,
                end_ms,
            });
        }

        if let Some(pb) = &progress {
            pb.inc(1);
        }
    }

    if let Some(pb) = &progress {
        pb.finish_with_message("Qwen3 alignment complete");
    }

    tracing::info!(
        execution_provider = active_ep,
        chunks = chunks.len(),
        "Completed Qwen3-ForcedAligner-0.6B alignment"
    );

    finalize_aligned_divs(
        parsed,
        &flat_lines,
        &line_raw_words,
        &mut line_timed_slots,
        total_duration_ms,
        total_words,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_english_cjk_and_hyphens_for_qwen3() {
        assert_eq!(normalize_word_for_qwen3("don't"), vec!["don't"]);
        assert_eq!(normalize_word_for_qwen3("(I’m)"), vec!["I'm"]);
        assert_eq!(normalize_word_for_qwen3("'cause,"), vec!["cause"]);
        assert_eq!(normalize_word_for_qwen3("let-down"), vec!["let", "down"]);
        assert_eq!(normalize_word_for_qwen3("你好！"), vec!["你", "好"]);
        assert!(normalize_word_for_qwen3("—").is_empty());
    }

    #[test]
    fn language_guard_accepts_eleven_supported_and_rejects_devanagari() {
        let en_lyrics = ParsedLyrics {
            sections: vec![vec![ReferenceLine {
                section: "Verse".into(),
                text: "Hey baby, why don't you smile?".into(),
                begin_hint_ms: None,
                end_hint_ms: None,
            }]],
            ..Default::default()
        };
        assert!(is_qwen3_supported_language(Some("en"), &en_lyrics));
        assert!(is_qwen3_supported_language(Some("auto"), &en_lyrics));
        assert!(!is_qwen3_supported_language(Some("hi"), &en_lyrics));

        let hi_lyrics = ParsedLyrics {
            sections: vec![vec![ReferenceLine {
                section: "Verse".into(),
                text: "ख़ान्दानी केसन बा".into(),
                begin_hint_ms: None,
                end_hint_ms: None,
            }]],
            ..Default::default()
        };
        assert!(!is_qwen3_supported_language(Some("auto"), &hi_lyrics));
    }

    #[test]
    fn pure_rust_json_vocab_and_bpe_handles_contractions_and_merges() {
        let vocab_json = r#"{"H":10,"e":11,"y":12,"He":13,"Hey":14,"d":20,"o":21,"n":22,"don":23,"'":24,"t":25,"'t":26}"#;
        let merges_txt = "#version: 0.2\nH e\nHe y\nd o\ndo n\n' t\n";
        let tok = Qwen2Tokenizer::from_raw(vocab_json, merges_txt).unwrap();
        assert_eq!(tok.encode_word("Hey"), vec![14]);
        assert_eq!(tok.encode_word("don't"), vec![23, 26]);
        let prompt = tok.build_alignment_prompt_ids(3, &["Hey".into()]);
        assert_eq!(
            prompt,
            vec![
                AUDIO_START_TOKEN_ID,
                AUDIO_PAD_TOKEN_ID,
                AUDIO_PAD_TOKEN_ID,
                AUDIO_PAD_TOKEN_ID,
                AUDIO_END_TOKEN_ID,
                14,
                TIMESTAMP_TOKEN_ID,
                TIMESTAMP_TOKEN_ID
            ]
        );
    }

    #[test]
    fn whisper_mel_extractor_produces_bounded_128_bin_features() {
        let extractor = WhisperMelExtractor::new();
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let (mel, frames) = extractor.extract(&samples);
        assert_eq!(frames, 100);
        assert_eq!(mel.len(), 128 * 100);
        assert!(mel.iter().all(|v| v.is_finite()));
        assert_eq!(qwen3_audio_token_count(frames), 13);
        assert_eq!(qwen3_audio_token_count(101), 14);
    }

    #[test]
    fn monotonic_viterbi_and_subframe_refinement_smooths_out_of_order_spikes() {
        // 3 timestamp slots over 6 bins (0..=5 -> 0..=400 ms).
        // Slot 0 strongly favors bin 4, while Slots 1 and 2 favor bin 2 and 3.
        // Monotonic Viterbi prevents Slot 0 jumping past Slot 1 & 2, settling cleanly at 2..3!
        let mut r0 = vec![-8.0f32; 6];
        r0[2] = 1.0;
        r0[4] = 1.2;
        let mut r1 = vec![-8.0f32; 6];
        r1[2] = 5.0;
        r1[3] = 5.0; // equal tie between bin 2 (160ms) and bin 3 (240ms) -> expects +40ms = 200ms
        let mut r2 = vec![-8.0f32; 6];
        r2[3] = 6.0;

        let rows: Vec<&[f32]> = vec![&r0, &r1, &r2];
        let decoded = decode_monotonic_subframe_timestamps(&rows, 5);
        assert_eq!(decoded.len(), 3);
        assert!(decoded[0] <= decoded[1] && decoded[1] <= decoded[2]);
        assert_eq!(decoded[0], 160);
        assert_eq!(decoded[1], 200);
        assert_eq!(decoded[2], 240);
    }

    #[test]
    fn partition_untimed_chunks_splits_long_audio_contiguously_near_rms_dips() {
        let dur_s = 60usize;
        let sample_rate = QWEN3_SAMPLE_RATE as usize;
        let mut audio = vec![0.001f32; dur_s * sample_rate];
        // Active bursts outside 15s, 30s, 45s valleys (with leading/trailing active audio at 2s..58s).
        for (sec, sample) in audio.chunks_mut(sample_rate).enumerate() {
            if (2..58).contains(&sec) && ![15, 30, 45].contains(&sec) {
                for (i, out) in sample.iter_mut().enumerate() {
                    *out = 0.25 * (i as f32 * 0.05).sin();
                }
            }
        }
        let lines: Vec<ReferenceLine> = (0..8)
            .map(|i| ReferenceLine {
                section: "Verse".into(),
                text: format!("Line {i} sample lyrics for testing"),
                begin_hint_ms: None,
                end_hint_ms: None,
            })
            .collect();
        let indexed: Vec<(usize, &ReferenceLine)> = lines.iter().enumerate().collect();
        let chunks = partition_untimed_chunks(&indexed, &audio, (dur_s as u64) * 1000);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].line_start, 0);
        assert_eq!(chunks[0].win_start_ms, 0);
        assert_eq!(chunks.last().unwrap().line_end, lines.len());
        assert_eq!(chunks.last().unwrap().win_end_ms, (dur_s as u64) * 1000);
        for w in chunks.windows(2) {
            assert_eq!(w[0].line_end, w[1].line_start);
        }
        for c in &chunks {
            assert!(c.win_end_ms > c.win_start_ms);
            assert!(c.win_end_ms - c.win_start_ms <= MAX_LRC_CHUNK_MS + 4_000);
        }
    }

    #[test]
    fn hints_from_lyric_divs_preserves_div_flattening_and_word_bounds() {
        use crate::ttml::{LyricDiv, LyricLine};

        let divs = vec![
            LyricDiv {
                song_part: "Verse".into(),
                begin_ms: 1_000,
                end_ms: 3_000,
                lines: vec![LyricLine {
                    key: "L1".into(),
                    agent: "v1".into(),
                    begin_ms: 1_000,
                    end_ms: 2_800,
                    words: vec![
                        TimedWord {
                            text: "Hello".into(),
                            begin_ms: 1_000,
                            end_ms: 1_500,
                        },
                        TimedWord {
                            text: "world".into(),
                            begin_ms: 1_600,
                            end_ms: 2_800,
                        },
                    ],
                }],
            },
            LyricDiv {
                song_part: "Chorus".into(),
                begin_ms: 5_000,
                end_ms: 7_000,
                lines: vec![LyricLine {
                    key: "L2".into(),
                    agent: "v1".into(),
                    begin_ms: 5_000,
                    end_ms: 7_000,
                    words: vec![TimedWord {
                        text: "Fire".into(),
                        begin_ms: 5_000,
                        end_ms: 7_000,
                    }],
                }],
            },
        ];

        let hints = hints_from_lyric_divs(&divs);
        assert_eq!(hints.line_bounds_ms, vec![(1_000, 2_800), (5_000, 7_000)]);
        assert_eq!(hints.line_words.len(), 2);
        assert_eq!(hints.line_words[0][0].unwrap().begin_ms, 1_000);
        assert_eq!(hints.line_words[0][1].unwrap().end_ms, 2_800);
        assert_eq!(hints.line_words[1][0].unwrap().begin_ms, 5_000);
    }

    #[test]
    fn guided_decoder_enforces_duration_and_confidence_weighted_priors() {
        // 4 slots over 20 bins (0..=1520 ms @ 80 ms/bin):
        // - Slot 0: high boundary spike at bin 0 (0.45) + true onset at bin 5 (0.35),
        //   with `suppress_start_edge = true` -> skips bin 0 and settles at bin 5 (400ms).
        // - Slot 1: collapsed spike at bin 5 (both bins would collide), but `min_dur_bins = 2`
        //   enforces >= 160ms word duration (`end >= start + 160ms`).
        // - Slot 2: flat near-uniform row (low max_prob < 0.15) peaking at bin 8 with anchor at bin 12
        //   -> anchor pulls it toward bin 12.
        // - Slot 3: sharp high-confidence peak at bin 15 (> 0.85) with distant anchor at bin 12
        //   -> high confidence ignores anchor and preserves bin 15 (1200ms).
        let b_len = 20usize;
        let mut r0 = vec![-12.0f32; b_len];
        r0[0] = 2.0;
        r0[5] = 1.9;
        let mut r1 = vec![-12.0f32; b_len];
        r1[5] = 4.0;
        r1[7] = 3.0;
        let mut r2 = vec![0.0f32; b_len];
        r2[7] = 0.4;
        let mut r3 = vec![-12.0f32; b_len];
        r3[17] = 6.0;

        let priors = vec![
            SlotPrior {
                min_dur_bins: 0,
                soft_min_bin: 0,
                soft_max_bin: b_len - 1,
                anchor_bin: Some(5),
                anchor_weight: 1.8,
                suppress_start_edge: true,
                suppress_end_edge: false,
            },
            SlotPrior {
                min_dur_bins: 2,
                soft_min_bin: 0,
                soft_max_bin: b_len - 1,
                anchor_bin: None,
                anchor_weight: 0.0,
                suppress_start_edge: false,
                suppress_end_edge: false,
            },
            SlotPrior {
                min_dur_bins: 0,
                soft_min_bin: 0,
                soft_max_bin: b_len - 1,
                anchor_bin: Some(14),
                anchor_weight: 1.8,
                suppress_start_edge: false,
                suppress_end_edge: false,
            },
            SlotPrior {
                min_dur_bins: 0,
                soft_min_bin: 0,
                soft_max_bin: b_len - 1,
                anchor_bin: Some(14),
                anchor_weight: 1.8,
                suppress_start_edge: false,
                suppress_end_edge: false,
            },
        ];

        let rows: Vec<&[f32]> = vec![&r0, &r1, &r2, &r3];
        let decoded = decode_guided_subframe_timestamps(&rows, b_len - 1, Some(&priors));
        assert_eq!(decoded.len(), 4);
        assert!(
            decoded[0] >= 360,
            "start edge spike should be suppressed in favor of 400ms, got {:?}",
            decoded
        );
        assert!(
            decoded[1] >= decoded[0] + 150,
            "min_dur_bins=2 should prevent collapsed stub, got {:?}",
            decoded
        );
        assert!(
            decoded[2] >= 1_000,
            "low-confidence slot should follow anchor at 1120ms, got {:?}",
            decoded
        );
        assert!(
            decoded[3] >= 1_320,
            "confident slot at 1360ms should ignore far anchor at 1120ms, got {:?}",
            decoded
        );
    }
}
