use std::collections::HashSet;

use strsim::normalized_levenshtein;

use crate::error::Result;
use crate::ttml::{LyricDiv, LyricLine, TimedWord};

/// Metadata extracted from optional LRC ID tags (`[ti:...]`, `[ar:...]`, `[offset:...]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReferenceMetadata {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub offset_ms: i64,
}

/// A parsed input lyrics line with optional section metadata and LRC timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceLine {
    pub section: String,
    pub text: String,
    pub begin_hint_ms: Option<u64>,
    pub end_hint_ms: Option<u64>,
}

/// Full parsed reference lyrics document (plain untimed text or line-timed LRC).
#[derive(Debug, Clone, Default)]
pub struct ParsedLyrics {
    pub sections: Vec<Vec<ReferenceLine>>,
    pub metadata: ReferenceMetadata,
    pub has_lrc_timestamps: bool,
    pub has_explicit_sections: bool,
}

#[derive(Debug, Clone)]
enum ParsedRawItem {
    Line {
        section: String,
        text: String,
        begin_hint_ms: Option<u64>,
        section_group: usize,
        seq: usize,
    },
    TimestampBoundary {
        ms: u64,
        seq: usize,
    },
}

/// Parses plain-text or line-timed LRC reference lyrics into sections and lines.
///
/// Supports optional section markers such as `[Intro]`, `[Verse]`, `[Chorus]`, `[Pre-Chorus]`,
/// `[Bridge]`, `[Outro]`, LRC timestamps (`[mm:ss.xx]`, `[mm:ss.xxx]`, multi-timestamp lines),
/// enhanced inline `<mm:ss.xx>` tags, and LRC ID tags (`[ti:...]`, `[ar:...]`, `[offset:...]`).
pub fn parse_reference_lyrics(raw: &str) -> Vec<Vec<ReferenceLine>> {
    parse_lyrics_document(raw).sections
}

/// Parses plain-text or line-timed LRC reference lyrics along with document metadata and hints.
pub fn parse_lyrics_document(raw: &str) -> ParsedLyrics {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut metadata = ReferenceMetadata::default();
    let mut current_part = String::from("Verse");
    let mut section_group = 0usize;
    let mut in_section_with_lines = false;
    let mut has_explicit_sections = false;
    let mut has_lrc_timestamps = false;
    let mut saw_multi_timestamp_line = false;
    let mut items: Vec<ParsedRawItem> = Vec::new();
    let mut seq = 0usize;

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if in_section_with_lines {
                section_group += 1;
                in_section_with_lines = false;
                has_explicit_sections = true;
            }
            continue;
        }

        let (timestamps, after_ts) = parse_leading_lrc_timestamps(trimmed);
        if !timestamps.is_empty() {
            has_lrc_timestamps = true;
            if timestamps.len() > 1 {
                saw_multi_timestamp_line = true;
            }
            let cleaned = clean_lyric_line_text(after_ts);
            if cleaned.is_empty() {
                for ts in timestamps {
                    items.push(ParsedRawItem::TimestampBoundary { ms: ts, seq });
                    seq += 1;
                }
                continue;
            }

            if let Some(part) = parse_section_header(&cleaned) {
                if in_section_with_lines {
                    section_group += 1;
                    in_section_with_lines = false;
                }
                current_part = part;
                has_explicit_sections = true;
                continue;
            }

            for ts in timestamps {
                items.push(ParsedRawItem::Line {
                    section: current_part.clone(),
                    text: cleaned.clone(),
                    begin_hint_ms: Some(ts),
                    section_group,
                    seq,
                });
                seq += 1;
            }
            in_section_with_lines = true;
            continue;
        }

        if let Some((tag_key, tag_val)) = parse_lrc_metadata_tag(trimmed) {
            match tag_key.as_str() {
                "ti" if !tag_val.is_empty() => metadata.title = Some(tag_val),
                "ar" if !tag_val.is_empty() => metadata.artist = Some(tag_val),
                "offset" => {
                    if let Ok(off) = tag_val.parse::<i64>() {
                        metadata.offset_ms = off;
                    }
                }
                _ => {}
            }
            continue;
        }

        if let Some(part) = parse_section_header(trimmed) {
            if in_section_with_lines {
                section_group += 1;
                in_section_with_lines = false;
            }
            current_part = part;
            has_explicit_sections = true;
            continue;
        }

        let cleaned = clean_lyric_line_text(trimmed);
        if !cleaned.is_empty() {
            items.push(ParsedRawItem::Line {
                section: current_part.clone(),
                text: cleaned,
                begin_hint_ms: None,
                section_group,
                seq,
            });
            seq += 1;
            in_section_with_lines = true;
        }
    }

    if metadata.offset_ms != 0 {
        for item in &mut items {
            match item {
                ParsedRawItem::Line {
                    begin_hint_ms: Some(ts),
                    ..
                } => {
                    *ts = ts.saturating_add_signed(-metadata.offset_ms);
                }
                ParsedRawItem::TimestampBoundary { ms, .. } => {
                    *ms = ms.saturating_add_signed(-metadata.offset_ms);
                }
                _ => {}
            }
        }
    }

    // Reorder entries chronologically when compressed LRC lines reuse timestamps (`[00:12][01:20]`).
    if saw_multi_timestamp_line && items.iter().all(|item| raw_item_timestamp(item).is_some()) {
        items.sort_by_key(|item| {
            let ts = raw_item_timestamp(item).unwrap_or(0);
            let s = match item {
                ParsedRawItem::Line { seq, .. } | ParsedRawItem::TimestampBoundary { seq, .. } => {
                    *seq
                }
            };
            (ts, s)
        });
    }

    // Populate end_hint_ms for each timed line from the earliest following LRC timestamp.
    let mut next_ts: Option<u64> = None;
    let mut line_rows: Vec<(usize, ReferenceLine)> = Vec::new();
    for item in items.into_iter().rev() {
        match item {
            ParsedRawItem::TimestampBoundary { ms, .. } => {
                next_ts = Some(next_ts.map_or(ms, |prev| prev.min(ms)));
            }
            ParsedRawItem::Line {
                section,
                text,
                begin_hint_ms,
                section_group,
                ..
            } => {
                let end_hint_ms = begin_hint_ms.and_then(|lo| next_ts.map(|hi| hi.max(lo)));
                if let Some(lo) = begin_hint_ms {
                    next_ts = Some(lo);
                }
                line_rows.push((
                    section_group,
                    ReferenceLine {
                        section,
                        text,
                        begin_hint_ms,
                        end_hint_ms,
                    },
                ));
            }
        }
    }
    line_rows.reverse();

    let mut sections: Vec<Vec<ReferenceLine>> = Vec::new();
    let mut current_group: Option<usize> = None;
    for (group, line) in line_rows {
        if current_group != Some(group) {
            sections.push(Vec::new());
            current_group = Some(group);
        }
        sections.last_mut().expect("section pushed").push(line);
    }

    ParsedLyrics {
        sections,
        metadata,
        has_lrc_timestamps,
        has_explicit_sections,
    }
}

/// Parses companion translation/transliteration lines, stripping optional LRC tags and timestamps.
pub fn parse_companion_lines(raw: &str) -> Vec<String> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut out = Vec::new();
    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (timestamps, after_ts) = parse_leading_lrc_timestamps(trimmed);
        if !timestamps.is_empty() {
            let cleaned = clean_lyric_line_text(after_ts);
            if !cleaned.is_empty() && parse_section_header(&cleaned).is_none() {
                out.push(cleaned);
            }
            continue;
        }
        if parse_lrc_metadata_tag(trimmed).is_some() || parse_section_header(trimmed).is_some() {
            continue;
        }
        if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
            let cleaned = clean_lyric_line_text(trimmed);
            if !cleaned.is_empty() {
                out.push(cleaned);
            }
        }
    }
    out
}

fn raw_item_timestamp(item: &ParsedRawItem) -> Option<u64> {
    match item {
        ParsedRawItem::Line { begin_hint_ms, .. } => *begin_hint_ms,
        ParsedRawItem::TimestampBoundary { ms, .. } => Some(*ms),
    }
}

fn parse_leading_lrc_timestamps(mut line: &str) -> (Vec<u64>, &str) {
    let mut timestamps = Vec::new();
    loop {
        let trimmed = line.trim_start();
        if !trimmed.starts_with('[') {
            break;
        }
        let Some(close_idx) = trimmed.find(']') else {
            break;
        };
        let tag_body = &trimmed[1..close_idx];
        let Some(ms) = parse_lrc_timestamp_body(tag_body) else {
            break;
        };
        timestamps.push(ms);
        line = &trimmed[close_idx + 1..];
    }
    (timestamps, line)
}

fn parse_lrc_timestamp_body(body: &str) -> Option<u64> {
    let s = body.trim();
    let (mins_str, rest) = s.split_once(':')?;
    if mins_str.is_empty() || !mins_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mins: u64 = mins_str.parse().ok()?;

    let (secs_str, frac_opt) = if let Some((a, b)) = rest.split_once('.') {
        (a, Some(b))
    } else if let Some((a, b)) = rest.split_once(':') {
        (a, Some(b))
    } else {
        (rest, None)
    };

    if !(1..=2).contains(&secs_str.len()) || !secs_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: u64 = secs_str.parse().ok()?;
    if secs >= 60 {
        return None;
    }

    let millis: u64 = match frac_opt {
        None => 0,
        Some(frac) => {
            if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut buf = [b'0'; 3];
            for (slot, b) in buf.iter_mut().zip(frac.bytes().take(3)) {
                *slot = b;
            }
            std::str::from_utf8(&buf).ok()?.parse::<u64>().ok()?
        }
    };

    mins.checked_mul(60_000)?
        .checked_add(secs * 1000)?
        .checked_add(millis)
}

fn parse_lrc_metadata_tag(line: &str) -> Option<(String, String)> {
    if !(line.starts_with('[') && line.ends_with(']') && line.len() >= 3) {
        return None;
    }
    let inner = line[1..line.len() - 1].trim();
    if let Some(comment) = inner.strip_prefix('#') {
        return Some((String::from("#"), comment.trim().to_string()));
    }
    let (key, val) = inner.split_once(':')?;
    let key_lower = key.trim().to_ascii_lowercase();
    let is_lrc_key = matches!(
        key_lower.as_str(),
        "ar" | "al"
            | "ti"
            | "au"
            | "by"
            | "offset"
            | "length"
            | "re"
            | "tool"
            | "ve"
            | "la"
            | "id"
            | "lr"
    );
    if !is_lrc_key {
        return None;
    }
    Some((key_lower, val.trim().to_string()))
}

fn clean_lyric_line_text(raw: &str) -> String {
    let stripped = strip_inline_lrc_tags(raw);
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_inline_lrc_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('>') {
            let candidate = &after_open[..close];
            if !candidate.contains('<') && parse_lrc_timestamp_body(candidate).is_some() {
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('<');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

fn parse_section_header(line: &str) -> Option<String> {
    if !(line.starts_with('[') && line.ends_with(']') && line.len() >= 3) {
        return None;
    }
    let inner = line[1..line.len() - 1].trim();
    if inner.is_empty() {
        return None;
    }
    let lower = inner.to_ascii_lowercase();
    let normalized = if lower.starts_with("intro") {
        "Intro"
    } else if lower.starts_with("pre-chorus")
        || lower.starts_with("prechorus")
        || lower.starts_with("pre chorus")
    {
        "PreChorus"
    } else if lower.starts_with("post-chorus")
        || lower.starts_with("postchorus")
        || lower.starts_with("post chorus")
    {
        "PostChorus"
    } else if lower.starts_with("chorus")
        || lower.starts_with("refrain")
        || lower.starts_with("hook")
    {
        "Chorus"
    } else if lower.starts_with("bridge") {
        "Bridge"
    } else if lower.starts_with("outro") {
        "Outro"
    } else if lower.starts_with("verse") {
        "Verse"
    } else {
        return Some(sanitize_song_part(inner));
    };
    Some(normalized.to_string())
}

fn sanitize_song_part(s: &str) -> String {
    let mut out = String::new();
    for part in s.split(|c: char| !c.is_alphanumeric()) {
        if part.is_empty() {
            continue;
        }
        if part.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            for c in first.to_uppercase() {
                out.push(c);
            }
            out.push_str(&chars.as_str().to_lowercase());
        }
    }
    if out.is_empty() {
        String::from("Verse")
    } else {
        out
    }
}

/// Tokenizes a lyric line into whitespace-separated display words while preserving punctuation.
pub fn split_display_words(line: &str) -> Vec<String> {
    line.split_whitespace().map(|s| s.to_string()).collect()
}

/// Normalizes a word token for fuzzy alignment comparison.
pub fn normalize_word(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Alignment summary statistics.
#[derive(Debug, Clone, Copy)]
pub struct AlignmentStats {
    pub total_words: usize,
    pub matched_words: usize,
    pub interpolated_words: usize,
}

#[derive(Debug, Clone)]
struct TargetWord {
    display: String,
    norm: String,
}

struct LineSlot {
    section_idx: usize,
    song_part: String,
    word_count: usize,
    begin_hint_ms: Option<u64>,
    end_hint_ms: Option<u64>,
}

/// Aligns known reference lyrics (plain text or line-timed LRC) onto Whisper word timestamps
/// using Needleman-Wunsch global sequence alignment and proportional interpolation.
pub fn align_lyrics_to_whisper(
    raw_lyrics: &str,
    whisper_words: &[TimedWord],
    total_audio_ms: u64,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    let parsed = parse_lyrics_document(raw_lyrics);
    align_parsed_lyrics_to_whisper(&parsed, whisper_words, total_audio_ms)
}

/// Aligns a pre-parsed [`ParsedLyrics`] document onto Whisper word timestamps.
pub fn align_parsed_lyrics_to_whisper(
    parsed: &ParsedLyrics,
    whisper_words: &[TimedWord],
    total_audio_ms: u64,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    if parsed.sections.is_empty() {
        return Err(crate::error::LyricsError::Alignment(
            "reference lyrics file contains no lyric lines".into(),
        ));
    }

    let mut targets = Vec::new();
    let mut word_line_idx = Vec::new();
    let mut line_meta: Vec<LineSlot> = Vec::new();

    for (sec_idx, lines) in parsed.sections.iter().enumerate() {
        for line in lines {
            let words = split_display_words(&line.text);
            if words.is_empty() {
                continue;
            }
            let cur_line_idx = line_meta.len();
            line_meta.push(LineSlot {
                section_idx: sec_idx,
                song_part: line.section.clone(),
                word_count: words.len(),
                begin_hint_ms: line.begin_hint_ms,
                end_hint_ms: line.end_hint_ms,
            });
            for w in words {
                targets.push(TargetWord {
                    norm: normalize_word(&w),
                    display: w,
                });
                word_line_idx.push(cur_line_idx);
            }
        }
    }

    if targets.is_empty() {
        return Err(crate::error::LyricsError::Alignment(
            "reference lyrics contain no alignable words".into(),
        ));
    }

    let n = targets.len();
    let m = whisper_words.len();

    let mut matched_times: Vec<Option<(u64, u64)>> = vec![None; n];
    let mut matched_count = 0usize;

    let max_audio_ms = total_audio_ms
        .max(whisper_words.last().map(|w| w.end_ms).unwrap_or(0))
        .max(
            line_meta
                .iter()
                .filter_map(|l| l.end_hint_ms.or(l.begin_hint_ms))
                .max()
                .unwrap_or(0),
        );

    let line_bounds: Vec<Option<(u64, u64)>> = line_meta
        .iter()
        .map(|slot| {
            slot.begin_hint_ms.map(|lo| {
                let hi = slot.end_hint_ms.unwrap_or(max_audio_ms).max(lo + 400);
                (lo, hi)
            })
        })
        .collect();

    if m > 0 {
        let whisper_norms: Vec<String> = whisper_words
            .iter()
            .map(|w| normalize_word(&w.text))
            .collect();

        // Banded/full Needleman-Wunsch DP table (n x m words per song is typically < 1500 x 1500).
        let cols = m + 1;
        let mut dp = vec![0.0f32; (n + 1) * cols];
        let mut back = vec![0u8; (n + 1) * cols]; // 1 = diag, 2 = up (skip target), 3 = left (skip whisper)

        let gap_target = -0.35f32;
        let gap_whisper = -0.25f32;

        for i in 1..=n {
            dp[i * cols] = dp[(i - 1) * cols] + gap_target;
            back[i * cols] = 2;
        }
        for j in 1..=m {
            dp[j] = dp[j - 1] + gap_whisper;
            back[j] = 3;
        }

        for i in 1..=n {
            let ti = &targets[i - 1].norm;
            let bounds = line_bounds[word_line_idx[i - 1]];
            for j in 1..=m {
                let wj = &whisper_norms[j - 1];
                let sim = word_similarity(ti, wj);
                let (in_window, time_bias) = lrc_window_score(bounds, &whisper_words[j - 1]);
                let match_score = if !in_window {
                    -10.0
                } else if sim >= 0.45 {
                    sim * 2.0 + time_bias
                } else {
                    -1.0 + sim + time_bias.min(0.0)
                };

                let diag = dp[(i - 1) * cols + (j - 1)] + match_score;
                let up = dp[(i - 1) * cols + j] + gap_target;
                let left = dp[i * cols + (j - 1)] + gap_whisper;

                if diag >= up && diag >= left {
                    dp[i * cols + j] = diag;
                    back[i * cols + j] = 1;
                } else if up >= left {
                    dp[i * cols + j] = up;
                    back[i * cols + j] = 2;
                } else {
                    dp[i * cols + j] = left;
                    back[i * cols + j] = 3;
                }
            }
        }

        // Backtrack diagonal matches that meet a reasonable similarity floor inside any LRC window.
        let mut i = n;
        let mut j = m;
        while i > 0 || j > 0 {
            let dir = back[i * cols + j];
            match dir {
                1 if i > 0 && j > 0 => {
                    let bounds = line_bounds[word_line_idx[i - 1]];
                    let (in_window, _) = lrc_window_score(bounds, &whisper_words[j - 1]);
                    let sim = word_similarity(&targets[i - 1].norm, &whisper_norms[j - 1]);
                    if in_window && sim >= 0.45 {
                        matched_times[i - 1] =
                            Some((whisper_words[j - 1].begin_ms, whisper_words[j - 1].end_ms));
                        matched_count += 1;
                    }
                    i -= 1;
                    j -= 1;
                }
                2 if i > 0 => {
                    i -= 1;
                }
                _ if j > 0 => {
                    j -= 1;
                }
                _ => break,
            }
        }
    }

    // Interpolate any unmatched spans cleanly between anchor timestamps / LRC line hints.
    let min_end_ms = whisper_words.first().map(|w| w.begin_ms).unwrap_or(0);
    let max_end_ms = max_audio_ms.max(min_end_ms + (n as u64) * 200);

    let resolved_times = if parsed.has_lrc_timestamps {
        interpolate_unmatched_words_lrc(
            &targets,
            &matched_times,
            &word_line_idx,
            &line_bounds,
            max_end_ms,
        )
    } else {
        interpolate_unmatched_words(&targets, &matched_times, min_end_ms, max_end_ms)
    };

    // Reconstruct sections -> lines -> words.
    let mut divs: Vec<LyricDiv> = Vec::new();
    let mut word_cursor = 0usize;

    let max_sec = line_meta.iter().map(|s| s.section_idx).max().unwrap_or(0);
    let mut lines_by_sec: Vec<(String, Vec<LyricLine>)> = (0..=max_sec)
        .map(|s| {
            let part = line_meta
                .iter()
                .find(|slot| slot.section_idx == s)
                .map(|slot| slot.song_part.clone())
                .unwrap_or_else(|| String::from("Verse"));
            (part, Vec::new())
        })
        .collect();

    for (line_counter, slot) in (1usize..).zip(line_meta.iter()) {
        let mut words = Vec::with_capacity(slot.word_count);
        for _ in 0..slot.word_count {
            let (begin_ms, end_ms) = resolved_times[word_cursor];
            words.push(TimedWord {
                text: targets[word_cursor].display.clone(),
                begin_ms,
                end_ms,
            });
            word_cursor += 1;
        }
        let line_begin = words.first().map(|w| w.begin_ms).unwrap_or(0);
        let line_end = words.last().map(|w| w.end_ms).unwrap_or(line_begin);
        lines_by_sec[slot.section_idx].1.push(LyricLine {
            key: format!("L{line_counter}"),
            agent: String::from("v1"),
            begin_ms: line_begin,
            end_ms: line_end,
            words,
        });
    }

    if parsed.has_lrc_timestamps && !parsed.has_explicit_sections && lines_by_sec.len() == 1 {
        let (song_part, lines) = lines_by_sec.pop().expect("single section");
        divs.extend(split_lines_into_divs_by_gap(lines, &song_part, 3500));
    } else {
        for (song_part, lines) in lines_by_sec {
            if lines.is_empty() {
                continue;
            }
            let begin_ms = lines.first().map(|l| l.begin_ms).unwrap_or(0);
            let end_ms = lines.last().map(|l| l.end_ms).unwrap_or(begin_ms);
            divs.push(LyricDiv {
                song_part,
                begin_ms,
                end_ms,
                lines,
            });
        }
    }

    let stats = AlignmentStats {
        total_words: n,
        matched_words: matched_count,
        interpolated_words: n - matched_count,
    };

    Ok((divs, stats))
}

fn lrc_window_score(bounds: Option<(u64, u64)>, word: &TimedWord) -> (bool, f32) {
    let Some((lo, hi)) = bounds else {
        return (true, 0.0);
    };
    const SLACK_MS: u64 = 2_500;
    if word.end_ms + SLACK_MS < lo || word.begin_ms > hi + SLACK_MS {
        return (false, -10.0);
    }
    let mid = (word.begin_ms + word.end_ms) / 2;
    let bias = if mid < lo {
        -0.15 * ((lo - mid) as f32 / 1000.0)
    } else if mid > hi {
        -0.15 * ((mid - hi) as f32 / 1000.0)
    } else {
        0.25
    };
    (true, bias)
}

fn word_similarity(a: &str, b: &str) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a == b {
        return 1.0;
    }
    let lev = normalized_levenshtein(a, b) as f32;
    let skeleton_a = consonant_skeleton(a);
    let skeleton_b = consonant_skeleton(b);
    let skel = if !skeleton_a.is_empty() && !skeleton_b.is_empty() {
        normalized_levenshtein(&skeleton_a, &skeleton_b) as f32
    } else {
        lev
    };
    (0.75 * lev + 0.25 * skel).clamp(0.0, 1.0)
}

fn consonant_skeleton(s: &str) -> String {
    let vowels: HashSet<char> = ['a', 'e', 'i', 'o', 'u', 'y'].into_iter().collect();
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx == 0 || !vowels.contains(&ch) {
            out.push(ch);
        }
    }
    out
}

fn interpolate_unmatched_words_lrc(
    targets: &[TargetWord],
    matched: &[Option<(u64, u64)>],
    word_line_idx: &[usize],
    line_bounds: &[Option<(u64, u64)>],
    ceiling_ms: u64,
) -> Vec<(u64, u64)> {
    let n = targets.len();
    let mut out = vec![(0u64, 0u64); n];
    for (idx, val) in matched.iter().enumerate() {
        if let Some(span) = val {
            out[idx] = *span;
        }
    }

    let mut pos = 0usize;
    while pos < n {
        if matched[pos].is_some() {
            pos += 1;
            continue;
        }
        let run_start = pos;
        while pos < n && matched[pos].is_none() {
            pos += 1;
        }
        let run_end = pos;
        let next_anchor_b = (run_end < n)
            .then(|| matched[run_end].map(|(b, _)| b))
            .flatten();
        let mut cursor = if run_start == 0 {
            0
        } else {
            out[run_start - 1].1
        };

        // Split the unmatched run at LRC line boundaries so missed lines stay anchored to their line cues.
        let mut slice_start = run_start;
        while slice_start < run_end {
            let line_idx = word_line_idx[slice_start];
            let mut slice_end = slice_start + 1;
            while slice_end < run_end && word_line_idx[slice_end] == line_idx {
                slice_end += 1;
            }
            let words_cnt = (slice_end - slice_start) as u64;
            let is_line_start = slice_start == 0 || word_line_idx[slice_start - 1] != line_idx;
            let next_same_line =
                slice_end == run_end && slice_end < n && word_line_idx[slice_end] == line_idx;

            let slice_floor = if is_line_start {
                if let Some((hint_lo, _)) = line_bounds[line_idx] {
                    if let Some(nb) = next_anchor_b {
                        if next_same_line {
                            hint_lo.min(nb.saturating_sub(words_cnt * 120)).max(cursor)
                        } else {
                            let rem = ((n - slice_start) as u64).min(6);
                            hint_lo
                                .max(cursor)
                                .min(nb.saturating_sub(rem * 40).max(cursor))
                        }
                    } else {
                        hint_lo.max(cursor)
                    }
                } else {
                    cursor
                }
            } else {
                cursor
            };

            let line_hi = line_bounds[line_idx]
                .map(|(_, hi)| hi)
                .unwrap_or(ceiling_ms);
            let hard_upper = if next_same_line {
                next_anchor_b.unwrap_or(ceiling_ms)
            } else {
                next_anchor_b.map_or(line_hi, |nb| line_hi.min(nb))
            };

            let mut slice_ceil = if !next_same_line && hard_upper.saturating_sub(slice_floor) > 3500
            {
                let natural_end = slice_floor + (words_cnt * 550).max(2500);
                hard_upper.min(natural_end)
            } else {
                hard_upper
            };
            slice_ceil = slice_ceil.max(slice_floor + words_cnt * 40);
            if let Some(nb) = next_anchor_b
                && slice_end == run_end
            {
                slice_ceil = slice_ceil.min(nb.max(slice_floor + 40));
            }

            distribute_span(
                &targets[slice_start..slice_end],
                &mut out[slice_start..slice_end],
                slice_floor,
                slice_ceil,
            );
            cursor = out[slice_end - 1].1;
            slice_start = slice_end;
        }
    }

    enforce_monotonic_spans(&mut out, matched);
    out
}

fn interpolate_unmatched_words(
    targets: &[TargetWord],
    matched: &[Option<(u64, u64)>],
    floor_ms: u64,
    ceiling_ms: u64,
) -> Vec<(u64, u64)> {
    let n = targets.len();
    let mut out = vec![(0u64, 0u64); n];
    let anchors: Vec<usize> = matched
        .iter()
        .enumerate()
        .filter_map(|(idx, val)| val.map(|_| idx))
        .collect();

    if anchors.is_empty() {
        distribute_span(
            targets,
            &mut out,
            floor_ms,
            ceiling_ms.max(floor_ms + (n as u64) * 200),
        );
        return out;
    }

    for &idx in &anchors {
        out[idx] = matched[idx].expect("anchor exists");
    }

    // Leading unmatched block before first anchor.
    let first = anchors[0];
    if first > 0 {
        let first_begin = out[first].0;
        let lead_start = floor_ms.min(first_begin.saturating_sub((first as u64) * 250));
        distribute_span(
            &targets[..first],
            &mut out[..first],
            lead_start,
            first_begin,
        );
    }

    // Gaps between consecutive anchors.
    for pair in anchors.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b > a + 1 {
            let gap_start = out[a].1;
            let gap_end = out[b].0.max(gap_start);
            distribute_span(&targets[a + 1..b], &mut out[a + 1..b], gap_start, gap_end);
        }
    }

    // Trailing unmatched block after last anchor.
    let last = *anchors.last().expect("non-empty anchors");
    if last + 1 < n {
        let trail_start = out[last].1;
        let rem = (n - 1 - last) as u64;
        let trail_end = ceiling_ms.max(trail_start + rem * 250);
        distribute_span(
            &targets[last + 1..],
            &mut out[last + 1..],
            trail_start,
            trail_end,
        );
    }

    enforce_monotonic_spans(&mut out, matched);
    out
}

fn enforce_monotonic_spans(out: &mut [(u64, u64)], matched: &[Option<(u64, u64)>]) {
    let n = out.len();
    let mut prev_end = 0u64;
    for (i, slot) in out.iter_mut().enumerate() {
        if slot.0 < prev_end {
            slot.0 = prev_end;
        }
        if slot.1 <= slot.0 {
            let next_start = if i + 1 < n && matched[i + 1].is_some() {
                matched[i + 1].unwrap().0
            } else {
                slot.0 + 80
            };
            slot.1 = next_start.max(slot.0 + 40);
        }
        prev_end = slot.1;
    }
}

fn distribute_span(targets: &[TargetWord], out: &mut [(u64, u64)], start_ms: u64, end_ms: u64) {
    if targets.is_empty() {
        return;
    }
    let span = end_ms.saturating_sub(start_ms);
    let weights: Vec<usize> = targets
        .iter()
        .map(|w| w.norm.chars().count().max(2))
        .collect();
    let total_weight: usize = weights.iter().sum::<usize>().max(1);

    let mut cursor = start_ms;
    for (idx, &w) in weights.iter().enumerate() {
        let next = if idx + 1 == targets.len() {
            end_ms.max(cursor + 40)
        } else {
            let frac = (w as f64) / (total_weight as f64);
            let dur = ((span as f64) * frac).round() as u64;
            (cursor + dur).min(end_ms)
        };
        out[idx] = (cursor, next.max(cursor + 40));
        cursor = out[idx].1;
    }
}

/// Groups free-form Whisper timed words into lines and sections when no reference lyrics file is provided.
pub fn group_words_into_divs(
    words: &[TimedWord],
    segment_end_breaks: &HashSet<usize>,
    gap_threshold_ms: u64,
    max_words_per_line: usize,
) -> Vec<LyricDiv> {
    if words.is_empty() {
        return Vec::new();
    }

    let mut lines: Vec<LyricLine> = Vec::new();
    let mut current_words: Vec<TimedWord> = Vec::new();

    for (idx, word) in words.iter().enumerate() {
        let should_break = if !current_words.is_empty() {
            let prev = current_words.last().expect("non-empty");
            let gap = word.begin_ms.saturating_sub(prev.end_ms);
            segment_end_breaks.contains(&idx)
                || gap >= gap_threshold_ms
                || current_words.len() >= max_words_per_line.max(1)
        } else {
            false
        };

        if should_break {
            let line_idx = lines.len() + 1;
            let begin_ms = current_words.first().map(|w| w.begin_ms).unwrap_or(0);
            let end_ms = current_words.last().map(|w| w.end_ms).unwrap_or(begin_ms);
            lines.push(LyricLine {
                key: format!("L{line_idx}"),
                agent: String::from("v1"),
                begin_ms,
                end_ms,
                words: std::mem::take(&mut current_words),
            });
        }

        current_words.push(word.clone());
    }

    if !current_words.is_empty() {
        let line_idx = lines.len() + 1;
        let begin_ms = current_words.first().map(|w| w.begin_ms).unwrap_or(0);
        let end_ms = current_words.last().map(|w| w.end_ms).unwrap_or(begin_ms);
        lines.push(LyricLine {
            key: format!("L{line_idx}"),
            agent: String::from("v1"),
            begin_ms,
            end_ms,
            words: current_words,
        });
    }

    split_lines_into_divs_by_gap(lines, "Verse", 3500)
}

pub fn split_lines_into_divs_by_gap(
    lines: Vec<LyricLine>,
    song_part: &str,
    gap_ms: u64,
) -> Vec<LyricDiv> {
    let mut divs: Vec<LyricDiv> = Vec::new();
    let mut current_div_lines: Vec<LyricLine> = Vec::new();

    for line in lines {
        if let Some(prev) = current_div_lines.last()
            && line.begin_ms.saturating_sub(prev.end_ms) >= gap_ms
        {
            let begin_ms = current_div_lines.first().map(|l| l.begin_ms).unwrap_or(0);
            let end_ms = current_div_lines
                .last()
                .map(|l| l.end_ms)
                .unwrap_or(begin_ms);
            divs.push(LyricDiv {
                song_part: song_part.to_string(),
                begin_ms,
                end_ms,
                lines: std::mem::take(&mut current_div_lines),
            });
        }
        current_div_lines.push(line);
    }

    if !current_div_lines.is_empty() {
        let begin_ms = current_div_lines.first().map(|l| l.begin_ms).unwrap_or(0);
        let end_ms = current_div_lines
            .last()
            .map(|l| l.end_ms)
            .unwrap_or(begin_ms);
        divs.push(LyricDiv {
            song_part: song_part.to_string(),
            begin_ms,
            end_ms,
            lines: current_div_lines,
        });
    }

    divs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_section_headers_and_stanzas() {
        let input = "\
[Intro]
Ah yeah

[Pre-Chorus]
Hold me close
Never let go

[Chorus]
Dancing in the dark
";
        let sections = parse_reference_lyrics(input);
        assert_eq!(sections.len(), 3);
        assert_eq!(sections[0][0].section, "Intro");
        assert_eq!(sections[1][0].section, "PreChorus");
        assert_eq!(sections[1].len(), 2);
        assert_eq!(sections[2][0].section, "Chorus");
    }

    #[test]
    fn parses_lrc_timestamps_metadata_and_unicode_spaces() {
        let input = "\u{feff}\
[ti:Angry Woman]
[ar:Ashe]
[length:02:33]
[00:04.615]Hey baby, why don't you smile?
[00:07.180]You got such a pretty face\u{00a0}(I know, I know, I know)
[00:14.128]I'm only here for a while, \u{2028}I want more than a taste\u{00a0}(I know)
[00:19.00]
[00:23.128][01:22.426]I'm about to <00:23.500>set my world on fire
";
        let parsed = parse_lyrics_document(input);
        assert!(parsed.has_lrc_timestamps);
        assert!(!parsed.has_explicit_sections);
        assert_eq!(parsed.metadata.title.as_deref(), Some("Angry Woman"));
        assert_eq!(parsed.metadata.artist.as_deref(), Some("Ashe"));

        let lines = &parsed.sections[0];
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0].begin_hint_ms, Some(4_615));
        assert_eq!(lines[0].end_hint_ms, Some(7_180));
        assert_eq!(lines[0].text, "Hey baby, why don't you smile?");
        assert_eq!(
            lines[1].text,
            "You got such a pretty face (I know, I know, I know)"
        );
        assert_eq!(
            lines[2].text,
            "I'm only here for a while, I want more than a taste (I know)"
        );
        // Empty timestamped line caps line 2 at 19_000 ms rather than emitting an empty line.
        assert_eq!(lines[2].end_hint_ms, Some(19_000));
        // Multi-timestamp line expands chronologically and strips inline `<...>` tags.
        assert_eq!(lines[3].begin_hint_ms, Some(23_128));
        assert_eq!(lines[3].text, "I'm about to set my world on fire");
        assert_eq!(lines[4].begin_hint_ms, Some(82_426));
        assert_eq!(lines[4].text, "I'm about to set my world on fire");
    }

    #[test]
    fn lrc_window_disambiguates_repeated_lines_and_anchors_missed_lines() {
        let lrc = "\
[00:05.000]I know
[00:12.000]Oh well
[00:20.000]I know
";
        // Whisper only detects "I know" at 5s and 20s, missing "Oh well" at 12s.
        let whisper = vec![
            TimedWord {
                text: "I".into(),
                begin_ms: 5_050,
                end_ms: 5_200,
            },
            TimedWord {
                text: "know".into(),
                begin_ms: 5_200,
                end_ms: 5_700,
            },
            TimedWord {
                text: "I".into(),
                begin_ms: 20_100,
                end_ms: 20_300,
            },
            TimedWord {
                text: "know".into(),
                begin_ms: 20_300,
                end_ms: 20_900,
            },
        ];

        let (divs, _) = align_lyrics_to_whisper(lrc, &whisper, 25_000).unwrap();
        // Gaps > 3.5s automatically split unheaded LRC into 3 <div> sections.
        assert_eq!(divs.len(), 3);
        assert_eq!(divs[0].lines[0].begin_ms, 5_050);
        // Unmatched middle line stays anchored at its [00:12.000] cue instead of drifting to 5.7s.
        assert_eq!(divs[1].lines[0].words[0].text, "Oh");
        assert_eq!(divs[1].lines[0].begin_ms, 12_000);
        assert!(divs[1].lines[0].end_ms <= 16_000);
        assert_eq!(divs[2].lines[0].begin_ms, 20_100);
    }

    #[test]
    fn companion_parser_strips_lrc_timestamps_and_tags() {
        let lrc = "\
[ti:Test]
[00:04.615]First line
[00:07.180]
[Verse 1]
[00:10.000]Second <00:10.500>line
";
        assert_eq!(
            parse_companion_lines(lrc),
            vec!["First line", "Second line"]
        );
    }

    #[test]
    fn aligns_misheard_and_missing_words_monotonically() {
        let lyrics = "[Chorus]\nHold me closer, tiny dancer\nCount the headlights";
        let whisper = vec![
            TimedWord {
                text: "Hold".into(),
                begin_ms: 10_000,
                end_ms: 10_300,
            },
            TimedWord {
                text: "me".into(),
                begin_ms: 10_300,
                end_ms: 10_500,
            },
            TimedWord {
                text: "closer".into(),
                begin_ms: 10_500,
                end_ms: 11_000,
            },
            TimedWord {
                text: "Tony".into(),
                begin_ms: 11_100,
                end_ms: 11_450,
            },
            TimedWord {
                text: "Danza".into(),
                begin_ms: 11_450,
                end_ms: 12_000,
            },
            TimedWord {
                text: "headlights".into(),
                begin_ms: 12_700,
                end_ms: 13_400,
            },
        ];

        let (divs, stats) = align_lyrics_to_whisper(lyrics, &whisper, 15_000).unwrap();
        assert_eq!(divs.len(), 1);
        assert_eq!(divs[0].song_part, "Chorus");
        assert_eq!(divs[0].lines.len(), 2);
        assert_eq!(divs[0].lines[0].words.len(), 5);
        assert_eq!(divs[0].lines[0].words[3].text, "tiny");
        assert_eq!(divs[0].lines[0].words[4].text, "dancer");
        assert_eq!(divs[0].lines[1].words[0].text, "Count");
        assert_eq!(divs[0].lines[1].words[2].text, "headlights");
        assert_eq!(divs[0].lines[1].words[2].begin_ms, 12_700);
        assert!(stats.matched_words >= 4);

        let mut prev_end = 0;
        for line in &divs[0].lines {
            assert!(line.begin_ms <= line.end_ms);
            for w in &line.words {
                assert!(w.begin_ms >= prev_end);
                assert!(w.begin_ms < w.end_ms);
                prev_end = w.end_ms;
            }
        }
    }
}
