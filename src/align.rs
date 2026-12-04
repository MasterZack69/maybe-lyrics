use std::collections::HashSet;

use strsim::normalized_levenshtein;

use crate::error::Result;
use crate::ttml::{LyricDiv, LyricLine, TimedWord};

/// A parsed input lyrics line with optional section metadata.
#[derive(Debug, Clone)]
pub struct ReferenceLine {
    pub section: String,
    pub text: String,
}

/// Parses plain-text reference lyrics into sections and lines.
///
/// Supports optional section markers such as `[Intro]`, `[Verse]`, `[Chorus]`, `[Pre-Chorus]`,
/// `[Bridge]`, `[Outro]`, etc. Blank lines start a new `<div>` section preserving stanza layout.
pub fn parse_reference_lyrics(raw: &str) -> Vec<Vec<ReferenceLine>> {
    let mut sections: Vec<Vec<ReferenceLine>> = Vec::new();
    let mut current_section: Vec<ReferenceLine> = Vec::new();
    let mut current_part = String::from("Verse");

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !current_section.is_empty() {
                sections.push(std::mem::take(&mut current_section));
            }
            continue;
        }

        if let Some(part) = parse_section_header(trimmed) {
            if !current_section.is_empty() {
                sections.push(std::mem::take(&mut current_section));
            }
            current_part = part;
            continue;
        }

        current_section.push(ReferenceLine {
            section: current_part.clone(),
            text: trimmed.to_string(),
        });
    }

    if !current_section.is_empty() {
        sections.push(current_section);
    }

    sections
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

/// Aligns known reference lyrics onto Whisper word timestamps using Needleman-Wunsch
/// global sequence alignment with character/phonetic similarity and proportional interpolation
/// for unmatched words.
pub fn align_lyrics_to_whisper(
    raw_lyrics: &str,
    whisper_words: &[TimedWord],
    total_audio_ms: u64,
) -> Result<(Vec<LyricDiv>, AlignmentStats)> {
    let parsed_sections = parse_reference_lyrics(raw_lyrics);
    if parsed_sections.is_empty() {
        return Err(crate::error::LyricsError::Alignment(
            "reference lyrics file contains no lyric lines".into(),
        ));
    }

    let mut targets = Vec::new();
    let mut line_meta: Vec<(usize, String, usize)> = Vec::new(); // (section_idx, song_part, word_count)

    for (sec_idx, lines) in parsed_sections.iter().enumerate() {
        for line in lines {
            let words = split_display_words(&line.text);
            if words.is_empty() {
                continue;
            }
            line_meta.push((sec_idx, line.section.clone(), words.len()));
            for w in words {
                targets.push(TargetWord {
                    norm: normalize_word(&w),
                    display: w,
                });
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
            for j in 1..=m {
                let wj = &whisper_norms[j - 1];
                let sim = word_similarity(ti, wj);
                let match_score = if sim >= 0.45 { sim * 2.0 } else { -1.0 + sim };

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

        // Backtrack diagonal matches that meet a reasonable similarity floor.
        let mut i = n;
        let mut j = m;
        while i > 0 || j > 0 {
            let dir = back[i * cols + j];
            match dir {
                1 if i > 0 && j > 0 => {
                    let sim = word_similarity(&targets[i - 1].norm, &whisper_norms[j - 1]);
                    if sim >= 0.45 {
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

    // Interpolate any unmatched spans cleanly between anchor timestamps.
    let min_end_ms = whisper_words.first().map(|w| w.begin_ms).unwrap_or(0);
    let max_end_ms = total_audio_ms
        .max(whisper_words.last().map(|w| w.end_ms).unwrap_or(0))
        .max(min_end_ms + (n as u64) * 200);

    let resolved_times =
        interpolate_unmatched_words(&targets, &matched_times, min_end_ms, max_end_ms);

    // Reconstruct sections -> lines -> words.
    let mut divs: Vec<LyricDiv> = Vec::new();
    let mut word_cursor = 0usize;

    let max_sec = line_meta.iter().map(|(s, _, _)| *s).max().unwrap_or(0);
    let mut lines_by_sec: Vec<(String, Vec<LyricLine>)> = (0..=max_sec)
        .map(|s| {
            let part = line_meta
                .iter()
                .find(|(sec, _, _)| *sec == s)
                .map(|(_, part, _)| part.clone())
                .unwrap_or_else(|| String::from("Verse"));
            (part, Vec::new())
        })
        .collect();

    for (line_counter, &(sec_idx, _, count)) in (1usize..).zip(line_meta.iter()) {
        let mut words = Vec::with_capacity(count);
        for _ in 0..count {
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
        lines_by_sec[sec_idx].1.push(LyricLine {
            key: format!("L{line_counter}"),
            agent: String::from("v1"),
            begin_ms: line_begin,
            end_ms: line_end,
            words,
        });
    }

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

    let stats = AlignmentStats {
        total_words: n,
        matched_words: matched_count,
        interpolated_words: n - matched_count,
    };

    Ok((divs, stats))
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

    // Guarantee monotonic non-overlapping progression and positive durations.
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

    out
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

    // Split into <div> sections whenever there is an extended instrumental break (>= 3.5s).
    let mut divs: Vec<LyricDiv> = Vec::new();
    let mut current_div_lines: Vec<LyricLine> = Vec::new();

    for line in lines {
        if let Some(prev) = current_div_lines.last()
            && line.begin_ms.saturating_sub(prev.end_ms) >= 3500
        {
            let begin_ms = current_div_lines.first().map(|l| l.begin_ms).unwrap_or(0);
            let end_ms = current_div_lines
                .last()
                .map(|l| l.end_ms)
                .unwrap_or(begin_ms);
            divs.push(LyricDiv {
                song_part: String::from("Verse"),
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
            song_part: String::from("Verse"),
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
