use std::collections::{BTreeMap, HashSet};
use std::io::Write;

use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, BytesText, Event};
use quick_xml::{Reader, Writer};

use crate::error::{LyricsError, Result};

pub const TTML_NS: &str = "http://www.w3.org/ns/ttml";
pub const TTM_NS: &str = "http://www.w3.org/ns/ttml#metadata";
pub const ITUNES_NS: &str = "http://music.apple.com/lyric-ttml-internal";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingMode {
    Word,
    Line,
}

impl TimingMode {
    pub fn as_attr(self) -> &'static str {
        match self {
            TimingMode::Word => "Word",
            TimingMode::Line => "Line",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedWord {
    pub text: String,
    pub begin_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LyricLine {
    pub key: String,
    pub agent: String,
    pub begin_ms: u64,
    pub end_ms: u64,
    pub words: Vec<TimedWord>,
}

impl LyricLine {
    pub fn full_text(&self) -> String {
        self.words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LyricDiv {
    pub song_part: String,
    pub begin_ms: u64,
    pub end_ms: u64,
    pub lines: Vec<LyricLine>,
}

#[derive(Debug, Clone)]
pub struct TranslationTrack {
    pub lang: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TransliterationTrack {
    pub lang: String,
    pub automatically_created: bool,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TtmlDocument {
    pub lang: String,
    pub timing: TimingMode,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub songwriters: Vec<String>,
    pub leading_silence_ms: u64,
    pub duration_ms: u64,
    pub divs: Vec<LyricDiv>,
    pub translations: Vec<TranslationTrack>,
    pub transliterations: Vec<TransliterationTrack>,
}

#[derive(Debug, Clone)]
pub struct TtmlValidationReport {
    pub timing: TimingMode,
    pub lang: Option<String>,
    pub duration_ms: Option<u64>,
    pub div_count: usize,
    pub line_count: usize,
    pub word_count: usize,
    pub translation_langs: Vec<String>,
    pub transliteration_langs: Vec<String>,
    pub warnings: Vec<String>,
}

/// Formats a millisecond timestamp using Apple Music TTML clock conventions:
/// - `< 60s`: `S.mmm` (e.g. `9.258`)
/// - `< 1h`: `M:SS.mmm` (e.g. `2:51.333`)
/// - `>= 1h`: `H:MM:SS.mmm` (e.g. `1:02:03.450`)
pub fn format_ttml_time(ms: u64) -> String {
    let total_secs = ms / 1000;
    let millis = ms % 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if hours > 0 {
        format!("{hours}:{mins:02}:{secs:02}.{millis:03}")
    } else if mins > 0 {
        format!("{mins}:{secs:02}.{millis:03}")
    } else {
        format!("{secs}.{millis:03}")
    }
}

/// Formats `leadingSilence` attribute value (`"0"` when zero, else seconds with 3 decimals).
pub fn format_leading_silence(ms: u64) -> String {
    if ms == 0 {
        String::from("0")
    } else {
        let secs = ms / 1000;
        let millis = ms % 1000;
        format!("{secs}.{millis:03}")
    }
}

/// Parses SMIL/TTML clock expressions (`S.mmm`, `M:SS.mmm`, `HH:MM:SS.mmm`, `12.34s`).
pub fn parse_ttml_time(raw: &str) -> Result<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(LyricsError::Ttml("empty timestamp".into()));
    }

    if let Some(sec_str) = s.strip_suffix('s') {
        return parse_seconds_fraction(sec_str);
    }

    let parts: Vec<&str> = s.split(':').collect();
    match parts.len() {
        1 => parse_seconds_fraction(parts[0]),
        2 => {
            let mins: u64 = parts[0]
                .parse()
                .map_err(|_| LyricsError::Ttml(format!("invalid minutes in timestamp `{raw}`")))?;
            let sec_ms = parse_seconds_fraction(parts[1])?;
            Ok(mins * 60_000 + sec_ms)
        }
        3 => {
            let hours: u64 = parts[0]
                .parse()
                .map_err(|_| LyricsError::Ttml(format!("invalid hours in timestamp `{raw}`")))?;
            let mins: u64 = parts[1]
                .parse()
                .map_err(|_| LyricsError::Ttml(format!("invalid minutes in timestamp `{raw}`")))?;
            let sec_ms = parse_seconds_fraction(parts[2])?;
            Ok(hours * 3_600_000 + mins * 60_000 + sec_ms)
        }
        _ => Err(LyricsError::Ttml(format!("invalid timestamp `{raw}`"))),
    }
}

fn parse_seconds_fraction(s: &str) -> Result<u64> {
    let (sec_part, frac_part) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s, ""),
    };
    let secs: u64 = sec_part
        .parse()
        .map_err(|_| LyricsError::Ttml(format!("invalid seconds in timestamp `{s}`")))?;

    let millis: u64 = if frac_part.is_empty() {
        0
    } else {
        let mut digits = frac_part.chars().take(3).collect::<String>();
        while digits.len() < 3 {
            digits.push('0');
        }
        if !digits.chars().all(|c| c.is_ascii_digit()) {
            return Err(LyricsError::Ttml(format!(
                "invalid fractional seconds in timestamp `{s}`"
            )));
        }
        digits
            .parse()
            .map_err(|_| LyricsError::Ttml(format!("invalid millis in timestamp `{s}`")))?
    };

    Ok(secs * 1000 + millis)
}

/// Renders a [`TtmlDocument`] into UTF-8 XML without BOM.
pub fn render_ttml(doc: &TtmlDocument) -> Result<String> {
    let mut writer = Writer::new_with_indent(Vec::new(), b' ', 2);
    writer
        .write_event(Event::Decl(BytesDecl::new("1.0", Some("utf-8"), None)))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    let mut tt = BytesStart::new("tt");
    tt.push_attribute(("xmlns", TTML_NS));
    tt.push_attribute(("xmlns:itunes", ITUNES_NS));
    tt.push_attribute(("xmlns:ttm", TTM_NS));
    tt.push_attribute(("itunes:timing", doc.timing.as_attr()));
    tt.push_attribute(("xml:lang", doc.lang.as_str()));
    writer
        .write_event(Event::Start(tt))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    // <head><metadata>
    writer
        .write_event(Event::Start(BytesStart::new("head")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    writer
        .write_event(Event::Start(BytesStart::new("metadata")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    if let Some(title) = &doc.title {
        writer
            .write_event(Event::Start(BytesStart::new("ttm:title")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        writer
            .write_event(Event::Text(BytesText::new(title)))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        writer
            .write_event(Event::End(BytesEnd::new("ttm:title")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    let mut agent = BytesStart::new("ttm:agent");
    agent.push_attribute(("type", "person"));
    agent.push_attribute(("xml:id", "v1"));
    if let Some(artist) = &doc.artist {
        writer
            .write_event(Event::Start(agent))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        let mut name_el = BytesStart::new("ttm:name");
        name_el.push_attribute(("type", "full"));
        writer
            .write_event(Event::Start(name_el))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        writer
            .write_event(Event::Text(BytesText::new(artist)))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        writer
            .write_event(Event::End(BytesEnd::new("ttm:name")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        writer
            .write_event(Event::End(BytesEnd::new("ttm:agent")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    } else {
        writer
            .write_event(Event::Empty(agent))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    // <iTunesMetadata>
    let mut meta = BytesStart::new("iTunesMetadata");
    meta.push_attribute(("xmlns", ITUNES_NS));
    let leading = format_leading_silence(doc.leading_silence_ms);
    meta.push_attribute(("leadingSilence", leading.as_str()));
    writer
        .write_event(Event::Start(meta))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    let all_keys: Vec<&str> = doc
        .divs
        .iter()
        .flat_map(|d| d.lines.iter().map(|l| l.key.as_str()))
        .collect();

    if doc.translations.is_empty() {
        writer
            .write_event(Event::Empty(BytesStart::new("translations")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    } else {
        writer
            .write_event(Event::Start(BytesStart::new("translations")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        for tr in &doc.translations {
            let mut tr_el = BytesStart::new("translation");
            tr_el.push_attribute(("type", "subtitle"));
            tr_el.push_attribute(("xml:lang", tr.lang.as_str()));
            writer
                .write_event(Event::Start(tr_el))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            for (key, text) in all_keys.iter().zip(tr.lines.iter()) {
                if text.trim().is_empty() {
                    continue;
                }
                let mut text_el = BytesStart::new("text");
                text_el.push_attribute(("for", *key));
                writer
                    .write_event(Event::Start(text_el))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                writer
                    .write_event(Event::Text(BytesText::new(text)))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                writer
                    .write_event(Event::End(BytesEnd::new("text")))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            }
            writer
                .write_event(Event::End(BytesEnd::new("translation")))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("translations")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    if !doc.songwriters.is_empty() {
        writer
            .write_event(Event::Start(BytesStart::new("songwriters")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        for sw in &doc.songwriters {
            writer
                .write_event(Event::Start(BytesStart::new("songwriter")))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            writer
                .write_event(Event::Text(BytesText::new(sw)))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            writer
                .write_event(Event::End(BytesEnd::new("songwriter")))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("songwriters")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    if !doc.transliterations.is_empty() {
        writer
            .write_event(Event::Start(BytesStart::new("transliterations")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        for tl in &doc.transliterations {
            let mut tl_el = BytesStart::new("transliteration");
            tl_el.push_attribute((
                "automaticallyCreated",
                if tl.automatically_created {
                    "true"
                } else {
                    "false"
                },
            ));
            tl_el.push_attribute(("xml:lang", tl.lang.as_str()));
            writer
                .write_event(Event::Start(tl_el))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            for (key, text) in all_keys.iter().zip(tl.lines.iter()) {
                if text.trim().is_empty() {
                    continue;
                }
                let mut text_el = BytesStart::new("text");
                text_el.push_attribute(("for", *key));
                writer
                    .write_event(Event::Start(text_el))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                writer
                    .write_event(Event::Text(BytesText::new(text)))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                writer
                    .write_event(Event::End(BytesEnd::new("text")))
                    .map_err(|e| LyricsError::Ttml(e.to_string()))?;
            }
            writer
                .write_event(Event::End(BytesEnd::new("transliteration")))
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("transliterations")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    writer
        .write_event(Event::End(BytesEnd::new("iTunesMetadata")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    writer
        .write_event(Event::End(BytesEnd::new("metadata")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    writer
        .write_event(Event::End(BytesEnd::new("head")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    // <body dur="...">
    let mut body = BytesStart::new("body");
    let body_dur = format_ttml_time(doc.duration_ms);
    body.push_attribute(("dur", body_dur.as_str()));
    writer
        .write_event(Event::Start(body))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    for div in &doc.divs {
        let mut div_el = BytesStart::new("div");
        let div_begin = format_ttml_time(div.begin_ms);
        let div_end = format_ttml_time(div.end_ms);
        div_el.push_attribute(("begin", div_begin.as_str()));
        div_el.push_attribute(("end", div_end.as_str()));
        div_el.push_attribute(("itunes:songPart", div.song_part.as_str()));
        writer
            .write_event(Event::Start(div_el))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;

        for line in &div.lines {
            let mut p_el = BytesStart::new("p");
            let p_begin = format_ttml_time(line.begin_ms);
            let p_end = format_ttml_time(line.end_ms);
            p_el.push_attribute(("begin", p_begin.as_str()));
            p_el.push_attribute(("end", p_end.as_str()));
            p_el.push_attribute(("itunes:key", line.key.as_str()));
            p_el.push_attribute(("ttm:agent", line.agent.as_str()));

            match doc.timing {
                TimingMode::Line => {
                    writer
                        .write_event(Event::Start(p_el))
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    writer
                        .write_event(Event::Text(BytesText::new(&line.full_text())))
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    writer
                        .write_event(Event::End(BytesEnd::new("p")))
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                }
                TimingMode::Word => {
                    // Build <p>...</p> via a non-indenting writer so spaces between <span>s stay literal.
                    let mut p_writer = Writer::new(Vec::new());
                    p_writer
                        .write_event(Event::Start(p_el))
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    for (idx, word) in line.words.iter().enumerate() {
                        if idx > 0 {
                            p_writer
                                .write_event(Event::Text(BytesText::new(" ")))
                                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                        }
                        let mut span_el = BytesStart::new("span");
                        let w_begin = format_ttml_time(word.begin_ms);
                        let w_end = format_ttml_time(word.end_ms);
                        span_el.push_attribute(("begin", w_begin.as_str()));
                        span_el.push_attribute(("end", w_end.as_str()));
                        p_writer
                            .write_event(Event::Start(span_el))
                            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                        p_writer
                            .write_event(Event::Text(BytesText::new(&word.text)))
                            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                        p_writer
                            .write_event(Event::End(BytesEnd::new("span")))
                            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    }
                    p_writer
                        .write_event(Event::End(BytesEnd::new("p")))
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    let p_bytes = p_writer.into_inner();

                    writer
                        .get_mut()
                        .write_all(b"\n      ")
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                    writer
                        .get_mut()
                        .write_all(&p_bytes)
                        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
                }
            }
        }

        if doc.timing == TimingMode::Word && !div.lines.is_empty() {
            writer
                .get_mut()
                .write_all(b"\n    ")
                .map_err(|e| LyricsError::Ttml(e.to_string()))?;
        }
        writer
            .write_event(Event::End(BytesEnd::new("div")))
            .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    }

    writer
        .write_event(Event::End(BytesEnd::new("body")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;
    writer
        .write_event(Event::End(BytesEnd::new("tt")))
        .map_err(|e| LyricsError::Ttml(e.to_string()))?;

    let bytes = writer.into_inner();
    let mut xml = String::from_utf8(bytes)
        .map_err(|e| LyricsError::Ttml(format!("invalid UTF-8 generated: {e}")))?;
    if !xml.ends_with('\n') {
        xml.push('\n');
    }
    Ok(xml)
}

/// Validates an Apple Music / W3C TTML timed lyrics document and summarizes its structure.
pub fn validate_ttml(xml: &str) -> Result<TtmlValidationReport> {
    if xml.starts_with('\u{FEFF}') {
        return Err(LyricsError::Ttml(
            "TTML file contains UTF-8 BOM (must be UTF-8 without BOM)".into(),
        ));
    }

    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut saw_tt = false;
    let mut timing: Option<TimingMode> = None;
    let mut lang: Option<String> = None;
    let mut duration_ms: Option<u64> = None;
    let mut div_count = 0usize;
    let mut line_count = 0usize;
    let mut word_count = 0usize;
    let mut line_keys: HashSet<String> = HashSet::new();
    let mut translation_refs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut transliteration_refs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut current_meta_lang: Option<(bool, String)> = None; // (is_translation, lang)
    let mut warnings = Vec::new();

    let mut current_p_bounds: Option<(u64, u64)> = None;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Eof) => break,
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let name = e.name();
                let local = local_name(name.as_ref());
                match local {
                    "tt" => {
                        saw_tt = true;
                        let mut has_ttml_ns = false;
                        for attr in e.attributes().flatten() {
                            let k = std::str::from_utf8(attr.key.as_ref()).unwrap_or("");
                            let v = attr.unescape_value().unwrap_or_default().into_owned();
                            if k == "xmlns" && v == TTML_NS {
                                has_ttml_ns = true;
                            } else if k.ends_with(":timing") || k == "timing" {
                                timing = match v.as_str() {
                                    "Word" => Some(TimingMode::Word),
                                    "Line" => Some(TimingMode::Line),
                                    other => {
                                        return Err(LyricsError::Ttml(format!(
                                            "unsupported itunes:timing value `{other}`"
                                        )));
                                    }
                                };
                            } else if k == "xml:lang" {
                                lang = Some(v);
                            }
                        }
                        if !has_ttml_ns {
                            warnings.push(format!("missing `xmlns=\"{TTML_NS}\"` on <tt>"));
                        }
                    }
                    "translation" => {
                        let tr_lang = get_attr(e, "xml:lang").unwrap_or_else(|| "und".into());
                        translation_refs.entry(tr_lang.clone()).or_default();
                        current_meta_lang = Some((true, tr_lang));
                    }
                    "transliteration" => {
                        let tl_lang = get_attr(e, "xml:lang").unwrap_or_else(|| "und".into());
                        transliteration_refs.entry(tl_lang.clone()).or_default();
                        current_meta_lang = Some((false, tl_lang));
                    }
                    "text" => {
                        if let (Some((is_tr, l)), Some(for_key)) =
                            (&current_meta_lang, get_attr(e, "for"))
                        {
                            if *is_tr {
                                translation_refs.entry(l.clone()).or_default().push(for_key);
                            } else {
                                transliteration_refs
                                    .entry(l.clone())
                                    .or_default()
                                    .push(for_key);
                            }
                        }
                    }
                    "body" => {
                        if let Some(dur) = get_attr(e, "dur") {
                            duration_ms = Some(parse_ttml_time(&dur)?);
                        }
                    }
                    "div" => {
                        div_count += 1;
                        if let (Some(b), Some(end)) = (get_attr(e, "begin"), get_attr(e, "end")) {
                            let b_ms = parse_ttml_time(&b)?;
                            let e_ms = parse_ttml_time(&end)?;
                            if b_ms > e_ms {
                                return Err(LyricsError::Ttml(format!(
                                    "<div> begin ({b}) > end ({end})"
                                )));
                            }
                        }
                    }
                    "p" => {
                        line_count += 1;
                        let b = get_attr(e, "begin").ok_or_else(|| {
                            LyricsError::Ttml(format!("line #{line_count} <p> missing `begin`"))
                        })?;
                        let end = get_attr(e, "end").ok_or_else(|| {
                            LyricsError::Ttml(format!("line #{line_count} <p> missing `end`"))
                        })?;
                        let b_ms = parse_ttml_time(&b)?;
                        let e_ms = parse_ttml_time(&end)?;
                        if b_ms > e_ms {
                            return Err(LyricsError::Ttml(format!(
                                "line #{line_count} <p> begin ({b}) > end ({end})"
                            )));
                        }
                        if let Some(key) = get_attr_suffix(e, "key") {
                            line_keys.insert(key);
                        }
                        current_p_bounds = Some((b_ms, e_ms));
                    }
                    "span" => {
                        if let (Some(b), Some(end)) = (get_attr(e, "begin"), get_attr(e, "end")) {
                            word_count += 1;
                            let b_ms = parse_ttml_time(&b)?;
                            let e_ms = parse_ttml_time(&end)?;
                            if b_ms > e_ms {
                                return Err(LyricsError::Ttml(format!(
                                    "<span> begin ({b}) > end ({end})"
                                )));
                            }
                            if let Some((p_b, p_e)) = current_p_bounds
                                && (b_ms < p_b || e_ms > p_e)
                            {
                                warnings.push(format!(
                                    "span [{b}, {end}] extends outside parent <p> bounds"
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::End(ref e)) => {
                let name = e.name();
                match local_name(name.as_ref()) {
                    "p" => current_p_bounds = None,
                    "translation" | "transliteration" => current_meta_lang = None,
                    _ => {}
                }
            }
            Err(err) => {
                return Err(LyricsError::Ttml(format!("XML parse error: {err}")));
            }
            _ => {}
        }
        buf.clear();
    }

    if !saw_tt {
        return Err(LyricsError::Ttml("missing root <tt> element".into()));
    }

    let timing = timing.unwrap_or(if word_count > 0 {
        TimingMode::Word
    } else {
        TimingMode::Line
    });

    if timing == TimingMode::Word && line_count > 0 && word_count == 0 {
        warnings.push("itunes:timing=\"Word\" declared, but no timed <span> elements found".into());
    }

    for (tr_lang, keys) in &translation_refs {
        for key in keys {
            if !line_keys.contains(key) {
                warnings.push(format!(
                    "translation `{tr_lang}` references unknown line key `{key}`"
                ));
            }
        }
    }
    for (tl_lang, keys) in &transliteration_refs {
        for key in keys {
            if !line_keys.contains(key) {
                warnings.push(format!(
                    "transliteration `{tl_lang}` references unknown line key `{key}`"
                ));
            }
        }
    }

    Ok(TtmlValidationReport {
        timing,
        lang,
        duration_ms,
        div_count,
        line_count,
        word_count,
        translation_langs: translation_refs.into_keys().collect(),
        transliteration_langs: transliteration_refs.into_keys().collect(),
        warnings,
    })
}

fn local_name(raw: &[u8]) -> &str {
    let s = std::str::from_utf8(raw).unwrap_or("");
    s.rsplit_once(':').map(|(_, r)| r).unwrap_or(s)
}

fn get_attr(el: &BytesStart<'_>, name: &str) -> Option<String> {
    el.attributes()
        .flatten()
        .find(|a| a.key.as_ref() == name.as_bytes())
        .and_then(|a| a.unescape_value().ok())
        .map(|v| v.into_owned())
}

fn get_attr_suffix(el: &BytesStart<'_>, suffix: &str) -> Option<String> {
    el.attributes()
        .flatten()
        .find(|a| {
            let k = std::str::from_utf8(a.key.as_ref()).unwrap_or("");
            k == suffix || k.ends_with(&format!(":{suffix}"))
        })
        .and_then(|a| a.unescape_value().ok())
        .map(|v| v.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_formatting_and_parsing_roundtrip() {
        for ms in [0u64, 160, 3_953, 9_258, 60_241, 171_333, 3_723_456] {
            let formatted = format_ttml_time(ms);
            let parsed = parse_ttml_time(&formatted).unwrap();
            assert_eq!(parsed, ms, "failed roundtrip for {ms}ms ({formatted})");
        }
        assert_eq!(format_ttml_time(9_258), "9.258");
        assert_eq!(format_ttml_time(171_333), "2:51.333");
        assert_eq!(format_ttml_time(3_723_456), "1:02:03.456");
    }

    #[test]
    fn renders_and_validates_apple_ttml_with_translations_and_escaping() {
        let doc = TtmlDocument {
            lang: "en".into(),
            timing: TimingMode::Word,
            title: Some("Rock & Roll".into()),
            artist: Some("Artist <Test>".into()),
            songwriters: vec!["Writer One".into()],
            leading_silence_ms: 160,
            duration_ms: 125_500,
            divs: vec![LyricDiv {
                song_part: "Chorus".into(),
                begin_ms: 9_258,
                end_ms: 11_485,
                lines: vec![LyricLine {
                    key: "L1".into(),
                    agent: "v1".into(),
                    begin_ms: 9_258,
                    end_ms: 11_485,
                    words: vec![
                        TimedWord {
                            text: "Rock".into(),
                            begin_ms: 9_258,
                            end_ms: 10_000,
                        },
                        TimedWord {
                            text: "&".into(),
                            begin_ms: 10_000,
                            end_ms: 10_500,
                        },
                        TimedWord {
                            text: "Roll".into(),
                            begin_ms: 10_500,
                            end_ms: 11_485,
                        },
                    ],
                }],
            }],
            translations: vec![TranslationTrack {
                lang: "es".into(),
                lines: vec!["Rock y Roll".into()],
            }],
            transliterations: vec![TransliterationTrack {
                lang: "en-Latn".into(),
                automatically_created: true,
                lines: vec!["rok en rol".into()],
            }],
        };

        let xml = render_ttml(&doc).unwrap();
        assert!(xml.contains("http://music.apple.com/lyric-ttml-internal"));
        assert!(xml.contains("itunes:songPart=\"Chorus\""));
        assert!(xml.contains("leadingSilence=\"0.160\""));
        assert!(xml.contains("Rock &amp; Roll"));
        assert!(xml.contains("<span begin=\"9.258\" end=\"10.000\">Rock</span> <span begin=\"10.000\" end=\"10.500\">&amp;</span>"));

        let report = validate_ttml(&xml).unwrap();
        assert_eq!(report.timing, TimingMode::Word);
        assert_eq!(report.div_count, 1);
        assert_eq!(report.line_count, 1);
        assert_eq!(report.word_count, 3);
        assert_eq!(report.translation_langs, vec!["es"]);
        assert_eq!(report.transliteration_langs, vec!["en-Latn"]);
        assert!(
            report.warnings.is_empty(),
            "unexpected warnings: {:?}",
            report.warnings
        );
    }

    #[test]
    fn validates_apple_line_and_word_syllable_xbg_variants() {
        let line_ttml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" itunes:timing="Line" xml:lang="ko"><head><metadata><iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal" leadingSilence="0"><translations><translation type="subtitle" xml:lang="en-US"><text for="L1">I kiss your brother</text></translation></translations><songwriters><songwriter>Writer</songwriter></songwriters><transliterations><transliteration automaticallyCreated="true" xml:lang="ko-Latn"><text for="L1">I kiss your brother</text></transliteration></transliterations></iTunesMetadata></metadata></head><body dur="3:09.413"><div begin="3.953" end="19.269" itunes:songPart="Verse"><p begin="3.953" end="7.247" itunes:key="L1">I kiss your brother 그 맘 훔쳐</p></div></body></tt>"#;

        let line_report = validate_ttml(line_ttml).unwrap();
        assert_eq!(line_report.timing, TimingMode::Line);
        assert_eq!(line_report.translation_langs, vec!["en-US"]);
        assert_eq!(line_report.transliteration_langs, vec!["ko-Latn"]);
        assert!(
            line_report.warnings.is_empty(),
            "{:?}",
            line_report.warnings
        );

        let word_ttml = r#"<?xml version='1.0' encoding='utf-8'?><tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" itunes:timing="Word" xml:lang="es"><head><metadata><ttm:agent type="person" xml:id="v1"/><iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal" leadingSilence="0.160"><translations><translation type="subtitle" xml:lang="en-US"><text for="L2">That look tells me everything</text></translation></translations></iTunesMetadata></metadata></head><body dur="2:31.203"><div begin="9.988" end="19.140" itunes:songPart="PreChorus"><p begin="9.988" end="13.897" itunes:key="L2" ttm:agent="v1"><span begin="9.988" end="10.536">Esa</span> <span begin="10.536" end="10.923">mirad</span><span begin="10.923" end="11.369">a</span> <span ttm:role="x-bg"><span begin="12.337" end="12.783">(dice)</span></span></p></div></body></tt>"#;

        let word_report = validate_ttml(word_ttml).unwrap();
        assert_eq!(word_report.timing, TimingMode::Word);
        assert_eq!(word_report.word_count, 4);
        assert!(
            word_report.warnings.is_empty(),
            "{:?}",
            word_report.warnings
        );
    }
}
