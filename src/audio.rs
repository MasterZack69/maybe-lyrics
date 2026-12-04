use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::Command;

use hound::{SampleFormat, WavSpec, WavWriter};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{LyricsError, Result};

/// Target sample rate required by Mel-Band RoFormer models.
pub const ROFORMER_SAMPLE_RATE: u32 = 44_100;

/// Target sample rate required by OpenAI Whisper (`whisper.cpp`).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Planar stereo floating-point audio buffer normalized to roughly `[-1.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct StereoAudio {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub sample_rate: u32,
}

impl StereoAudio {
    /// Constructs a new [`StereoAudio`] buffer after validating channel lengths and sample rate.
    pub fn new(left: Vec<f32>, right: Vec<f32>, sample_rate: u32) -> Result<Self> {
        if left.len() != right.len() {
            return Err(LyricsError::AudioDecode(format!(
                "stereo channel length mismatch: left={} vs right={}",
                left.len(),
                right.len()
            )));
        }
        if sample_rate == 0 {
            return Err(LyricsError::AudioDecode(
                "sample rate must be greater than zero".into(),
            ));
        }
        Ok(Self {
            left,
            right,
            sample_rate,
        })
    }

    /// Number of stereo sample frames.
    pub fn len(&self) -> usize {
        self.left.len()
    }

    /// Returns true if the audio buffer has zero frames.
    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }

    /// Total duration in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        ((self.left.len() as f64) * 1000.0 / (self.sample_rate as f64)).round() as u64
    }

    /// Downmixes stereo audio into a mono buffer (`0.5 * (L + R)`).
    pub fn to_mono(&self) -> Vec<f32> {
        self.left
            .iter()
            .zip(self.right.iter())
            .map(|(l, r)| 0.5 * (*l + *r))
            .collect()
    }
}

/// Decodes an audio file into a planar [`StereoAudio`] buffer.
///
/// Uses pure-Rust `symphonia` first and falls back to `ffmpeg` CLI if `symphonia` cannot probe
/// or decode the container/codec (e.g., Opus in WebM/OGG).
pub fn decode_audio(path: &Path) -> Result<StereoAudio> {
    if !path.exists() {
        return Err(LyricsError::AudioDecode(format!(
            "audio file does not exist: {}",
            path.display()
        )));
    }

    match decode_with_symphonia(path) {
        Ok(audio) if !audio.is_empty() => Ok(audio),
        Ok(_) => fallback_ffmpeg_decode(path),
        Err(symphonia_err) => {
            tracing::debug!(
                path = %path.display(),
                error = %symphonia_err,
                "Symphonia decoding failed, attempting ffmpeg fallback"
            );
            fallback_ffmpeg_decode(path).map_err(|ffmpeg_err| {
                LyricsError::AudioDecode(format!(
                    "failed to decode `{}` via symphonia ({symphonia_err}) and ffmpeg ({ffmpeg_err})",
                    path.display()
                ))
            })
        }
    }
}

fn decode_with_symphonia(path: &Path) -> Result<StereoAudio> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| LyricsError::AudioDecode(format!("symphonia probe failed: {e}")))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| LyricsError::AudioDecode("no supported audio tracks found".into()))?;

    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| LyricsError::AudioDecode(format!("symphonia codec init failed: {e}")))?;

    let mut left = Vec::new();
    let mut right = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                return Err(LyricsError::AudioDecode(
                    "stream reset encountered during decoding".into(),
                ));
            }
            Err(err) => {
                return Err(LyricsError::AudioDecode(format!(
                    "failed reading audio packet: {err}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                if sample_rate.is_none() {
                    sample_rate = Some(decoded.spec().rate);
                }
                append_audio_buffer(&decoded, &mut left, &mut right)?;
            }
            Err(SymphoniaError::DecodeError(msg)) => {
                tracing::warn!("skipping corrupt audio frame: {msg}");
            }
            Err(SymphoniaError::IoError(_)) => break,
            Err(err) => {
                return Err(LyricsError::AudioDecode(format!(
                    "audio frame decode error: {err}"
                )));
            }
        }
    }

    let sample_rate = sample_rate.ok_or_else(|| {
        LyricsError::AudioDecode("could not determine sample rate of audio stream".into())
    })?;

    StereoAudio::new(left, right, sample_rate)
}

fn append_audio_buffer(
    buf: &AudioBufferRef<'_>,
    left: &mut Vec<f32>,
    right: &mut Vec<f32>,
) -> Result<()> {
    let channels = buf.spec().channels.count();
    if channels == 0 {
        return Err(LyricsError::AudioDecode(
            "decoded audio frame has zero channels".into(),
        ));
    }

    let mut f32_buf = buf.make_equivalent::<f32>();
    buf.convert(&mut f32_buf);

    let ch0 = f32_buf.chan(0);
    left.extend_from_slice(ch0);
    if channels == 1 {
        right.extend_from_slice(ch0);
    } else {
        right.extend_from_slice(f32_buf.chan(1));
    }

    Ok(())
}

fn fallback_ffmpeg_decode(path: &Path) -> Result<StereoAudio> {
    let mut child = Command::new("ffmpeg")
        .arg("-v")
        .arg("error")
        .arg("-nostdin")
        .arg("-i")
        .arg(path)
        .arg("-vn")
        .arg("-sn")
        .arg("-dn")
        .arg("-ac")
        .arg("2")
        .arg("-ar")
        .arg(ROFORMER_SAMPLE_RATE.to_string())
        .arg("-f")
        .arg("f32le")
        .arg("pipe:1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| LyricsError::AudioDecode(format!("failed to invoke ffmpeg: {e}")))?;

    let mut raw = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_to_end(&mut raw)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(LyricsError::AudioDecode(format!(
            "ffmpeg exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    if raw.len() % 8 != 0 {
        return Err(LyricsError::AudioDecode(
            "ffmpeg produced non-aligned stereo f32le stream".into(),
        ));
    }

    let frames = raw.len() / 8;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);

    for chunk in raw.as_chunks::<8>().0 {
        let l = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let r = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        left.push(l);
        right.push(r);
    }

    StereoAudio::new(left, right, ROFORMER_SAMPLE_RATE)
}

/// Resamples a [`StereoAudio`] buffer to `target_sr` using phase-compensated Sinc interpolation.
pub fn resample_stereo(audio: &StereoAudio, target_sr: u32) -> Result<StereoAudio> {
    if audio.sample_rate == target_sr || audio.is_empty() {
        return Ok(StereoAudio {
            left: audio.left.clone(),
            right: audio.right.clone(),
            sample_rate: target_sr,
        });
    }

    let channels = resample_channels(&[&audio.left, &audio.right], audio.sample_rate, target_sr)?;
    let mut iter = channels.into_iter();
    let left = iter.next().unwrap_or_default();
    let right = iter.next().unwrap_or_default();
    StereoAudio::new(left, right, target_sr)
}

/// Resamples a mono floating-point audio slice to `target_sr` using phase-compensated Sinc interpolation.
pub fn resample_mono(samples: &[f32], src_sr: u32, target_sr: u32) -> Result<Vec<f32>> {
    if src_sr == target_sr || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let mut channels = resample_channels(&[samples], src_sr, target_sr)?;
    Ok(channels.pop().unwrap_or_default())
}

fn resample_channels(channels: &[&[f32]], src_sr: u32, target_sr: u32) -> Result<Vec<Vec<f32>>> {
    if channels.is_empty() {
        return Ok(Vec::new());
    }
    let n_channels = channels.len();
    let input_len = channels[0].len();
    if input_len == 0 {
        return Ok(vec![Vec::new(); n_channels]);
    }

    let chunk_size = 1024usize;
    let ratio = (target_sr as f64) / (src_sr as f64);
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };

    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.1, params, chunk_size, n_channels)
        .map_err(|e| LyricsError::AudioResample(format!("resampler init failed: {e}")))?;

    let expected_len = ((input_len as f64) * ratio).round() as usize;
    let mut out_channels = vec![Vec::with_capacity(expected_len + chunk_size); n_channels];

    let mut offset = 0usize;
    while offset + chunk_size <= input_len {
        let slices: Vec<&[f32]> = channels
            .iter()
            .map(|ch| &ch[offset..offset + chunk_size])
            .collect();
        let resampled = resampler
            .process(&slices, None)
            .map_err(|e| LyricsError::AudioResample(format!("resampling error: {e}")))?;
        for (dst, src) in out_channels.iter_mut().zip(resampled) {
            dst.extend_from_slice(&src);
        }
        offset += chunk_size;
    }

    if offset < input_len {
        let slices: Vec<&[f32]> = channels.iter().map(|ch| &ch[offset..]).collect();
        let resampled = resampler
            .process_partial(Some(&slices), None)
            .map_err(|e| LyricsError::AudioResample(format!("partial resample error: {e}")))?;
        for (dst, src) in out_channels.iter_mut().zip(resampled) {
            dst.extend_from_slice(&src);
        }
    }

    // Flush any remaining buffered samples so output matches expected length.
    while out_channels[0].len() < expected_len {
        let flushed = resampler
            .process_partial::<&[f32]>(None, None)
            .map_err(|e| LyricsError::AudioResample(format!("flush resample error: {e}")))?;
        if flushed[0].is_empty() {
            break;
        }
        for (dst, src) in out_channels.iter_mut().zip(flushed) {
            dst.extend_from_slice(&src);
        }
    }

    for ch in &mut out_channels {
        if ch.len() > expected_len {
            ch.truncate(expected_len);
        } else if ch.len() < expected_len {
            ch.resize(expected_len, 0.0);
        }
    }

    Ok(out_channels)
}

/// Writes a [`StereoAudio`] buffer to a 32-bit floating-point WAV file (lossless normalized stems)
/// or 16-bit PCM WAV depending on `pcm16`.
pub fn write_wav_stereo(path: &Path, audio: &StereoAudio, pcm16: bool) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let spec = if pcm16 {
        WavSpec {
            channels: 2,
            sample_rate: audio.sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        }
    } else {
        WavSpec {
            channels: 2,
            sample_rate: audio.sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        }
    };

    let mut writer = WavWriter::create(path, spec)?;
    for (&l, &r) in audio.left.iter().zip(audio.right.iter()) {
        if pcm16 {
            let l_i16 = (l.clamp(-1.0, 1.0) * (i16::MAX as f32)).round() as i16;
            let r_i16 = (r.clamp(-1.0, 1.0) * (i16::MAX as f32)).round() as i16;
            writer.write_sample(l_i16)?;
            writer.write_sample(r_i16)?;
        } else {
            writer.write_sample(l)?;
            writer.write_sample(r)?;
        }
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn stereo_to_mono_averages_channels() {
        let stereo = StereoAudio::new(vec![1.0, -0.5, 0.25], vec![0.0, 0.5, 0.75], 44_100).unwrap();
        let mono = stereo.to_mono();
        assert_eq!(mono, vec![0.5, 0.0, 0.5]);
    }

    #[test]
    fn resample_preserves_duration_and_frequency() {
        let src_sr = 44_100u32;
        let dst_sr = 16_000u32;
        let duration_sec = 1.5f32;
        let n_samples = (src_sr as f32 * duration_sec) as usize;
        let freq = 440.0f32;

        let sine: Vec<f32> = (0..n_samples)
            .map(|i| (2.0 * PI * freq * (i as f32) / (src_sr as f32)).sin())
            .collect();

        let out = resample_mono(&sine, src_sr, dst_sr).unwrap();
        let expected_len =
            ((n_samples as f64) * (dst_sr as f64) / (src_sr as f64)).round() as usize;
        assert_eq!(out.len(), expected_len);

        // Verify middle and late regions closely track 440 Hz at 16 kHz (within < 1 sample / 0.1 ms).
        let mut max_err = 0.0f32;
        for (i, &sample) in out.iter().enumerate().take(expected_len - 200).skip(200) {
            let expected = (2.0 * PI * freq * (i as f32) / (dst_sr as f32)).sin();
            max_err = max_err.max((sample - expected).abs());
        }
        assert!(
            max_err < 0.18,
            "phase-compensated resampled sine max error too high: {max_err}"
        );
    }

    #[test]
    fn wav_roundtrip_via_symphonia() {
        let tmp = std::env::temp_dir().join("maybe_lyrics_audio_test.wav");
        let audio = StereoAudio::new(
            vec![0.25, -0.5, 0.75, 0.0],
            vec![-0.25, 0.5, -0.75, 0.125],
            44_100,
        )
        .unwrap();

        write_wav_stereo(&tmp, &audio, false).unwrap();
        let decoded = decode_audio(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.len(), 4);
        for i in 0..4 {
            assert!((decoded.left[i] - audio.left[i]).abs() < 1e-5);
            assert!((decoded.right[i] - audio.right[i]).abs() < 1e-5);
        }
    }
}
