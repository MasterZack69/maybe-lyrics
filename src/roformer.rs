use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use indicatif::{ProgressBar, ProgressStyle};
use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider as _};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};

use crate::audio::{ROFORMER_SAMPLE_RATE, StereoAudio};
use crate::error::{LyricsError, Result};
use crate::models::missing_roformer_hint;

/// Default chunk length (8.0 seconds at 44,100 Hz) used by `smank/mel-band-roformer-vocals-onnx`.
pub const DEFAULT_CHUNK_SAMPLES: usize = 352_800;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtExecutionProvider {
    Auto,
    Cpu,
    Cuda,
    OpenVino,
}

#[derive(Debug, Clone)]
pub struct RoformerConfig {
    pub model_path: PathBuf,
    pub dylib_path: Option<PathBuf>,
    pub overlap: usize,
    pub threads: usize,
    pub execution_provider: OrtExecutionProvider,
    pub no_gpu: bool,
    pub show_progress: bool,
}

impl Default for RoformerConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            dylib_path: None,
            overlap: 2,
            threads: default_threads(),
            execution_provider: OrtExecutionProvider::Auto,
            no_gpu: false,
            show_progress: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SeparationResult {
    pub vocals: StereoAudio,
    pub instrumental: Option<StereoAudio>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

fn init_ort_env(dylib_path: Option<&Path>) -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }

    let builder = match dylib_path {
        Some(path) => ort::init_from(path)
            .map_err(|e| LyricsError::Ort(format!("failed loading `{}`: {e}", path.display())))?,
        None => ort::init(),
    };

    let env = builder
        .with_name("maybe-lyrics")
        .build()
        .map_err(|e| LyricsError::Ort(format!("failed initializing ORT environment: {e}")))?;

    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

pub(crate) struct OrtSessionHandle {
    pub session: Session,
    pub active_ep_name: &'static str,
}

pub(crate) fn build_ort_session(
    model_path: &Path,
    model_label: &str,
    dylib_path: Option<&Path>,
    execution_provider: OrtExecutionProvider,
    no_gpu: bool,
    threads: usize,
) -> Result<OrtSessionHandle> {
    let env = init_ort_env(dylib_path)?;

    let mut eps = Vec::new();
    let mut active_ep_name = "CPU";
    let cuda_ep = || {
        ep::CUDA::default()
            .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
            .with_conv_max_workspace(false)
            .build()
    };

    match execution_provider {
        OrtExecutionProvider::Cpu => {}
        OrtExecutionProvider::Cuda => {
            eps.push(cuda_ep().error_on_failure());
            active_ep_name = "CUDA";
        }
        OrtExecutionProvider::OpenVino => {
            eps.push(ep::OpenVINO::default().build().error_on_failure());
            active_ep_name = "OpenVINO";
        }
        OrtExecutionProvider::Auto => {
            if !no_gpu && ep::CUDA::is_available().unwrap_or(false) {
                eps.push(cuda_ep());
                active_ep_name = "CUDA";
            }
        }
    }

    tracing::info!(
        execution_provider = active_ep_name,
        model = model_label,
        "Initializing ONNX Runtime session"
    );

    let mut builder = Session::builder(env)
        .map_err(|e| LyricsError::Ort(format!("failed creating ORT session builder: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| LyricsError::Ort(format!("failed setting optimization level: {e}")))?
        .with_memory_pattern(false)
        .map_err(|e| LyricsError::Ort(format!("failed disabling memory pattern: {e}")))?
        .with_device_allocated_initializers()
        .map_err(|e| LyricsError::Ort(format!("failed configuring device initializers: {e}")))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| LyricsError::Ort(format!("failed setting intra threads: {e}")))?;

    if !eps.is_empty() {
        builder = builder.with_execution_providers(eps).map_err(|e| {
            LyricsError::Ort(format!("failed configuring execution providers: {e}"))
        })?;
    }

    let session = builder.commit_from_file(model_path).map_err(|e| {
        LyricsError::Ort(format!(
            "failed loading {model_label} ONNX model `{}`: {e}",
            model_path.display()
        ))
    })?;

    Ok(OrtSessionHandle {
        session,
        active_ep_name,
    })
}

pub(crate) fn build_ort_run_options(active_ep_name: &str) -> Result<ort::session::RunOptions> {
    let mut run_options = ort::session::RunOptions::new()
        .map_err(|e| LyricsError::Ort(format!("failed creating ORT run options: {e}")))?;
    if active_ep_name == "CUDA" {
        run_options
            .set("memory.enable_memory_arena_shrinkage", "gpu:0")
            .map_err(|e| LyricsError::Ort(format!("failed enabling GPU arena shrinkage: {e}")))?;
    }
    Ok(run_options)
}

/// Separates vocals (and optionally instrumental accompaniment) from 44.1 kHz stereo audio
/// using an end-to-end Mel-Band RoFormer ONNX model.
pub fn separate_vocals(audio: &StereoAudio, config: &RoformerConfig) -> Result<SeparationResult> {
    if audio.sample_rate != ROFORMER_SAMPLE_RATE {
        return Err(LyricsError::AudioDecode(format!(
            "MBRoformer requires {ROFORMER_SAMPLE_RATE} Hz audio, got {} Hz",
            audio.sample_rate
        )));
    }
    if !config.model_path.exists() {
        return Err(LyricsError::MissingModel {
            path: config.model_path.clone(),
            hint: missing_roformer_hint(&config.model_path),
        });
    }
    if audio.is_empty() {
        return Ok(SeparationResult {
            vocals: audio.clone(),
            instrumental: None,
        });
    }

    let OrtSessionHandle {
        mut session,
        active_ep_name,
    } = build_ort_session(
        &config.model_path,
        "MBRoformer",
        config.dylib_path.as_deref(),
        config.execution_provider,
        config.no_gpu,
        config.threads,
    )?;

    let (input_name, chunk_samples) = inspect_input_contract(&session)?;
    let (output_name, has_instrumental) = inspect_output_contract(&session, chunk_samples)?;

    tracing::info!(
        input = %input_name,
        output = %output_name,
        chunk_samples,
        has_instrumental,
        overlap = config.overlap,
        "Loaded MBRoformer ONNX model"
    );

    let total_chunks = count_chunks(audio.len(), chunk_samples, config.overlap.max(1));
    let progress = if config.show_progress {
        let pb = ProgressBar::new(total_chunks as u64);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.green} [MBRoformer] [{elapsed_precise}] [{bar:32.cyan/blue}] {pos}/{len} chunks ({eta})",
            )
            .expect("valid progress template")
            .progress_chars("#>-"),
        );
        Some(pb)
    } else {
        None
    };

    let run_options = build_ort_run_options(active_ep_name)?;

    let (vocals_ch, inst_ch) = separate_with_chunk_fn(
        audio,
        chunk_samples,
        config.overlap.max(1),
        has_instrumental,
        |left_chunk, right_chunk| {
            let mut mix_planar = Vec::with_capacity(2 * chunk_samples);
            mix_planar.extend_from_slice(left_chunk);
            mix_planar.extend_from_slice(right_chunk);

            let input_tensor = Tensor::from_array(([1usize, 2, chunk_samples], mix_planar))
                .map_err(|e| LyricsError::Ort(format!("failed creating input tensor: {e}")))?;

            let outputs = session
                .run_with_options(
                    ort::inputs![input_name.as_str() => input_tensor],
                    &run_options,
                )
                .map_err(|e| {
                    let msg = e.to_string();
                    if active_ep_name == "CUDA"
                        && (msg.contains("BFCArena") || msg.contains("Failed to allocate memory"))
                    {
                        LyricsError::Ort(format!(
                            "MBRoformer inference failed (GPU out of memory): {msg}. \
                             On 6-8 GiB GPUs, convert `melband_roformer_vocals.onnx` to FP16 \
                             (`melband_roformer_vocals_fp16.onnx`) via `scripts/convert_roformer_fp16.py` \
                             or pass `--no-gpu`."
                        ))
                    } else {
                        LyricsError::Ort(format!("MBRoformer inference failed: {msg}"))
                    }
                })?;

            let (shape, data) = outputs[output_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| LyricsError::Ort(format!("failed extracting output tensor: {e}")))?;

            if let Some(pb) = &progress {
                pb.inc(1);
            }

            extract_stems_from_tensor(shape, data, chunk_samples)
        },
    )?;

    if let Some(pb) = progress {
        pb.finish_with_message("vocal separation complete");
    }

    let vocals = StereoAudio::new(
        vocals_ch[0].clone(),
        vocals_ch[1].clone(),
        ROFORMER_SAMPLE_RATE,
    )?;
    let instrumental = match inst_ch {
        Some([inst_l, inst_r]) => Some(StereoAudio::new(inst_l, inst_r, ROFORMER_SAMPLE_RATE)?),
        None => None,
    };

    Ok(SeparationResult {
        vocals,
        instrumental,
    })
}

fn inspect_input_contract(session: &Session) -> Result<(String, usize)> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| LyricsError::ModelSchema("ONNX model has no inputs".into()))?;

    let ValueType::Tensor { shape, .. } = input.dtype() else {
        return Err(LyricsError::ModelSchema(format!(
            "expected tensor input for `{}`, found non-tensor type",
            input.name()
        )));
    };

    if shape.len() != 3 {
        return Err(LyricsError::ModelSchema(format!(
            "expected 3D waveform tensor `[batch, 2, samples]` for input `{}`, got rank {} ({shape:?}). \
             Use an end-to-end Mel-Band RoFormer ONNX export such as `smank/mel-band-roformer-vocals-onnx`.",
            input.name(),
            shape.len()
        )));
    }

    if shape[1] > 0 && shape[1] != 2 {
        return Err(LyricsError::ModelSchema(format!(
            "expected stereo (2 channels) on axis 1 for input `{}`, got {}",
            input.name(),
            shape[1]
        )));
    }

    let chunk_samples = if shape[2] > 0 {
        shape[2] as usize
    } else {
        DEFAULT_CHUNK_SAMPLES
    };

    Ok((input.name().to_string(), chunk_samples))
}

fn inspect_output_contract(session: &Session, expected_samples: usize) -> Result<(String, bool)> {
    let output = session
        .outputs()
        .first()
        .ok_or_else(|| LyricsError::ModelSchema("ONNX model has no outputs".into()))?;

    let ValueType::Tensor { shape, .. } = output.dtype() else {
        return Err(LyricsError::ModelSchema(format!(
            "expected tensor output for `{}`, found non-tensor type",
            output.name()
        )));
    };

    let has_instrumental = match shape.len() {
        4 => {
            if shape[2] > 0 && shape[2] != 2 {
                return Err(LyricsError::ModelSchema(format!(
                    "expected 2 stereo channels on axis 2 of output `{}`, got {}",
                    output.name(),
                    shape[2]
                )));
            }
            if shape[3] > 0 && shape[3] as usize != expected_samples {
                return Err(LyricsError::ModelSchema(format!(
                    "output `{}` chunk length {} does not match input chunk length {expected_samples}",
                    output.name(),
                    shape[3]
                )));
            }
            shape[1] < 0 || shape[1] >= 2
        }
        3 => {
            if shape[1] > 0 && shape[1] != 2 {
                return Err(LyricsError::ModelSchema(format!(
                    "expected 2 stereo channels on axis 1 of output `{}`, got {}",
                    output.name(),
                    shape[1]
                )));
            }
            false
        }
        rank => {
            return Err(LyricsError::ModelSchema(format!(
                "expected 3D `[1, 2, N]` or 4D `[1, S, 2, N]` output tensor for `{}`, got rank {rank} ({shape:?})",
                output.name()
            )));
        }
    };

    Ok((output.name().to_string(), has_instrumental))
}

pub type StereoPair = [Vec<f32>; 2];
pub type SeparatedStems = (StereoPair, Option<StereoPair>);

fn extract_stems_from_tensor(
    shape: &[i64],
    data: &[f32],
    chunk_samples: usize,
) -> Result<SeparatedStems> {
    let stride_ch = chunk_samples;
    let stride_src = 2 * chunk_samples;

    match shape.len() {
        4 => {
            let n_sources = shape[1].max(0) as usize;
            if n_sources == 0 || data.len() < stride_src {
                return Err(LyricsError::ModelSchema(format!(
                    "unexpected output buffer length {} for shape {shape:?}",
                    data.len()
                )));
            }
            let voc_l = data[0..stride_ch].to_vec();
            let voc_r = data[stride_ch..stride_src].to_vec();

            let inst = if n_sources >= 2 && data.len() >= 2 * stride_src {
                let inst_l = data[stride_src..stride_src + stride_ch].to_vec();
                let inst_r = data[stride_src + stride_ch..2 * stride_src].to_vec();
                Some([inst_l, inst_r])
            } else {
                None
            };
            Ok(([voc_l, voc_r], inst))
        }
        3 => {
            if data.len() < stride_src {
                return Err(LyricsError::ModelSchema(format!(
                    "unexpected output buffer length {} for shape {shape:?}",
                    data.len()
                )));
            }
            let voc_l = data[0..stride_ch].to_vec();
            let voc_r = data[stride_ch..stride_src].to_vec();
            Ok(([voc_l, voc_r], None))
        }
        rank => Err(LyricsError::ModelSchema(format!(
            "unsupported output rank {rank}"
        ))),
    }
}

fn compute_chunk_starts(total_len: usize, chunk_size: usize, overlap: usize) -> Vec<usize> {
    if total_len == 0 {
        return Vec::new();
    }
    if total_len <= chunk_size {
        return vec![0];
    }

    let overlap = overlap.max(1);
    let step = (chunk_size / overlap).max(1);
    let mut starts = Vec::new();
    let mut pos = 0usize;

    while pos + chunk_size < total_len {
        starts.push(pos);
        pos += step;
    }

    let final_start = total_len - chunk_size;
    if starts.last().copied() != Some(final_start) {
        starts.push(final_start);
    }

    starts
}

fn count_chunks(total_len: usize, chunk_size: usize, overlap: usize) -> usize {
    compute_chunk_starts(total_len, chunk_size, overlap).len()
}

fn build_chunk_weights(
    chunk_size: usize,
    overlap: usize,
    is_first: bool,
    is_last: bool,
) -> Vec<f32> {
    if overlap <= 1 {
        return vec![1.0; chunk_size];
    }

    let fade = (chunk_size / overlap).max(1).min(chunk_size / 2);
    let mut weights = vec![1.0f32; chunk_size];

    if !is_first {
        for (i, w) in weights.iter_mut().enumerate().take(fade) {
            *w = ((i + 1) as f32) / (fade as f32);
        }
    }

    if !is_last {
        for i in 0..fade {
            let idx = chunk_size - 1 - i;
            weights[idx] = weights[idx].min(((i + 1) as f32) / (fade as f32));
        }
    }

    weights
}

/// Runs sliding-window overlap-add separation with normalized linear boundary ramps.
pub fn separate_with_chunk_fn<F>(
    audio: &StereoAudio,
    chunk_size: usize,
    overlap: usize,
    track_instrumental: bool,
    mut run_chunk: F,
) -> Result<SeparatedStems>
where
    F: FnMut(&[f32], &[f32]) -> Result<SeparatedStems>,
{
    let total_len = audio.len();
    if total_len == 0 {
        return Ok((
            [Vec::new(), Vec::new()],
            track_instrumental.then(|| [Vec::new(), Vec::new()]),
        ));
    }
    if chunk_size == 0 {
        return Err(LyricsError::InvalidArgument(
            "chunk_size must be greater than zero".into(),
        ));
    }

    let starts = compute_chunk_starts(total_len, chunk_size, overlap);
    let mut voc_acc = [vec![0.0f32; total_len], vec![0.0f32; total_len]];
    let mut inst_acc =
        track_instrumental.then(|| [vec![0.0f32; total_len], vec![0.0f32; total_len]]);
    let mut weight_acc = vec![0.0f32; total_len];

    let mut chunk_l = vec![0.0f32; chunk_size];
    let mut chunk_r = vec![0.0f32; chunk_size];

    let n_chunks = starts.len();
    for (idx, &start) in starts.iter().enumerate() {
        let valid_len = (total_len - start).min(chunk_size);
        chunk_l.fill(0.0);
        chunk_r.fill(0.0);
        chunk_l[..valid_len].copy_from_slice(&audio.left[start..start + valid_len]);
        chunk_r[..valid_len].copy_from_slice(&audio.right[start..start + valid_len]);

        let (voc_chunk, inst_chunk) = run_chunk(&chunk_l, &chunk_r)?;
        if voc_chunk[0].len() != chunk_size || voc_chunk[1].len() != chunk_size {
            return Err(LyricsError::ModelSchema(format!(
                "model returned chunk length ({}, {}), expected {chunk_size}",
                voc_chunk[0].len(),
                voc_chunk[1].len()
            )));
        }

        let weights = build_chunk_weights(chunk_size, overlap, idx == 0, idx + 1 == n_chunks);
        for i in 0..valid_len {
            let t = start + i;
            let w = weights[i];
            voc_acc[0][t] += voc_chunk[0][i] * w;
            voc_acc[1][t] += voc_chunk[1][i] * w;
            weight_acc[t] += w;
        }

        if let (Some(dst), Some(src)) = (inst_acc.as_mut(), inst_chunk.as_ref()) {
            for i in 0..valid_len {
                let t = start + i;
                let w = weights[i];
                dst[0][t] += src[0][i] * w;
                dst[1][t] += src[1][i] * w;
            }
        }
    }

    for i in 0..total_len {
        let w = weight_acc[i];
        if w > 0.0 {
            voc_acc[0][i] /= w;
            voc_acc[1][i] /= w;
            if let Some(dst) = inst_acc.as_mut() {
                dst[0][i] /= w;
                dst[1][i] /= w;
            }
        }
    }

    Ok((voc_acc, inst_acc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_add_reconstructs_identity_across_overlaps() {
        for len in [120usize, 1000, 1001, 2750] {
            let left: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.07).sin()).collect();
            let right: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.11).cos()).collect();
            let audio =
                StereoAudio::new(left.clone(), right.clone(), ROFORMER_SAMPLE_RATE).unwrap();

            for overlap in [1usize, 2, 4] {
                let (voc, inst) = separate_with_chunk_fn(&audio, 1000, overlap, true, |l, r| {
                    let voc = [
                        l.iter().map(|x| x * 0.6).collect(),
                        r.iter().map(|x| x * 0.6).collect(),
                    ];
                    let inst = [
                        l.iter().map(|x| x * 0.4).collect(),
                        r.iter().map(|x| x * 0.4).collect(),
                    ];
                    Ok((voc, Some(inst)))
                })
                .unwrap();

                let inst = inst.unwrap();
                for i in 0..len {
                    assert!(
                        (voc[0][i] - left[i] * 0.6).abs() < 1e-5,
                        "len={len} overlap={overlap} idx={i}"
                    );
                    assert!(
                        (inst[1][i] - right[i] * 0.4).abs() < 1e-5,
                        "len={len} overlap={overlap} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn ort_environment_loads_configured_dylib() {
        if let Some(dylib) = std::env::var_os("ORT_DYLIB_PATH") {
            assert!(!dylib.is_empty());
            let env = init_ort_env(None).expect("ORT dylib should initialize cleanly");
            assert!(env.devices().count() >= 1);
        }
    }
}
