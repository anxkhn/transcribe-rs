//! Whisper speech recognition engine implementation.
//!
//! This module provides a Whisper-based transcription engine that uses
//! OpenAI's Whisper model for speech-to-text conversion.
//!
//! Automatic backend selection for best performance:
//! - Apple Silicon: CoreML encoder on ANE together with Metal for ggml ops such as the decoder
//! - Intel Macs with a Metal GPU: Metal
//! - Fallback: CPU
//!
//! Build requirements for the Apple Silicon fast path:
//! - whisper-rs compiled with features: ["coreml", "metal"]
//!
//! # Examples
//!
//! ## Basic Usage (CoreML Enabled by Default)
//!
//! ```rust,no_run
//! use transcribe_rs::{TranscriptionEngine, engines::whisper::WhisperEngine};
//! use std::path::PathBuf;
//!
//! let mut engine = WhisperEngine::new();
//! engine.load_model(&PathBuf::from("models/whisper-medium-q4_1.bin"))?;
//!
//! let result = engine.transcribe_file(&PathBuf::from("audio.wav"), None)?;
//! println!("Transcription: {}", result.text);
//!
//! if let Some(segments) = result.segments {
//!     for segment in segments {
//!         println!("[{:.2}s - {:.2}s]: {}", segment.start, segment.end, segment.text);
//!     }
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## CoreML with Flash Attention
//!
//! ```rust,no_run
//! use transcribe_rs::{TranscriptionEngine, engines::whisper::{WhisperEngine, WhisperModelParams}};
//! use std::path::PathBuf;
//!
//! let mut engine = WhisperEngine::new();
//!
//! // Load model with CoreML and flash attention for better performance
//! let params = WhisperModelParams::with_flash_attention();
//! engine.load_model_with_params(&PathBuf::from("models/whisper-medium-q4_1.bin"), params)?;
//!
//! let result = engine.transcribe_file(&PathBuf::from("audio.wav"), None)?;
//! println!("Transcription with CoreML + Flash Attention: {}", result.text);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## CPU-Only Mode (if needed)
//!
//! ```rust,no_run
//! use transcribe_rs::{TranscriptionEngine, engines::whisper::{WhisperEngine, WhisperModelParams}};
//! use std::path::PathBuf;
//!
//! let mut engine = WhisperEngine::new();
//!
//! // Force CPU-only mode (disable CoreML)
//! let params = WhisperModelParams::new().cpu_only();
//! engine.load_model_with_params(&PathBuf::from("models/whisper-medium-q4_1.bin"), params)?;
//!
//! let result = engine.transcribe_file(&PathBuf::from("audio.wav"), None)?;
//! println!("Transcription (CPU only): {}", result.text);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## With Custom Parameters
//!
//! ```rust,no_run
//! use transcribe_rs::{TranscriptionEngine, engines::whisper::{WhisperEngine, WhisperInferenceParams}};
//! use std::path::PathBuf;
//!
//! let mut engine = WhisperEngine::new();
//! engine.load_model(&PathBuf::from("models/whisper-medium-q4_1.bin"))?;
//!
//! let params = WhisperInferenceParams {
//!     language: Some("en".to_string()),
//!     translate: false,  // Set to true to translate to English (requires multilingual model)
//!     print_timestamps: true,
//!     suppress_blank: true,
//!     no_speech_thold: 0.6,
//!     initial_prompt: Some("This is a conversation about technology and AI.".to_string()),
//!     ..Default::default()
//! };
//!
//! let result = engine.transcribe_file(&PathBuf::from("audio.wav"), Some(params))?;
//! println!("Transcription: {}", result.text);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//! Runtime rule on Apple Silicon when both are compiled in:
//! - Simply enable GPU in WhisperContextParameters. CoreML will accelerate the encoder on ANE,
//!   and ggml ops such as the decoder will use Metal on the GPU.

use crate::{TranscriptionEngine, TranscriptionResult, TranscriptionSegment};
use std::path::{Path, PathBuf};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[cfg(target_os = "macos")]
fn is_apple_silicon() -> bool {
    use std::process::Command;

    // Primary source: hw.optional.arm64
    if let Ok(out) = Command::new("sysctl").arg("-n").arg("hw.optional.arm64").output() {
        if String::from_utf8_lossy(&out.stdout).trim() == "1" {
            return true;
        } else {
            return false;
        }
    }

    // Fallback: uname -m
    if let Ok(out) = Command::new("uname").arg("-m").output() {
        return String::from_utf8_lossy(&out.stdout).trim() == "arm64";
    }

    log::warn!("Failed to detect CPU architecture. Assuming Intel.");
    false
}

#[cfg(target_os = "macos")]
fn has_metal_gpu() -> bool {
    use std::process::Command;

    // Try to query Metal support. If this fails, assume Metal exists on modern macOS.
    match Command::new("system_profiler").arg("SPDisplaysDataType").output() {
        Ok(out) => {
            let s = String::from_utf8_lossy(&out.stdout);
            s.contains("Metal") || s.contains("Metal: Supported")
        }
        Err(_) => {
            log::warn!("Could not run system_profiler. Assuming Metal available.");
            true
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn is_apple_silicon() -> bool { false }
#[cfg(not(target_os = "macos"))]
fn has_metal_gpu() -> bool { false }

/// Parameters for configuring Whisper model loading.
#[derive(Debug, Clone)]
pub struct WhisperModelParams {
    /// Enable GPU backends when available.
    pub use_gpu: bool,
    /// GPU device index when applicable.
    pub gpu_device: i32,
    /// Flash attention toggle. Only enable if your build and backend support it reliably.
    pub flash_attn: bool,
}

impl WhisperModelParams {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn gpu_device(mut self, device: i32) -> Self {
        self.gpu_device = device;
        self
    }

    pub fn flash_attn(mut self, enabled: bool) -> Self {
        self.flash_attn = enabled;
        self
    }

    pub fn cpu_only(mut self) -> Self {
        self.use_gpu = false;
        self
    }
}

impl Default for WhisperModelParams {
    fn default() -> Self {
        Self {
            use_gpu: true,
            gpu_device: 0,
            flash_attn: true,
        }
    }
}

/// Parameters for configuring Whisper inference behavior.
#[derive(Debug, Clone)]
pub struct WhisperInferenceParams {
    pub language: Option<String>,
    pub translate: bool,
    pub print_special: bool,
    pub print_progress: bool,
    pub print_realtime: bool,
    pub print_timestamps: bool,
    pub suppress_blank: bool,
    pub suppress_non_speech_tokens: bool,
    pub no_speech_thold: f32,

    /// Initial prompt to provide context to the model.
    /// This can be used to improve transcription accuracy by providing
    /// context, vocabulary hints, or style guidance to the model.
    /// Limited to 224 tokens maximum.
    pub initial_prompt: Option<String>,
}

impl Default for WhisperInferenceParams {
    fn default() -> Self {
        Self {
            language: None,
            translate: false,
            print_special: false,
            print_progress: false,
            print_realtime: false,
            print_timestamps: false,
            suppress_blank: true,
            suppress_non_speech_tokens: true,
            no_speech_thold: 0.2,
            initial_prompt: None,
        }
    }
}

/// Whisper speech recognition engine using OpenAI's Whisper model.
pub struct WhisperEngine {
    loaded_model_path: Option<PathBuf>,
    state: Option<whisper_rs::WhisperState>,
    context: Option<whisper_rs::WhisperContext>,
}

impl Default for WhisperEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperEngine {
    pub fn new() -> Self {
        Self {
            loaded_model_path: None,
            state: None,
            context: None,
        }
    }
}

impl Drop for WhisperEngine {
    fn drop(&mut self) {
        self.unload_model();
    }
}

impl TranscriptionEngine for WhisperEngine {
    type InferenceParams = WhisperInferenceParams;
    type ModelParams = WhisperModelParams;

    fn load_model_with_params(
        &mut self,
        model_path: &Path,
        params: Self::ModelParams,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut context_params = WhisperContextParameters::new();

        // Default device index
        context_params.gpu_device(params.gpu_device);

        // Backend selection policy:
        // - On Apple Silicon, if GPU is enabled and both CoreML and Metal were compiled in,
        //   whisper.cpp will use CoreML for the encoder on ANE and Metal for ggml ops such as the decoder.
        // - On Intel macOS with a Metal-capable GPU, enable GPU to use Metal.
        // - Otherwise, fall back to CPU.
        #[cfg(target_os = "macos")]
        {
            if params.use_gpu {
                if is_apple_silicon() {
                    context_params.use_gpu(true);
                    context_params.flash_attn(params.flash_attn);  
                    log::info!(
                        "Apple Silicon: enabling hybrid mode (CoreML encoder + Metal decoder). Flash attention: {}",
                        params.flash_attn
                    );
                } else if has_metal_gpu() {
                    context_params.use_gpu(true);
                    // Safer to keep flash attention off on generic Metal, unless you have tested it.
                    context_params.flash_attn(false);
                    log::info!("Intel macOS: using Metal.");
                } else {
                    context_params.use_gpu(false);
                    context_params.flash_attn(false);
                    log::warn!("No Metal GPU detected. Using CPU.");
                }
            } else {
                context_params.use_gpu(false);
                context_params.flash_attn(false);
                log::info!("GPU disabled by configuration. Using CPU.");
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            // Non macOS targets typically use CPU in whisper-rs today.
            context_params.use_gpu(false);
            context_params.flash_attn(false);
            log::info!("Non macOS target. Using CPU.");
        }

        let model_path_str = model_path
            .to_str()
            .ok_or("Model path contains non UTF-8 characters")?;

        let context = WhisperContext::new_with_params(model_path_str, context_params)?;
        let state = context.create_state()?;

        self.context = Some(context);
        self.state = Some(state);
        self.loaded_model_path = Some(model_path.to_path_buf());
        Ok(())
    }

    fn unload_model(&mut self) {
        self.loaded_model_path = None;
        self.state = None;
        self.context = None;
    }

    fn transcribe_samples(
        &mut self,
        samples: Vec<f32>,
        params: Option<Self::InferenceParams>,
    ) -> Result<TranscriptionResult, Box<dyn std::error::Error>> {
        let state = self
            .state
            .as_mut()
            .ok_or("Model not loaded. Call load_model() first.")?;

        let whisper_params = params.unwrap_or_default();

        // Pick a good number of CPU threads to overlap host work with GPU/ANE work when applicable.
        let n_threads: i32 = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
            .max(1);

        let mut full_params = FullParams::new(SamplingStrategy::BeamSearch {
            beam_size: 3,
            patience: -1.0,
        });

        // General knobs
        full_params.set_n_threads(n_threads);
        full_params.set_language(whisper_params.language.as_deref());
        full_params.set_translate(whisper_params.translate);
        full_params.set_print_special(whisper_params.print_special);
        full_params.set_print_progress(whisper_params.print_progress);
        full_params.set_print_realtime(whisper_params.print_realtime);
        full_params.set_print_timestamps(whisper_params.print_timestamps);
        full_params.set_suppress_blank(whisper_params.suppress_blank);
        full_params.set_suppress_nst(whisper_params.suppress_non_speech_tokens);
        full_params.set_no_speech_thold(whisper_params.no_speech_thold);
        
        if let Some(ref prompt) = whisper_params.initial_prompt {
            full_params.set_initial_prompt(prompt);
        }

        // For lower latency at some quality cost, consider Greedy:
        // let mut full_params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        state.full(full_params, &samples)?;

        let num_segments = state.full_n_segments();
        let mut segments = Vec::with_capacity(num_segments as usize);
        let mut full_text = String::new();

        for i in 0..num_segments {
            let segment = state.get_segment(i).ok_or("Failed to get segment")?;

            let segment_text = segment.to_str().unwrap_or("").to_string();
            let segment_start = segment.start_timestamp() as f32 / 100.0;
            let segment_end = segment.end_timestamp() as f32 / 100.0;

            segments.push(TranscriptionSegment {
                start: segment_start,
                end: segment_end,
                text: segment_text.clone(),
            });
            if !segment_text.is_empty() {
                full_text.push_str(&segment_text);
            }
        }

        Ok(TranscriptionResult {
            text: full_text.trim().to_string(),
            segments: Some(segments),
        })
    }
}
