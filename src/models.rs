use std::ffi::{CStr, CString};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, IsTerminal, Read, Seek, SeekFrom, Write};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};

extern "C" {
    fn c_download_model_file(
        filename: *const c_char,
        primary_url: *const c_char,
        fallback_url: *const c_char,
    ) -> i32;
    fn c_resolve_model_dir(out: *mut c_char, out_size: usize);
    fn c_get_active_simd_name() -> *const c_char;
    fn c_get_default_threads() -> i32;
    fn c_get_compiled_backend_mask() -> i32;
}

const QWEN3_HF_BASE: &str = "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main";
const VOXCPM2_PRIMARY_BASE: &str = "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main";
const VOXCPM2_MIRROR_BASE: &str =
    "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF";
const QWEN3_TOKENIZER_FILE: &str = "qwen-tokenizer-12hz-BF16.gguf";
const MIN_VALID_GGUF_BYTES: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3Variant {
    VoiceDesign,
    Base,
    CustomVoice,
    Tokenizer,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    VoxCpm2,
    Qwen3Tts(Qwen3Variant),
}

impl ModelArch {
    pub fn arch_tag(self) -> &'static str {
        match self {
            ModelArch::VoxCpm2 => "voxcpm2",
            ModelArch::Qwen3Tts(_) => "qwen3_tts",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            ModelArch::VoxCpm2 => "VoxCPM2 2B",
            ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign) => "Qwen3-TTS VoiceDesign",
            ModelArch::Qwen3Tts(Qwen3Variant::Base) => "Qwen3-TTS Base (Clone)",
            ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice) => "Qwen3-TTS CustomVoice",
            ModelArch::Qwen3Tts(Qwen3Variant::Tokenizer) => "Qwen3-TTS Audio Codec",
            ModelArch::Qwen3Tts(Qwen3Variant::Unknown) => "Qwen3-TTS",
        }
    }

    pub fn capabilities_summary(self) -> &'static str {
        match self {
            ModelArch::VoxCpm2 => "style, clone, profile, speak (no -S)",
            ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign) => "style",
            ModelArch::Qwen3Tts(Qwen3Variant::Base) => "clone, profile",
            ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice) => "speak (-S)",
            ModelArch::Qwen3Tts(Qwen3Variant::Tokenizer) => "audio codec (internal)",
            ModelArch::Qwen3Tts(Qwen3Variant::Unknown) => "unknown",
        }
    }

    pub fn is_compatible_for_auto(self, cmd: CommandKind) -> bool {
        match (self, cmd) {
            (ModelArch::VoxCpm2, CommandKind::Style)
            | (ModelArch::VoxCpm2, CommandKind::Clone)
            | (ModelArch::VoxCpm2, CommandKind::Profile) => true,
            (
                ModelArch::VoxCpm2,
                CommandKind::Speak {
                    explicit_speaker,
                    list_speakers,
                },
            ) => !explicit_speaker && !list_speakers,
            (ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign), CommandKind::Style) => true,
            (ModelArch::Qwen3Tts(Qwen3Variant::Base), CommandKind::Clone)
            | (ModelArch::Qwen3Tts(Qwen3Variant::Base), CommandKind::Profile) => true,
            (ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice), CommandKind::Speak { .. }) => true,
            _ => false,
        }
    }

    pub fn validate_explicit(self, model_label: &str, cmd: CommandKind) -> Result<(), String> {
        match (self, cmd) {
            (
                ModelArch::VoxCpm2,
                CommandKind::Speak {
                    explicit_speaker: true,
                    ..
                },
            ) => Err(format!(
                "Model '{}' is VoxCPM2 2B, which does not use fixed '-S <speaker>' names.\n\
                 Omit '-S' to use VoxCPM2 direct synthesis, use 'style -p \"...\"' for Voice Design, \
                 'clone -a ref.wav' for Voice Cloning, or select a Qwen3-TTS CustomVoice model (e.g. '-m q4').",
                model_label
            )),
            (ModelArch::VoxCpm2, _) => Ok(()),
            (ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign), CommandKind::Style) => Ok(()),
            (ModelArch::Qwen3Tts(Qwen3Variant::Base), CommandKind::Clone)
            | (ModelArch::Qwen3Tts(Qwen3Variant::Base), CommandKind::Profile) => Ok(()),
            (ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice), CommandKind::Speak { .. }) => Ok(()),
            (ModelArch::Qwen3Tts(variant), _) => Err(format!(
                "Model '{}' ({}) is incompatible with '{}'. Expected {} or a VoxCPM2 model.",
                model_label,
                ModelArch::Qwen3Tts(variant).display_name(),
                cmd.name(),
                cmd.expected_qwen3_description(),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandKind {
    Style,
    Clone,
    Speak {
        explicit_speaker: bool,
        list_speakers: bool,
    },
    Profile,
}

impl CommandKind {
    pub fn name(self) -> &'static str {
        match self {
            CommandKind::Style => "style",
            CommandKind::Clone => "clone",
            CommandKind::Speak { .. } => "speak",
            CommandKind::Profile => "profile",
        }
    }

    pub fn expected_qwen3_description(self) -> &'static str {
        match self {
            CommandKind::Style => "Qwen3-TTS VoiceDesign",
            CommandKind::Clone | CommandKind::Profile => "Qwen3-TTS Base",
            CommandKind::Speak { .. } => "Qwen3-TTS CustomVoice",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelPreset {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub arch: ModelArch,
    pub filename: &'static str,
    pub primary_url: &'static str,
    pub fallback_url: &'static str,
    pub size_label: &'static str,
    pub description: &'static str,
}

pub const MODEL_PRESETS: &[ModelPreset] = &[
    // --- VoxCPM2 2B (Unified Single-File GGUF) ---
    ModelPreset {
        id: "voxcpm2-q4",
        aliases: &["voxcpm2", "voxcpm2-fast"],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-Q4_K.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-Q4_K.gguf",
        fallback_url: "",
        size_label: "1.89 GB",
        description: "VoxCPM2 2B Q4_K (48kHz multilingual, Voice Design + Cloning, recommended CPU default)",
    },
    ModelPreset {
        id: "voxcpm2-q3",
        aliases: &["voxcpm2-tiny"],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-Q3_K.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-Q3_K.gguf",
        fallback_url: "",
        size_label: "1.60 GB",
        description: "VoxCPM2 2B Q3_K (ultra-compact 48kHz multilingual + Cloning)",
    },
    ModelPreset {
        id: "voxcpm2-q5",
        aliases: &[],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-Q5_K.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-Q5_K.gguf",
        fallback_url: "",
        size_label: "2.15 GB",
        description: "VoxCPM2 2B Q5_K (higher precision, fast CPU inference)",
    },
    ModelPreset {
        id: "voxcpm2-q6",
        aliases: &[],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-Q6_K.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-Q6_K.gguf",
        fallback_url: "",
        size_label: "2.44 GB",
        description: "VoxCPM2 2B Q6_K (near-lossless 6-bit weights)",
    },
    ModelPreset {
        id: "voxcpm2-q8",
        aliases: &[],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-Q8_0.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-Q8_0.gguf",
        fallback_url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
        size_label: "2.96 GB",
        description: "VoxCPM2 2B Q8_0 (8-bit reference precision)",
    },
    ModelPreset {
        id: "voxcpm2-f16",
        aliases: &[],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-F16.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-F16.gguf",
        fallback_url: "",
        size_label: "4.77 GB",
        description: "VoxCPM2 2B F16 (unquantized 16-bit precision)",
    },
    ModelPreset {
        id: "voxcpm2-bf16",
        aliases: &[],
        arch: ModelArch::VoxCpm2,
        filename: "voxcpm2-BF16.gguf",
        primary_url: "https://huggingface.co/NANI-Nithin/VoxCPM2-GGUF/resolve/main/voxcpm2-BF16.gguf",
        fallback_url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-bf16.gguf",
        size_label: "4.77 GB",
        description: "VoxCPM2 2B BF16 (full bfloat16 precision)",
    },
    // --- Qwen3-TTS (Per-task GGUF models; paired with qwen-tokenizer-12hz-BF16.gguf) ---
    ModelPreset {
        id: "q4",
        aliases: &["qwen3-q4", "qwen3-1.7b-clone-q4"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-1.7b-base-Q4_K_M.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-base-Q4_K_M.gguf",
        fallback_url: "",
        size_label: "1.1 GB + codec",
        description: "Qwen3-TTS 1.7B Base Q4_K_M (voice cloning)",
    },
    ModelPreset {
        id: "q4",
        aliases: &["qwen3-q4", "qwen3-1.7b-style-q4"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign),
        filename: "qwen-talker-1.7b-voicedesign-Q4_K_M.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-voicedesign-Q4_K_M.gguf",
        fallback_url: "",
        size_label: "1.1 GB + codec",
        description: "Qwen3-TTS 1.7B VoiceDesign Q4_K_M (natural-language voice design)",
    },
    ModelPreset {
        id: "q4",
        aliases: &["qwen3-q4", "qwen3-1.7b-speak-q4"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-1.7b-customvoice-Q4_K_M.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-customvoice-Q4_K_M.gguf",
        fallback_url: "",
        size_label: "1.1 GB + codec",
        description: "Qwen3-TTS 1.7B CustomVoice Q4_K_M (named speakers)",
    },
    ModelPreset {
        id: "q8",
        aliases: &["qwen3-q8"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-1.7b-base-Q8_0.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-base-Q8_0.gguf",
        fallback_url: "",
        size_label: "1.9 GB + codec",
        description: "Qwen3-TTS 1.7B Base Q8_0 (voice cloning)",
    },
    ModelPreset {
        id: "q8",
        aliases: &["qwen3-q8"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign),
        filename: "qwen-talker-1.7b-voicedesign-Q8_0.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-voicedesign-Q8_0.gguf",
        fallback_url: "",
        size_label: "1.9 GB + codec",
        description: "Qwen3-TTS 1.7B VoiceDesign Q8_0 (voice design)",
    },
    ModelPreset {
        id: "q8",
        aliases: &["qwen3-q8"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-1.7b-customvoice-Q8_0.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-customvoice-Q8_0.gguf",
        fallback_url: "",
        size_label: "1.9 GB + codec",
        description: "Qwen3-TTS 1.7B CustomVoice Q8_0 (named speakers)",
    },
    ModelPreset {
        id: "bf16",
        aliases: &["qwen3-bf16"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-1.7b-base-BF16.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-base-BF16.gguf",
        fallback_url: "",
        size_label: "3.4 GB + codec",
        description: "Qwen3-TTS 1.7B Base BF16 (voice cloning)",
    },
    ModelPreset {
        id: "bf16",
        aliases: &["qwen3-bf16"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::VoiceDesign),
        filename: "qwen-talker-1.7b-voicedesign-BF16.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-voicedesign-BF16.gguf",
        fallback_url: "",
        size_label: "3.4 GB + codec",
        description: "Qwen3-TTS 1.7B VoiceDesign BF16 (voice design)",
    },
    ModelPreset {
        id: "bf16",
        aliases: &["qwen3-bf16"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-1.7b-customvoice-BF16.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-1.7b-customvoice-BF16.gguf",
        fallback_url: "",
        size_label: "3.4 GB + codec",
        description: "Qwen3-TTS 1.7B CustomVoice BF16 (named speakers)",
    },
    ModelPreset {
        id: "0.6b",
        aliases: &["fast", "qwen3-0.6b"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-0.6b-base-Q8_0.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q8_0.gguf",
        fallback_url: "",
        size_label: "670 MB + codec",
        description: "Qwen3-TTS 0.6B Base Q8_0 (fast lightweight cloning)",
    },
    ModelPreset {
        id: "0.6b",
        aliases: &["fast", "qwen3-0.6b"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-0.6b-customvoice-Q8_0.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q8_0.gguf",
        fallback_url: "",
        size_label: "670 MB + codec",
        description: "Qwen3-TTS 0.6B CustomVoice Q8_0 (fast named speakers)",
    },
    ModelPreset {
        id: "0.6b-q4",
        aliases: &["tiny", "small", "qwen3-0.6b-q4"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-0.6b-base-Q4_K_M.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q4_K_M.gguf",
        fallback_url: "",
        size_label: "460 MB + codec",
        description: "Qwen3-TTS 0.6B Base Q4_K_M (ultra-compact cloning)",
    },
    ModelPreset {
        id: "0.6b-q4",
        aliases: &["tiny", "small", "qwen3-0.6b-q4"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
        fallback_url: "",
        size_label: "460 MB + codec",
        description: "Qwen3-TTS 0.6B CustomVoice Q4_K_M (ultra-compact named speakers)",
    },
    ModelPreset {
        id: "0.6b-bf16",
        aliases: &["qwen3-0.6b-bf16"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::Base),
        filename: "qwen-talker-0.6b-base-BF16.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-BF16.gguf",
        fallback_url: "",
        size_label: "1.2 GB + codec",
        description: "Qwen3-TTS 0.6B Base BF16 (lightweight cloning)",
    },
    ModelPreset {
        id: "0.6b-bf16",
        aliases: &["qwen3-0.6b-bf16"],
        arch: ModelArch::Qwen3Tts(Qwen3Variant::CustomVoice),
        filename: "qwen-talker-0.6b-customvoice-BF16.gguf",
        primary_url: "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-BF16.gguf",
        fallback_url: "",
        size_label: "1.2 GB + codec",
        description: "Qwen3-TTS 0.6B CustomVoice BF16 (lightweight named speakers)",
    },
];

#[derive(Clone, Debug)]
pub struct InstalledModel {
    pub path: PathBuf,
    pub filename: String,
    pub arch: ModelArch,
    pub size_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub path: PathBuf,
    pub filename: String,
    pub arch: ModelArch,
    pub download_url: String,
    pub fallback_url: String,
}

#[derive(Clone, Debug)]
pub struct ResolveError {
    pub code: i32,
    pub message: String,
}

pub fn resolve_model_dir() -> PathBuf {
    let mut buf = vec![0u8; 4096];
    unsafe {
        c_resolve_model_dir(buf.as_mut_ptr() as *mut c_char, buf.len());
    }
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..nul]).to_string();
    if s.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(s)
    }
}

pub fn is_interactive(non_interactive_flag: bool) -> bool {
    if non_interactive_flag {
        return false;
    }
    if let Ok(v) = std::env::var("VOICECLI_NON_INTERACTIVE") {
        let vl = v.trim().to_ascii_lowercase();
        if vl == "1" || vl == "true" || vl == "yes" {
            return false;
        }
    }
    if std::env::var_os("CI").is_some() {
        return false;
    }
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, ()> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|_| ())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, ()> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|_| ())?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read + Seek>(r: &mut R, max_capture: usize) -> Result<Option<String>, ()> {
    let len = read_u64_le(r)?;
    if len > 64 * 1024 * 1024 {
        return Err(());
    }
    let len_usize = len as usize;
    if len_usize <= max_capture {
        let mut buf = vec![0u8; len_usize];
        r.read_exact(&mut buf).map_err(|_| ())?;
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    } else {
        r.seek(SeekFrom::Current(len as i64)).map_err(|_| ())?;
        Ok(None)
    }
}

fn gguf_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // U8, I8, BOOL
        2 | 3 => Some(2),      // U16, I16
        4 | 5 | 6 => Some(4),  // U32, I32, F32
        10 | 11 | 12 => Some(8), // U64, I64, F64
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32, depth: usize) -> Result<(), ()> {
    if depth > 4 {
        return Err(());
    }
    if let Some(sz) = gguf_scalar_size(vtype) {
        r.seek(SeekFrom::Current(sz as i64)).map_err(|_| ())?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64_le(r)?;
            if len > 256 * 1024 * 1024 {
                return Err(());
            }
            r.seek(SeekFrom::Current(len as i64)).map_err(|_| ())?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if let Some(sz) = gguf_scalar_size(elem_type) {
                let total = sz.checked_mul(count).ok_or(())?;
                if total > 1024 * 1024 * 1024 {
                    return Err(());
                }
                r.seek(SeekFrom::Current(total as i64)).map_err(|_| ())?;
                Ok(())
            } else {
                for _ in 0..count.min(200_000) {
                    skip_gguf_value(r, elem_type, depth + 1)?;
                }
                Ok(())
            }
        }
        _ => Err(()),
    }
}

pub fn classify_qwen3_filename(name_lower: &str) -> Qwen3Variant {
    if name_lower.contains("tokenizer") {
        Qwen3Variant::Tokenizer
    } else if name_lower.contains("voicedesign") || name_lower.contains("voice_design") {
        Qwen3Variant::VoiceDesign
    } else if name_lower.contains("customvoice") || name_lower.contains("custom_voice") {
        Qwen3Variant::CustomVoice
    } else if name_lower.contains("base") {
        Qwen3Variant::Base
    } else {
        Qwen3Variant::Unknown
    }
}

/// Fast pure-Rust GGUF header metadata peeker (inspects KV headers in <1ms without reading tensor blobs).
pub fn inspect_gguf_arch(path: &Path) -> Option<ModelArch> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let f = File::open(path).ok()?;
    let mut r = BufReader::with_capacity(64 * 1024, f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }

    let version = read_u32_le(&mut r).ok()?;
    if version < 2 || version > 4 {
        return None;
    }

    let _tensor_count = read_u64_le(&mut r).ok()?;
    let kv_count = read_u64_le(&mut r).ok()?;

    let mut family: Option<String> = None;
    let mut general_arch: Option<String> = None;
    let mut general_name: Option<String> = None;
    let mut qwen3_type: Option<String> = None;

    for _ in 0..kv_count.min(4096) {
        let key = match read_gguf_string(&mut r, 512) {
            Ok(Some(k)) => k,
            Ok(None) => {
                let vtype = read_u32_le(&mut r).ok()?;
                skip_gguf_value(&mut r, vtype, 0).ok()?;
                continue;
            }
            Err(_) => break,
        };
        let vtype = read_u32_le(&mut r).ok()?;
        let is_target_str = vtype == 8
            && matches!(
                key.as_str(),
                "audiocpp.model_spec.family"
                    | "general.architecture"
                    | "general.name"
                    | "qwen3_tts.model_type"
                    | "qwen3_tts.task"
            );

        if is_target_str {
            if let Ok(Some(val)) = read_gguf_string(&mut r, 1024) {
                match key.as_str() {
                    "audiocpp.model_spec.family" => family = Some(val),
                    "general.architecture" => general_arch = Some(val),
                    "general.name" => general_name = Some(val),
                    "qwen3_tts.model_type" | "qwen3_tts.task" => qwen3_type = Some(val),
                    _ => {}
                }
            }
        } else if skip_gguf_value(&mut r, vtype, 0).is_err() {
            break;
        }
    }

    if family
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("voxcpm2"))
        .unwrap_or(false)
        || general_arch
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("voxcpm2"))
            .unwrap_or(false)
    {
        return Some(ModelArch::VoxCpm2);
    }

    if fname.contains("voxcpm") {
        return Some(ModelArch::VoxCpm2);
    }

    let mut combined_hint = String::new();
    if let Some(ref qt) = qwen3_type {
        combined_hint.push_str(&qt.to_ascii_lowercase());
        combined_hint.push(' ');
    }
    if let Some(ref ga) = general_arch {
        combined_hint.push_str(&ga.to_ascii_lowercase());
        combined_hint.push(' ');
    }
    if let Some(ref gn) = general_name {
        combined_hint.push_str(&gn.to_ascii_lowercase());
        combined_hint.push(' ');
    }
    combined_hint.push_str(&fname);

    let variant = classify_qwen3_filename(&combined_hint);
    Some(ModelArch::Qwen3Tts(variant))
}

pub fn scan_installed_models(model_dir: &Path) -> Vec<InstalledModel> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(model_dir) {
        Ok(e) => e,
        Err(_) => return out,
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let filename = match path.file_name().and_then(|s| s.to_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let lower = filename.to_ascii_lowercase();
        if !lower.ends_with(".gguf") || lower.ends_with(".part") || lower.starts_with('.') {
            continue;
        }
        let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if size_bytes < MIN_VALID_GGUF_BYTES {
            continue;
        }
        if let Some(arch) = inspect_gguf_arch(&path) {
            if matches!(arch, ModelArch::Qwen3Tts(Qwen3Variant::Tokenizer)) {
                continue;
            }
            out.push(InstalledModel {
                path,
                filename,
                arch,
                size_bytes,
            });
        }
    }

    out.sort_by(|a, b| a.filename.cmp(&b.filename));
    out
}

pub fn format_size_gb(bytes: u64) -> String {
    let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if gb >= 1.0 {
        format!("{:.2} GB", gb)
    } else {
        let mb = bytes as f64 / (1024.0 * 1024.0);
        format!("{:.0} MB", mb)
    }
}

fn find_settings_json_for_read() -> Option<PathBuf> {
    let local = PathBuf::from("settings.json");
    if local.is_file() {
        return Some(local);
    }
    if let Ok(base) = std::env::var("VOICECLI_BASE_DIR") {
        if !base.is_empty() {
            let candidate = Path::new(&base).join("settings.json");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn extract_json_string_field(json_text: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = json_text[search_from..].find(&pattern) {
        let idx = search_from + rel + pattern.len();
        let rest = &json_text[idx..];
        let mut chars = rest.char_indices().peekable();
        while let Some(&(_, c)) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if let Some(&(_, ':')) = chars.peek() {
            chars.next();
            while let Some(&(_, c)) = chars.peek() {
                if c.is_ascii_whitespace() {
                    chars.next();
                } else {
                    break;
                }
            }
            if let Some(&(qstart, '"')) = chars.peek() {
                let s_bytes = &rest[qstart + 1..];
                let mut out = String::new();
                let mut esc = false;
                for ch in s_bytes.chars() {
                    if esc {
                        match ch {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            other => out.push(other),
                        }
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        return Some(out);
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        search_from = idx;
    }
    None
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn update_default_model_in_path(settings_path: &Path, new_value: &str) -> Result<(), String> {
    let escaped = escape_json_str(new_value);
    if !settings_path.exists() {
        let content = format!("{{\n  \"default_model\": {}\n}}\n", escaped);
        return fs::write(settings_path, content)
            .map_err(|e| format!("Failed writing '{}': {}", settings_path.display(), e));
    }

    let text = fs::read_to_string(settings_path)
        .map_err(|e| format!("Failed reading '{}': {}", settings_path.display(), e))?;

    let key_pat = "\"default_model\"";
    if let Some(kpos) = text.find(key_pat) {
        let after_key = &text[kpos + key_pat.len()..];
        if let Some(colon_rel) = after_key.find(':') {
            let after_colon = &after_key[colon_rel + 1..];
            let ws_len = after_colon.len() - after_colon.trim_start().len();
            let val_slice = &after_colon[ws_len..];
            if val_slice.starts_with('"') {
                let mut end_rel = None;
                let mut esc = false;
                for (i, ch) in val_slice[1..].char_indices() {
                    if esc {
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        end_rel = Some(i + 2);
                        break;
                    }
                }
                if let Some(elen) = end_rel {
                    let abs_start = kpos + key_pat.len() + colon_rel + 1 + ws_len;
                    let abs_end = abs_start + elen;
                    let mut updated = String::with_capacity(text.len() + escaped.len());
                    updated.push_str(&text[..abs_start]);
                    updated.push_str(&escaped);
                    updated.push_str(&text[abs_end..]);
                    return fs::write(settings_path, updated).map_err(|e| {
                        format!("Failed updating '{}': {}", settings_path.display(), e)
                    });
                }
            }
        }
    }

    // Key does not yet exist; insert right after first '{'
    if let Some(open_brace) = text.find('{') {
        let after = text[open_brace + 1..].trim();
        let comma = if after.starts_with('}') { "" } else { "," };
        let mut updated = String::with_capacity(text.len() + escaped.len() + 32);
        updated.push_str(&text[..=open_brace]);
        updated.push_str(&format!("\n  \"default_model\": {}{}", escaped, comma));
        updated.push_str(&text[open_brace + 1..]);
        fs::write(settings_path, updated)
            .map_err(|e| format!("Failed updating '{}': {}", settings_path.display(), e))
    } else {
        Err(format!(
            "'{}' is not a valid JSON object.",
            settings_path.display()
        ))
    }
}

pub fn read_default_model() -> Option<String> {
    for env_key in ["VOICECLI_DEFAULT_MODEL", "VOICECLI_MODEL"] {
        if let Ok(v) = std::env::var(env_key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    if let Some(path) = find_settings_json_for_read() {
        if let Ok(text) = fs::read_to_string(path) {
            if let Some(v) = extract_json_string_field(&text, "default_model") {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn read_legacy_env_model(cmd: CommandKind) -> Option<String> {
    let key = match cmd {
        CommandKind::Style => "VOICECLI_MODEL_NAME_STYLE",
        CommandKind::Clone | CommandKind::Profile => "VOICECLI_MODEL_NAME_CLONE",
        CommandKind::Speak { .. } => "VOICECLI_MODEL_NAME_SPEAK",
    };
    if let Ok(v) = std::env::var(key) {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

pub fn find_preset_for_command<'a>(spec: &str, cmd: CommandKind) -> Option<&'a ModelPreset> {
    let low = spec.trim().to_ascii_lowercase();
    let matches_key = |p: &ModelPreset| -> bool {
        p.id.eq_ignore_ascii_case(&low)
            || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
            || p.filename.eq_ignore_ascii_case(&low)
    };

    // First look for an exact command-compatible match
    for p in MODEL_PRESETS {
        if matches_key(p) && p.arch.is_compatible_for_auto(cmd) {
            return Some(p);
        }
    }
    // Fallback to any matching preset (so explicit incompatible selection can yield a clear error)
    MODEL_PRESETS.iter().find(|p| matches_key(p))
}

pub fn is_known_preset_or_gguf(spec: &str, model_dir: &Path) -> bool {
    let low = spec.trim().to_ascii_lowercase();
    if low.is_empty() {
        return false;
    }
    if MODEL_PRESETS.iter().any(|p| {
        p.id.eq_ignore_ascii_case(&low)
            || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
            || p.filename.eq_ignore_ascii_case(&low)
    }) {
        return true;
    }
    let p = Path::new(spec);
    p.is_file() || model_dir.join(spec).is_file()
}

fn download_via_c(filename: &str, primary_url: &str, fallback_url: &str) -> Result<(), String> {
    let c_file = CString::new(filename).map_err(|_| "Invalid model filename".to_string())?;
    let c_prim = CString::new(primary_url).unwrap_or_default();
    let c_fall = CString::new(fallback_url).unwrap_or_default();
    let rc = unsafe { c_download_model_file(c_file.as_ptr(), c_prim.as_ptr(), c_fall.as_ptr()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("Failed to download model '{}'.", filename))
    }
}

fn url_for_gguf_filename(filename: &str, arch: ModelArch) -> (String, String) {
    for p in MODEL_PRESETS {
        if p.filename.eq_ignore_ascii_case(filename) {
            return (p.primary_url.to_string(), p.fallback_url.to_string());
        }
    }
    match arch {
        ModelArch::VoxCpm2 => (
            format!("{}/{}", VOXCPM2_PRIMARY_BASE, filename),
            if filename.to_ascii_lowercase().contains("q8") {
                format!("{}/voxcpm2-q8_0.gguf", VOXCPM2_MIRROR_BASE)
            } else if filename.to_ascii_lowercase().contains("bf16") {
                format!("{}/voxcpm2-bf16.gguf", VOXCPM2_MIRROR_BASE)
            } else {
                String::new()
            },
        ),
        ModelArch::Qwen3Tts(_) => (format!("{}/{}", QWEN3_HF_BASE, filename), String::new()),
    }
}

fn ensure_resolved_model_present<F>(
    resolved: &ResolvedModel,
    model_dir: &Path,
    downloader: &mut F,
) -> Result<(), ResolveError>
where
    F: FnMut(&str, &str, &str) -> Result<(), String>,
{
    if let ModelArch::Qwen3Tts(_) = resolved.arch {
        let tok_path = model_dir.join(QWEN3_TOKENIZER_FILE);
        let tok_ok = fs::metadata(&tok_path)
            .map(|m| m.len() > MIN_VALID_GGUF_BYTES)
            .unwrap_or(false);
        if !tok_ok {
            let tok_url = format!("{}/{}", QWEN3_HF_BASE, QWEN3_TOKENIZER_FILE);
            downloader(QWEN3_TOKENIZER_FILE, &tok_url, "")
                .map_err(|e| ResolveError { code: 1, message: e })?;
        }
    }

    let exists_ok = fs::metadata(&resolved.path)
        .map(|m| m.len() > MIN_VALID_GGUF_BYTES)
        .unwrap_or(false);
    if !exists_ok && !resolved.download_url.is_empty() {
        downloader(
            &resolved.filename,
            &resolved.download_url,
            &resolved.fallback_url,
        )
        .map_err(|e| ResolveError { code: 1, message: e })?;
    }
    Ok(())
}

fn resolve_explicit_spec<F>(
    spec: &str,
    model_dir: &Path,
    cmd: CommandKind,
    downloader: &mut F,
) -> Result<ResolvedModel, ResolveError>
where
    F: FnMut(&str, &str, &str) -> Result<(), String>,
{
    // 1. Check direct path or file inside model_dir
    let direct_path = PathBuf::from(spec);
    let candidate = if direct_path.is_file() {
        Some(direct_path)
    } else {
        let in_dir = model_dir.join(spec);
        if in_dir.is_file() {
            Some(in_dir)
        } else {
            None
        }
    };

    if let Some(path) = candidate {
        let arch = inspect_gguf_arch(&path).ok_or_else(|| ResolveError {
            code: 1,
            message: format!("File '{}' is not a recognized VoiceCLI GGUF model.", path.display()),
        })?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(spec)
            .to_string();

        // Allow --list-speakers explicitly on VoxCPM2 so C layer displays the informative speaker message
        let skip_check = matches!(
            (arch, cmd),
            (
                ModelArch::VoxCpm2,
                CommandKind::Speak {
                    list_speakers: true,
                    explicit_speaker: false,
                },
            )
        );
        if !skip_check {
            arch.validate_explicit(&fname, cmd)
                .map_err(|message| ResolveError { code: 1, message })?;
        }

        let resolved = ResolvedModel {
            path,
            filename: fname,
            arch,
            download_url: String::new(),
            fallback_url: String::new(),
        };
        ensure_resolved_model_present(&resolved, model_dir, downloader)?;
        return Ok(resolved);
    }

    // 2. Check named preset catalog
    if let Some(preset) = find_preset_for_command(spec, cmd) {
        let skip_check = matches!(
            (preset.arch, cmd),
            (
                ModelArch::VoxCpm2,
                CommandKind::Speak {
                    list_speakers: true,
                    explicit_speaker: false,
                },
            )
        );
        if !skip_check {
            preset
                .arch
                .validate_explicit(preset.id, cmd)
                .map_err(|message| ResolveError { code: 1, message })?;
        }
        let resolved = ResolvedModel {
            path: model_dir.join(preset.filename),
            filename: preset.filename.to_string(),
            arch: preset.arch,
            download_url: preset.primary_url.to_string(),
            fallback_url: preset.fallback_url.to_string(),
        };
        ensure_resolved_model_present(&resolved, model_dir, downloader)?;
        return Ok(resolved);
    }

    // 3. Unknown .gguf filename not yet downloaded -> allow HuggingFace Qwen3 / VoxCPM2 convention lookup
    let lower = spec.trim().to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        let arch = if lower.contains("voxcpm") {
            ModelArch::VoxCpm2
        } else {
            ModelArch::Qwen3Tts(classify_qwen3_filename(&lower))
        };
        arch.validate_explicit(spec, cmd)
            .map_err(|message| ResolveError { code: 1, message })?;
        let (dl, fb) = url_for_gguf_filename(spec, arch);
        let resolved = ResolvedModel {
            path: model_dir.join(spec),
            filename: spec.to_string(),
            arch,
            download_url: dl,
            fallback_url: fb,
        };
        ensure_resolved_model_present(&resolved, model_dir, downloader)?;
        return Ok(resolved);
    }

    Err(ResolveError {
        code: 1,
        message: format!(
            "Unknown model '{}'. Run 'voicecli models' to inspect installed models and presets.",
            spec
        ),
    })
}

pub fn downloadable_presets_for_command(cmd: CommandKind) -> Vec<&'static ModelPreset> {
    let mut out = Vec::new();
    for p in MODEL_PRESETS {
        if p.arch.is_compatible_for_auto(cmd) {
            out.push(p);
        }
    }
    out
}

pub fn resolve_model_with_env<R: BufRead, F>(
    model_dir: &Path,
    explicit_model: Option<&str>,
    default_model: Option<&str>,
    legacy_model: Option<&str>,
    cmd: CommandKind,
    interactive: bool,
    reader: &mut R,
    downloader: &mut F,
) -> Result<ResolvedModel, ResolveError>
where
    F: FnMut(&str, &str, &str) -> Result<(), String>,
{
    if let Some(spec) = explicit_model.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_explicit_spec(spec, model_dir, cmd, downloader);
    }

    if let Some(def) = default_model.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_explicit_spec(def, model_dir, cmd, downloader);
    }

    if let Some(leg) = legacy_model.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_explicit_spec(leg, model_dir, cmd, downloader);
    }

    // Auto-discovery across installed GGUF files in model_dir
    let installed = scan_installed_models(model_dir);
    let compatible: Vec<InstalledModel> = installed
        .into_iter()
        .filter(|m| m.arch.is_compatible_for_auto(cmd))
        .collect();

    if compatible.len() == 1 {
        let chosen = &compatible[0];
        eprintln!(
            "[*] Auto-selected model: {} ({})",
            chosen.filename,
            chosen.arch.display_name()
        );
        let resolved = ResolvedModel {
            path: chosen.path.clone(),
            filename: chosen.filename.clone(),
            arch: chosen.arch,
            download_url: String::new(),
            fallback_url: String::new(),
        };
        ensure_resolved_model_present(&resolved, model_dir, downloader)?;
        return Ok(resolved);
    }

    if compatible.len() > 1 {
        if !interactive {
            let mut msg = format!(
                "Multiple compatible models installed for '{}' in '{}', and no default/explicit model was specified (non-interactive mode):\n",
                cmd.name(),
                model_dir.display()
            );
            for m in &compatible {
                msg.push_str(&format!(
                    "  - {} ({}, {})\n",
                    m.filename,
                    m.arch.display_name(),
                    format_size_gb(m.size_bytes)
                ));
            }
            msg.push_str(
                "Specify one explicitly with '-m <MODEL>' or configure a default via 'voicecli models --set-default <MODEL>'.",
            );
            return Err(ResolveError { code: 2, message: msg });
        }

        eprintln!(
            "\n[*] Multiple compatible models found for '{}'. Select one:",
            cmd.name()
        );
        for (idx, m) in compatible.iter().enumerate() {
            eprintln!(
                "  [{}] {:<42} | {:<22} | {}",
                idx + 1,
                m.filename,
                m.arch.display_name(),
                format_size_gb(m.size_bytes)
            );
        }

        loop {
            eprint!("Enter choice [1-{}] (or 'q' to cancel): ", compatible.len());
            let _ = std::io::stderr().flush();
            let mut line = String::new();
            let bytes = reader.read_line(&mut line).map_err(|e| ResolveError {
                code: 1,
                message: format!("Failed reading selection: {}", e),
            })?;
            if bytes == 0 {
                return Err(ResolveError {
                    code: 1,
                    message: "Selection canceled (EOF).".to_string(),
                });
            }
            let trimmed = line.trim();
            if trimmed.eq_ignore_ascii_case("q")
                || trimmed.eq_ignore_ascii_case("quit")
                || trimmed == "0"
            {
                return Err(ResolveError {
                    code: 1,
                    message: "Selection canceled by user.".to_string(),
                });
            }
            if let Ok(num) = trimmed.parse::<usize>() {
                if num >= 1 && num <= compatible.len() {
                    let chosen = &compatible[num - 1];
                    let resolved = ResolvedModel {
                        path: chosen.path.clone(),
                        filename: chosen.filename.clone(),
                        arch: chosen.arch,
                        download_url: String::new(),
                        fallback_url: String::new(),
                    };
                    ensure_resolved_model_present(&resolved, model_dir, downloader)?;
                    return Ok(resolved);
                }
            }
            eprintln!("[-] Invalid choice '{}'. Please enter 1..{} or 'q'.", trimmed, compatible.len());
        }
    }

    // 0 compatible models installed -> offer downloadable models interactively, or fail fast in non-interactive mode
    let presets = downloadable_presets_for_command(cmd);
    if !interactive {
        let mut msg = format!(
            "No compatible model installed for '{}' in '{}' (non-interactive mode).\nAvailable downloadable models:\n",
            cmd.name(),
            model_dir.display()
        );
        for p in &presets {
            msg.push_str(&format!(
                "  - {:<13} ({:<9}) : {}\n",
                p.id, p.size_label, p.description
            ));
        }
        msg.push_str(
            "Download one first with 'voicecli models --download <PRESET>' or pass '-m <PRESET>' explicitly.",
        );
        return Err(ResolveError { code: 2, message: msg });
    }

    eprintln!(
        "\n[*] No compatible model installed for '{}' in '{}'. Download one now:",
        cmd.name(),
        model_dir.display()
    );
    for (idx, p) in presets.iter().enumerate() {
        eprintln!(
            "  [{}] {:<13} | {:<15} | {}",
            idx + 1,
            p.id,
            p.size_label,
            p.description
        );
    }

    loop {
        eprint!("Select model to download [1-{}] (or 'q' to cancel): ", presets.len());
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        let bytes = reader.read_line(&mut line).map_err(|e| ResolveError {
            code: 1,
            message: format!("Failed reading selection: {}", e),
        })?;
        if bytes == 0 {
            return Err(ResolveError {
                code: 1,
                message: "Download selection canceled (EOF).".to_string(),
            });
        }
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("q")
            || trimmed.eq_ignore_ascii_case("quit")
            || trimmed == "0"
        {
            return Err(ResolveError {
                code: 1,
                message: "Download selection canceled by user.".to_string(),
            });
        }
        if let Ok(num) = trimmed.parse::<usize>() {
            if num >= 1 && num <= presets.len() {
                let p = presets[num - 1];
                let resolved = ResolvedModel {
                    path: model_dir.join(p.filename),
                    filename: p.filename.to_string(),
                    arch: p.arch,
                    download_url: p.primary_url.to_string(),
                    fallback_url: p.fallback_url.to_string(),
                };
                ensure_resolved_model_present(&resolved, model_dir, downloader)?;
                return Ok(resolved);
            }
        }
        eprintln!("[-] Invalid choice '{}'. Please enter 1..{} or 'q'.", trimmed, presets.len());
    }
}

pub fn resolve_model_for_command(
    explicit_model: Option<&str>,
    cmd: CommandKind,
    non_interactive_flag: bool,
) -> Result<ResolvedModel, ResolveError> {
    let model_dir = resolve_model_dir();
    let def_model = read_default_model();
    let leg_model = read_legacy_env_model(cmd);
    let interactive = is_interactive(non_interactive_flag);
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut dl = |fname: &str, url: &str, fb: &str| download_via_c(fname, url, fb);
    resolve_model_with_env(
        &model_dir,
        explicit_model,
        def_model.as_deref(),
        leg_model.as_deref(),
        cmd,
        interactive,
        &mut reader,
        &mut dl,
    )
}

fn c_str_or(ptr: *const c_char, fallback: &str) -> String {
    if ptr.is_null() {
        return fallback.to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

pub fn print_models_overview() {
    let model_dir = resolve_model_dir();
    let threads = unsafe { c_get_default_threads() };
    let simd = c_str_or(unsafe { c_get_active_simd_name() }, "unknown");
    let mask = unsafe { c_get_compiled_backend_mask() };
    let default_model = read_default_model().unwrap_or_else(|| "(auto-discovery)".to_string());
    let installed = scan_installed_models(&model_dir);

    println!("============================================================");
    println!("              voicecli - System & Model Status              ");
    println!("============================================================");
    println!("  Model Directory     : {}", model_dir.display());
    println!("  Default CPU Threads : {}", threads);
    println!("  Active CPU SIMD     : {}", simd);
    println!(
        "  Compiled Backends   : CPU (Multi-ISA Runtime Dispatch){}",
        if (mask & 2) != 0 { ", CUDA" } else { "" }
    );
    println!("  Default Model       : {}", default_model);

    println!("\n  Installed Models ({}):", installed.len());
    if installed.is_empty() {
        println!("    (none found — run 'voicecli models --download voxcpm2-q4' or '--download q4')");
    } else {
        for m in &installed {
            println!(
                "    - {:<42} | {:<21} | {:>8} | {}",
                m.filename,
                m.arch.display_name(),
                format_size_gb(m.size_bytes),
                m.arch.capabilities_summary()
            );
        }
    }

    println!("\n  Downloadable VoxCPM2 2B Presets (Single GGUF, 48kHz, 30 Languages):");
    for p in MODEL_PRESETS.iter().filter(|p| p.arch == ModelArch::VoxCpm2) {
        println!("    - {:<14} ({:<8}) : {}", p.id, p.size_label, p.description);
    }

    println!("\n  Downloadable Qwen3-TTS Presets (+ Audio Codec {}):", QWEN3_TOKENIZER_FILE);
    println!("    - q4             (1.1 GB ea): Qwen3-TTS 1.7B Q4_K_M suite (style + clone + speak)");
    println!("    - q8             (1.9 GB ea): Qwen3-TTS 1.7B Q8_0 suite (style + clone + speak)");
    println!("    - bf16           (3.4 GB ea): Qwen3-TTS 1.7B BF16 suite (style + clone + speak)");
    println!("    - 0.6b / fast    (670 MB ea): Qwen3-TTS 0.6B Q8_0 (clone + speak)");
    println!("    - 0.6b-q4 / tiny (460 MB ea): Qwen3-TTS 0.6B Q4_K_M (clone + speak)");
    println!("    - 0.6b-bf16      (1.2 GB ea): Qwen3-TTS 0.6B BF16 (clone + speak)");
    println!("============================================================");
}

pub fn handle_models_command(
    download: Option<String>,
    set_default: Option<String>,
    clear_default: bool,
) -> i32 {
    if clear_default {
        let target = find_settings_json_for_read().unwrap_or_else(|| PathBuf::from("settings.json"));
        match update_default_model_in_path(&target, "") {
            Ok(()) => {
                println!(
                    "[+] Cleared default model in '{}'. Auto-discovery is now active.",
                    target.display()
                );
                return 0;
            }
            Err(e) => {
                eprintln!("[-] Error: {}", e);
                return 1;
            }
        }
    }

    if let Some(spec) = set_default {
        let trimmed = spec.trim();
        let model_dir = resolve_model_dir();
        if !is_known_preset_or_gguf(trimmed, &model_dir) {
            eprintln!(
                "[-] Error: '{}' is neither a known preset nor an existing .gguf file in '{}'.",
                trimmed,
                model_dir.display()
            );
            return 1;
        }
        let target = find_settings_json_for_read().unwrap_or_else(|| PathBuf::from("settings.json"));
        match update_default_model_in_path(&target, trimmed) {
            Ok(()) => {
                println!(
                    "[+] Default model set to '{}' in '{}'.",
                    trimmed,
                    target.display()
                );
                return 0;
            }
            Err(e) => {
                eprintln!("[-] Error: {}", e);
                return 1;
            }
        }
    }

    if let Some(preset) = download {
        let low = preset.trim().to_ascii_lowercase();
        if let Some(vp) = MODEL_PRESETS
            .iter()
            .filter(|p| p.arch == ModelArch::VoxCpm2)
            .find(|p| {
                p.id.eq_ignore_ascii_case(&low)
                    || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
                    || p.filename.eq_ignore_ascii_case(&low)
            })
        {
            return match download_via_c(vp.filename, vp.primary_url, vp.fallback_url) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("[-] Error: {}", e);
                    1
                }
            };
        }

        let matching_qwen: Vec<&ModelPreset> = MODEL_PRESETS
            .iter()
            .filter(|p| matches!(p.arch, ModelArch::Qwen3Tts(_)))
            .filter(|p| {
                p.id.eq_ignore_ascii_case(&low)
                    || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
                    || p.filename.eq_ignore_ascii_case(&low)
            })
            .collect();

        if matching_qwen.is_empty() {
            eprintln!(
                "[-] Error: Unknown preset '{}'. Available presets: voxcpm2-q4, voxcpm2-q3, voxcpm2-q5, voxcpm2-q6, voxcpm2-q8, voxcpm2-bf16, q4, q8, bf16, 0.6b, tiny.",
                preset
            );
            return 1;
        }

        let tok_url = format!("{}/{}", QWEN3_HF_BASE, QWEN3_TOKENIZER_FILE);
        if let Err(e) = download_via_c(QWEN3_TOKENIZER_FILE, &tok_url, "") {
            eprintln!("[-] Error: {}", e);
            return 1;
        }
        for qp in matching_qwen {
            if let Err(e) = download_via_c(qp.filename, qp.primary_url, qp.fallback_url) {
                eprintln!("[-] Error: {}", e);
                return 1;
            }
        }
        return 0;
    }

    print_models_overview();
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_temp_dir(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("voicecli_models_test_{}_{}", std::process::id(), name));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_fake_gguf(path: &Path, arch_key: &str, arch_val: &str, total_size: usize) {
        let mut f = File::create(path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // v3
        f.write_all(&0u64.to_le_bytes()).unwrap(); // 0 tensors
        f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 kv
        f.write_all(&(arch_key.len() as u64).to_le_bytes()).unwrap();
        f.write_all(arch_key.as_bytes()).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap(); // STRING
        f.write_all(&(arch_val.len() as u64).to_le_bytes()).unwrap();
        f.write_all(arch_val.as_bytes()).unwrap();
        let current = f.metadata().unwrap().len() as usize;
        if total_size > current {
            f.set_len(total_size as u64).unwrap();
        }
    }

    #[test]
    fn test_gguf_header_arch_detection() {
        let dir = make_temp_dir("gguf_peek");
        let vox_p = dir.join("custom_v2.gguf");
        write_fake_gguf(&vox_p, "audiocpp.model_spec.family", "voxcpm2", 2_000_000);
        assert_eq!(inspect_gguf_arch(&vox_p), Some(ModelArch::VoxCpm2));

        let qwen_base = dir.join("qwen-talker-1.7b-base-Q4_K_M.gguf");
        write_fake_gguf(&qwen_base, "general.architecture", "qwen3_tts", 2_000_000);
        assert_eq!(
            inspect_gguf_arch(&qwen_base),
            Some(ModelArch::Qwen3Tts(Qwen3Variant::Base))
        );

        let qwen_tok = dir.join("qwen-tokenizer-12hz-BF16.gguf");
        write_fake_gguf(&qwen_tok, "general.architecture", "qwen3_tts", 2_000_000);
        let scanned = scan_installed_models(&dir);
        // Tokenizer must be excluded from selectable synthesis models
        assert_eq!(scanned.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_auto_select_single_model() {
        let dir = make_temp_dir("auto_one");
        let vox_p = dir.join("voxcpm2-Q4_K.gguf");
        write_fake_gguf(&vox_p, "audiocpp.model_spec.family", "voxcpm2", 2_000_000);

        let mut reader = Cursor::new(Vec::<u8>::new());
        let mut dl = |_: &str, _: &str, _: &str| -> Result<(), String> { Ok(()) };

        let res = resolve_model_with_env(
            &dir,
            None,
            None,
            None,
            CommandKind::Style,
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap();
        assert_eq!(res.filename, "voxcpm2-Q4_K.gguf");
        assert_eq!(res.arch, ModelArch::VoxCpm2);

        // Also compatible with speak without explicit -S
        let res_speak = resolve_model_with_env(
            &dir,
            None,
            None,
            None,
            CommandKind::Speak {
                explicit_speaker: false,
                list_speakers: false,
            },
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap();
        assert_eq!(res_speak.filename, "voxcpm2-Q4_K.gguf");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_non_interactive_never_hangs_on_zero_or_multiple() {
        let dir = make_temp_dir("non_interactive");
        let mut reader = Cursor::new(Vec::<u8>::new());
        let mut dl = |_: &str, _: &str, _: &str| -> Result<(), String> { Ok(()) };

        // 0 models -> fail fast with code 2
        let err0 = resolve_model_with_env(
            &dir,
            None,
            None,
            None,
            CommandKind::Clone,
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap_err();
        assert_eq!(err0.code, 2);
        assert!(err0.message.contains("voxcpm2-q4"));

        // 2 compatible models -> fail fast with code 2
        write_fake_gguf(
            &dir.join("voxcpm2-Q4_K.gguf"),
            "audiocpp.model_spec.family",
            "voxcpm2",
            2_000_000,
        );
        write_fake_gguf(
            &dir.join("qwen-talker-1.7b-base-Q4_K_M.gguf"),
            "general.architecture",
            "qwen3_tts",
            2_000_000,
        );
        let err2 = resolve_model_with_env(
            &dir,
            None,
            None,
            None,
            CommandKind::Clone,
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap_err();
        assert_eq!(err2.code, 2);
        assert!(err2.message.contains("voxcpm2-Q4_K.gguf"));
        assert!(err2.message.contains("qwen-talker-1.7b-base-Q4_K_M.gguf"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_interactive_selection_and_download_offer() {
        let dir = make_temp_dir("interactive");
        let mut downloaded = Vec::new();
        {
            let mut dl = |fname: &str, _: &str, _: &str| -> Result<(), String> {
                downloaded.push(fname.to_string());
                write_fake_gguf(&dir.join(fname), "audiocpp.model_spec.family", "voxcpm2", 2_000_000);
                Ok(())
            };
            // Empty dir + interactive choice "1" downloads voxcpm2-Q4_K.gguf
            let mut reader = Cursor::new(b"bad\n1\n".to_vec());
            let res = resolve_model_with_env(
                &dir,
                None,
                None,
                None,
                CommandKind::Style,
                true,
                &mut reader,
                &mut dl,
            )
            .unwrap();
            assert_eq!(res.filename, "voxcpm2-Q4_K.gguf");
        }
        assert!(downloaded.contains(&"voxcpm2-Q4_K.gguf".to_string()));

        // Add second compatible style model and verify interactive pick
        write_fake_gguf(
            &dir.join("qwen-talker-1.7b-voicedesign-Q4_K_M.gguf"),
            "general.architecture",
            "qwen3_tts",
            2_000_000,
        );
        let mut reader2 = Cursor::new(b"2\n".to_vec());
        let mut dl2 = |_: &str, _: &str, _: &str| -> Result<(), String> { Ok(()) };
        let res2 = resolve_model_with_env(
            &dir,
            None,
            None,
            None,
            CommandKind::Style,
            true,
            &mut reader2,
            &mut dl2,
        )
        .unwrap();
        // Sorted filenames: qwen-talker... is [1], voxcpm2-Q4_K.gguf is [2]
        assert_eq!(res2.filename, "voxcpm2-Q4_K.gguf");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_explicit_and_default_model_compatibility() {
        let dir = make_temp_dir("compat");
        write_fake_gguf(
            &dir.join("voxcpm2-Q4_K.gguf"),
            "audiocpp.model_spec.family",
            "voxcpm2",
            2_000_000,
        );
        let mut reader = Cursor::new(Vec::<u8>::new());
        let mut dl = |_: &str, _: &str, _: &str| -> Result<(), String> { Ok(()) };

        // Explicit -S Vivian rejected cleanly with VoxCPM2
        let err = resolve_model_with_env(
            &dir,
            Some("voxcpm2-q4"),
            None,
            None,
            CommandKind::Speak {
                explicit_speaker: true,
                list_speakers: false,
            },
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap_err();
        assert_eq!(err.code, 1);

        // Default model takes priority over multiple installed models
        write_fake_gguf(
            &dir.join("voxcpm2-Q8_0.gguf"),
            "audiocpp.model_spec.family",
            "voxcpm2",
            2_000_000,
        );
        let res = resolve_model_with_env(
            &dir,
            None,
            Some("voxcpm2-q8"),
            None,
            CommandKind::Style,
            false,
            &mut reader,
            &mut dl,
        )
        .unwrap();
        assert_eq!(res.filename, "voxcpm2-Q8_0.gguf");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_settings_json_default_roundtrip() {
        let dir = make_temp_dir("settings");
        let p = dir.join("settings.json");
        fs::write(&p, "{\n  \"default_model\": \"\",\n  \"temperature\": 0.9\n}\n").unwrap();
        update_default_model_in_path(&p, "voxcpm2-q4").unwrap();
        let txt = fs::read_to_string(&p).unwrap();
        assert_eq!(
            extract_json_string_field(&txt, "default_model").as_deref(),
            Some("voxcpm2-q4")
        );
        assert!(txt.contains("\"temperature\": 0.9"));
        update_default_model_in_path(&p, "").unwrap();
        let txt2 = fs::read_to_string(&p).unwrap();
        assert_eq!(
            extract_json_string_field(&txt2, "default_model").as_deref(),
            Some("")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
