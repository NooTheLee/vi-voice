"""Unified configuration, path resolution, and version-isolated caching for Hải Đăng V2."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

HAIDUNG_V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = HAIDUNG_V2_ROOT.parent
VENDOR_ROOT = REPO_ROOT / "vendor" / "vieneu-tts"
PRONUNCIATION_DICT_PATH = HAIDUNG_V2_ROOT / "PRONUNCIATION_DICTIONARY.json"
VOICE_PROFILES_PATH = HAIDUNG_V2_ROOT / "VOICE_PROFILES.json"
DEFAULT_CACHE_ROOT = HAIDUNG_V2_ROOT / ".cache"

LOCKED_SPEAKER_NAME = "Hải Đăng"
LOCKED_MODEL_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
LOCKED_MODEL_REVISION = "61b85e3d937fbbacb387714180e8182823512523"
LOCKED_CODEC_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"
DEPRECATED_ALIASES = ("Minh Quân Pro", "Minh Quân")
NATIVE_SAMPLE_RATE = 48000
MANDATORY_AI_DISCLOSURE = "Giọng đọc được tạo bằng AI"

VALID_VOICE_VERSIONS = ("haidung_v1", "haidung_v2", "haidung_v21")
VALID_QUALITY_MODES = ("fast", "adaptive", "quality")
VALID_MASTERING_PRESETS = ("profile", "natural", "minimal", "none")
VALID_PROFILES = (
    "storytelling",
    "conversational",
    "genz",
    "news",
    "dramatic",
    "documentary",
    "mystery",
    "viral_short",
)


def resolve_ffmpeg() -> str:
    local = REPO_ROOT / ".tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if local.is_file():
        return str(local)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # bundled ffmpeg binary, installed by requirements.txt

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return "ffmpeg"


def resolve_ffprobe() -> str:
    local = REPO_ROOT / ".tools" / "ffmpeg" / "bin" / "ffprobe.exe"
    if local.is_file():
        return str(local)
    return shutil.which("ffprobe") or "ffprobe"


def resolve_whisper_snapshot(model_size: str = "small") -> Optional[Path]:
    """Locate an already-cached offline faster-whisper snapshot without network access."""
    candidates = [
        Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{model_size}" / "snapshots",
        REPO_ROOT / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{model_size}" / "snapshots",
    ]
    for snap_root in candidates:
        if snap_root.is_dir():
            snaps = sorted(d for d in snap_root.iterdir() if d.is_dir())
            if snaps:
                return snaps[-1]
    return None


def resolve_vieneu_snapshot(vendor_root: Path = VENDOR_ROOT) -> Path:
    snaps = vendor_root / "hf_cache" / "hub" / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
    if not snaps.is_dir():
        raise FileNotFoundError(f"Missing vendored VieNeu-TTS-v3-Turbo snapshots: {snaps}")
    matched = snaps / LOCKED_MODEL_REVISION
    if matched.is_dir():
        return matched
    dirs = sorted(d for d in snaps.iterdir() if d.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No snapshot found inside {snaps}")
    return dirs[-1]


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or not str(val).strip():
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass
class VoiceEngineConfig:
    """Shared, backward-compatible configuration for Hải Đăng V1/V2."""

    voice_version: str = "haidung_v1"          # Opt-in V2/V2.1: default stays V1 unless explicitly requested
    voice_profile: str = "storytelling"
    quality_mode: str = "quality"              # "fast" | "adaptive" | "quality"
    mastering_preset: str = "auto"             # "auto" ("natural" for v2.1, "profile" for v2) | "natural" | "minimal" | "profile" | "none"
    fallback_version: str = "haidung_v1"       # "haidung_v1" | "none"
    speaker_name: str = LOCKED_SPEAKER_NAME
    finetuned_checkpoint: Optional[str] = None
    enable_auto_qc: bool = True
    enable_asr_qc: bool = True
    asr_model_size: str = "small"
    enable_mastering: bool = True
    max_candidates: int = 3                    # Bounded candidate pool for quality/adaptive mode
    max_retries: int = 3                       # Bounded retry limit for QC-failing segments
    threads: int = 4
    cache_enabled: bool = True
    cache_dir: Optional[str] = None
    preserve_native_speed: bool = True         # Keep 1.00 native tempo (strictly avoids WSOLA/tone distortion)
    vendor_root: str = str(VENDOR_ROOT)
    extra_pronunciation_dict: Optional[Dict[str, Any]] = field(default=None)

    def __post_init__(self) -> None:
        self.voice_version = normalize_voice_version(self.voice_version)
        self.quality_mode = str(self.quality_mode or "quality").strip().lower()
        if self.quality_mode not in VALID_QUALITY_MODES:
            raise ValueError(f"Invalid quality_mode '{self.quality_mode}'; expected one of {VALID_QUALITY_MODES}")
        mp = str(self.mastering_preset or "auto").strip().lower()
        if mp == "auto":
            mp = "natural" if self.voice_version == "haidung_v21" else "profile"
        if mp not in VALID_MASTERING_PRESETS:
            raise ValueError(f"Invalid mastering_preset '{mp}'; expected one of {VALID_MASTERING_PRESETS}")
        self.mastering_preset = mp
        self.voice_profile = str(self.voice_profile or "storytelling").strip().lower()
        if self.voice_profile not in VALID_PROFILES:
            raise ValueError(f"Invalid voice_profile '{self.voice_profile}'; expected one of {VALID_PROFILES}")
        if self.speaker_name in DEPRECATED_ALIASES:
            self.speaker_name = LOCKED_SPEAKER_NAME
        if self.speaker_name != LOCKED_SPEAKER_NAME:
            raise ValueError(
                f"Speaker identity lock violation: '{self.speaker_name}' is not permitted; "
                f"only '{LOCKED_SPEAKER_NAME}' is authorized."
            )
        self.max_candidates = max(1, min(5, int(self.max_candidates)))
        self.max_retries = max(1, min(8, int(self.max_retries)))
        self.threads = max(1, min(8, int(self.threads)))

    @classmethod
    def from_env(cls, overrides: Optional[Dict[str, Any]] = None) -> "VoiceEngineConfig":
        """Build config from environment variables with optional caller overrides."""
        raw: Dict[str, Any] = {
            "voice_version": os.environ.get("VOICE_VERSION", "haidung_v1"),
            "voice_profile": os.environ.get("VOICE_PROFILE", "storytelling"),
            "quality_mode": os.environ.get("VOICE_QUALITY_MODE", "quality"),
            "mastering_preset": os.environ.get("VOICE_MASTERING_PRESET", "auto"),
            "fallback_version": os.environ.get("VOICE_FALLBACK", "haidung_v1"),
            "finetuned_checkpoint": os.environ.get("VOICE_FINETUNED_CHECKPOINT") or None,
            "enable_auto_qc": _env_bool("VOICE_AUTO_QC", True),
            "enable_asr_qc": _env_bool("VOICE_ASR_QC", True),
            "asr_model_size": os.environ.get("VOICE_ASR_MODEL", "small"),
            "enable_mastering": _env_bool("VOICE_MASTERING", True),
            "max_candidates": int(os.environ.get("VOICE_MAX_CANDIDATES", "3")),
            "max_retries": int(os.environ.get("VOICE_MAX_RETRIES", "3")),
            "threads": int(os.environ.get("VOICE_THREADS", "4")),
            "cache_enabled": _env_bool("VOICE_CACHE_ENABLED", True),
            "cache_dir": os.environ.get("VOICE_CACHE_DIR") or None,
        }
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    raw[k] = v
        return cls(**raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_voice_version(version: Optional[str]) -> str:
    v = str(version or "haidung_v1").strip().lower().replace("-", "_").replace(".", "")
    aliases = {
        "v1": "haidung_v1",
        "hai_dang_v1": "haidung_v1",
        "haidang_v1": "haidung_v1",
        "haidung_v1": "haidung_v1",
        "v2": "haidung_v2",
        "hai_dang_v2": "haidung_v2",
        "haidang_v2": "haidung_v2",
        "haidung_v2": "haidung_v2",
        "v21": "haidung_v21",
        "hai_dang_v21": "haidung_v21",
        "haidang_v21": "haidung_v21",
        "haidung_v21": "haidung_v21",
    }
    if v not in aliases:
        raise ValueError(f"Unsupported voice version '{version}'; expected 'haidung_v1', 'haidung_v2', or 'haidung_v21'")
    return aliases[v]


def compute_voice_cache_key(
    *,
    voice_version: str,
    speaker_name: str,
    model_revision: str,
    profile: str,
    quality_mode: str,
    spoken_text: str,
    phonemes: str,
    inference_params: Dict[str, Any],
    mastering_params: Optional[Dict[str, Any]] = None,
    checkpoint_id: Optional[str] = None,
) -> str:
    """Compute a version-isolated SHA-256 cache key so V2 NEVER reuses V1 cached audio."""
    payload = {
        "cacheSchema": "haidung-voice-cache-v2.1",
        "voiceVersion": normalize_voice_version(voice_version),
        "speakerName": speaker_name,
        "modelRevision": model_revision,
        "checkpointId": checkpoint_id or "base_onnx_int8",
        "profile": profile,
        "qualityMode": quality_mode,
        "spokenText": unicodedata.normalize("NFC", spoken_text),
        "phonemes": unicodedata.normalize("NFC", phonemes),
        "inferenceParams": inference_params,
        "masteringParams": mastering_params or {},
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
