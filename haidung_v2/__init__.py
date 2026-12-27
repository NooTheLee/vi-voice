"""Hải Đăng V2 — Expressive Local Vietnamese Voice Engine.

Shared, offline, backward-compatible voice engine built on VieNeu-TTS v3 Turbo
with Smart Voice Director, Advanced Vietnamese Prosody Engine, 8 Voice Profiles,
Automated ASR + Speaker-Embedding QC, Conservative Voice Mastering, and faithful
Hải Đăng V1 fallback.
"""
from __future__ import annotations

from .config import (
    LOCKED_MODEL_REVISION,
    LOCKED_SPEAKER_NAME,
    MANDATORY_AI_DISCLOSURE,
    NATIVE_SAMPLE_RATE,
    VALID_PROFILES,
    VALID_QUALITY_MODES,
    VALID_VOICE_VERSIONS,
    VoiceEngineConfig,
    compute_voice_cache_key,
    normalize_voice_version,
)
from .director import DirectedSegment, direct_script, strip_all_control_tags
from .mastering import MasteringConfig, master_voice_stem, match_loudness_linear
from .profiles import get_profile, list_profiles, load_voice_profiles
from .prosody import (
    SynthesisChunk,
    build_synthesis_chunks,
    load_pronunciation_dictionary,
    normalize_for_speech,
    phonemize_preserving_intonation,
)
from .qc import QCEvaluation, compute_wer_cer, evaluate_segment_qc, transcribe_audio_offline
from .runtime import HaiDangVoiceEngine, SynthesisResult, load_shared_vieneu

__all__ = [
    "DirectedSegment",
    "HaiDangVoiceEngine",
    "LOCKED_MODEL_REVISION",
    "LOCKED_SPEAKER_NAME",
    "MANDATORY_AI_DISCLOSURE",
    "MasteringConfig",
    "NATIVE_SAMPLE_RATE",
    "QCEvaluation",
    "SynthesisChunk",
    "SynthesisResult",
    "VALID_PROFILES",
    "VALID_QUALITY_MODES",
    "VALID_VOICE_VERSIONS",
    "VoiceEngineConfig",
    "build_synthesis_chunks",
    "compute_voice_cache_key",
    "compute_wer_cer",
    "direct_script",
    "evaluate_segment_qc",
    "get_profile",
    "list_profiles",
    "load_pronunciation_dictionary",
    "load_shared_vieneu",
    "load_voice_profiles",
    "master_voice_stem",
    "match_loudness_linear",
    "normalize_for_speech",
    "normalize_voice_version",
    "phonemize_preserving_intonation",
    "strip_all_control_tags",
    "transcribe_audio_offline",
]
