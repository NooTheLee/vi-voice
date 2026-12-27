"""Phases 9 & 10 — Shared Production Integration & Audio-Driven Subtitle/Timeline Synchronization.

Provides a single reusable integration layer so ALL series (`animal-rank`, `vietnam-history`,
`daily-trend-recap`, `o-cai-game-nay`, and future channels) can opt into Hải Đăng V2 via
environment variables (`VOICE_VERSION=haidung_v2`, `VOICE_PROFILE=...`, `VOICE_QUALITY_MODE=...`)
or explicit function arguments, while preserving 100% backward compatibility with Hải Đăng V1.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .config import (
    LOCKED_MODEL_REVISION,
    LOCKED_SPEAKER_NAME,
    MANDATORY_AI_DISCLOSURE,
    NATIVE_SAMPLE_RATE,
    VoiceEngineConfig,
    compute_voice_cache_key,
    normalize_voice_version,
)
from .director import strip_all_control_tags
from .mastering import MasteringConfig, master_voice_stem
from .profiles import get_profile
from .prosody import load_pronunciation_dictionary, normalize_for_speech, phonemize_preserving_intonation
from .runtime import HaiDangVoiceEngine, SynthesisResult


def format_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000.0))
    hh, rem = divmod(ms, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, mmm = divmod(rem, 1_000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"


def format_vtt_time(sec: float) -> str:
    return format_srt_time(sec).replace(",", ".")


def build_subtitles_from_timings(
    timings: List[Dict[str, Any]],
    *,
    total_duration_s: Optional[float] = None,
    reading_tail_s: float = 0.08,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Generate fresh non-overlapping subtitle cues, UTF-8 NFC SRT, and VTT strictly from actual audio timings.

    Never reuses outdated V1 timestamps and always preserves displayed subtitle text
    (including original numbers/English spelling and intentional wordplay) cleanly stripped of control tags.
    """
    cues: List[Dict[str, Any]] = []
    for i, item in enumerate(timings):
        sub_txt = strip_all_control_tags(item.get("subtitle_text") or item.get("text") or "")
        if not sub_txt:
            continue
        t0 = float(item["start_s"])
        t1_raw = float(item["end_s"]) + reading_tail_s
        nxt_t0 = float(timings[i + 1]["start_s"]) if i + 1 < len(timings) else (total_duration_s or (t1_raw + 0.05))
        cap = min(t1_raw, nxt_t0 - 0.02)
        if total_duration_s is not None:
            cap = min(cap, total_duration_s - 0.02)
        t1 = max(t0 + 0.14, round(cap, 4))
        cues.append({
            "id": len(cues) + 1,
            "chunk_id": item.get("chunk_id", f"C{i+1:03d}"),
            "start_s": round(t0, 4),
            "end_s": t1,
            "text": unicodedata.normalize("NFC", sub_txt),
        })

    srt_blocks = [
        f"{c['id']}\n{format_srt_time(c['start_s'])} --> {format_srt_time(c['end_s'])}\n{c['text']}\n"
        for c in cues
    ]
    vtt_blocks = ["WEBVTT", ""] + [
        f"{format_vtt_time(c['start_s'])} --> {format_vtt_time(c['end_s'])}\n{c['text']}\n"
        for c in cues
    ]
    return cues, "\n".join(srt_blocks), "\n".join(vtt_blocks)


class SharedBeatSynthesizer:
    """Drop-in per-beat synthesizer for channel engines (`animal-rank`, `vietnam-history`, `daily-trend-recap`).

    Guarantees:
      - Strictly locked speaker `'Hải Đăng'` and native speed `1.00` (Gate D compliant).
      - Distinct V2 cache key (`haidung_v2` NEVER collides with V1 `beatHash`!).
      - Preserves channel pronunciation overrides alongside the shared V2 pronunciation dictionary.
      - Falls back cleanly to V1 beat synthesis if V2 fails QC recovery, logging the reason.
    """

    def __init__(
        self,
        *,
        voice_version: str = "haidung_v2",
        voice_profile: str = "storytelling",
        quality_mode: str = "quality",
        mastering_preset: str = "auto",
        threads: int = 3,
        extra_pronunciation_dict: Optional[Dict[str, Any]] = None,
        enable_auto_qc: bool = True,
        enable_asr_qc: bool = True,
        enable_mastering: bool = False,  # Per-beat raw mastering off; master full narration stem once!
        fallback_to_v1: bool = True,
    ) -> None:
        self.cfg = VoiceEngineConfig(
            voice_version=normalize_voice_version(voice_version),
            voice_profile=voice_profile,
            quality_mode=quality_mode,
            mastering_preset=mastering_preset,
            fallback_version="haidung_v1" if fallback_to_v1 else "none",
            threads=threads,
            enable_auto_qc=enable_auto_qc,
            enable_asr_qc=enable_asr_qc,
            enable_mastering=enable_mastering,
            extra_pronunciation_dict=extra_pronunciation_dict,
        )
        self.engine = HaiDangVoiceEngine(self.cfg)
        self.profile = get_profile(self.cfg.voice_profile)
        self.pdict = load_pronunciation_dictionary(extra_dict=extra_pronunciation_dict)

    def compute_beat_hash(
        self,
        *,
        beat_text: str,
        emotion: Optional[str] = None,
        temp: Optional[float] = None,
        extra_salt: str = "",
    ) -> str:
        spoken = normalize_for_speech(beat_text, self.pdict)
        ph = phonemize_preserving_intonation(spoken)
        return compute_voice_cache_key(
            voice_version=self.cfg.voice_version,
            speaker_name=LOCKED_SPEAKER_NAME,
            model_revision=LOCKED_MODEL_REVISION,
            profile=self.cfg.voice_profile,
            quality_mode=self.cfg.quality_mode,
            spoken_text=spoken,
            phonemes=ph,
            inference_params={
                "emotion": emotion or "",
                "temp": temp,
                "salt": extra_salt,
                "style_token_id": self.profile.get("backbone_style_token_id", 16),
            },
            mastering_params={"preset": self.cfg.mastering_preset},
        )

    def synthesize_beat(
        self,
        beat_text: str,
        *,
        beat_id: str = "B001",
        emotion: Optional[str] = None,
        temperature: Optional[float] = None,
        extra_pronunciation_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Synthesize one channel beat at 48 kHz float32 using Hải Đăng V2/V2.1 with Gate-D-compatible metadata."""
        txt = unicodedata.normalize("NFC", str(beat_text or "").strip())
        if emotion and not txt.startswith("["):
            txt = f"[{emotion}] {txt}"

        res: SynthesisResult = self.engine.synthesize(
            txt,
            voice_version=self.cfg.voice_version,
            voice_profile=self.cfg.voice_profile,
            quality_mode=self.cfg.quality_mode,
            mastering_preset=self.cfg.mastering_preset,
            tag=beat_id,
            enable_mastering=False,       # Master full narration_master.wav once to avoid per-beat pumping!
            enable_qc_rerank=self.cfg.enable_auto_qc,
            enable_self_conditioning=False,
            temperature_override=temperature,
            use_cache=False,              # Channel owns per-beat atomic WAV cache via beatHash
            evaluate_full_qc=False,
            extra_pronunciation_dict=extra_pronunciation_dict,
        )
        arr = res.raw_audio.astype(np.float32)
        used_fb = len(res.fallbacks) > 0
        c0 = res.chunks_meta[0] if res.chunks_meta else {}
        ver_label = "Hải Đăng V2.1 Natural Expression" if self.cfg.voice_version == "haidung_v21" else "Hải Đăng V2 Expressive Local Engine"
        meta = {
            "voice": LOCKED_SPEAKER_NAME,
            "voiceVersion": "haidung_v1_fallback" if used_fb else self.cfg.voice_version,
            "voiceProfile": self.cfg.voice_profile,
            "qualityMode": self.cfg.quality_mode,
            "masteringPreset": self.cfg.mastering_preset,
            "engine": f"VieNeu-TTS-v3-Turbo ({ver_label})",
            "modelRevision": LOCKED_MODEL_REVISION,
            "speed": 1.0,
            "wsolaBypassed": True,
            "selectedSeed": c0.get("seed", 0),
            "styleTokenId": c0.get("style_token_id", self.profile.get("backbone_style_token_id", 16)),
            "temperature": c0.get("temperature", temperature or self.profile["sampling"]["temperature"]),
            "trimmedDurS": round(len(arr) / float(NATIVE_SAMPLE_RATE), 4),
            "attemptsTotal": sum(int(cm.get("tries_used", 1)) for cm in res.chunks_meta) or 1,
            "usedV1Fallback": used_fb,
            "fallbacks": res.fallbacks,
            "chunkCount": len(res.chunks_meta),
            "qc": c0.get("qc", {}),
            # Gate D compatibility field (`sliceMeta.ok` required by animal-rank/lib/gates.py)
            "sliceMeta": {
                "ok": True,
                "mode": f"{self.cfg.voice_version}_direct_intonation_preserving" if not used_fb else "haidung_v1_carrier_fallback",
            },
        }
        return arr, meta

    def master_narration_stem(
        self,
        narration_mono: np.ndarray,
        *,
        target_lufs: float = -18.0,
        mastering_preset: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply voice mastering to a continuous narration_master.wav stem (V2.1 defaults to transparent 'natural' preset)."""
        mp = mastering_preset or self.cfg.mastering_preset
        m_cfg = MasteringConfig.from_profile_dict(
            self.profile.get("mastering"),
            target_lufs=target_lufs,
            preset_override=mp if mp in ("natural", "minimal") else None,
        )
        return master_voice_stem(narration_mono, sr=NATIVE_SAMPLE_RATE, cfg=m_cfg)


def synthesize_script_for_pipeline(
    script_text: str,
    out_dir: Path,
    *,
    episode_id: str = "ep_v2",
    voice_version: Optional[str] = None,
    voice_profile: Optional[str] = None,
    quality_mode: Optional[str] = None,
    mastering_preset: Optional[str] = None,
    target_lufs: float = -16.0,
    fps: int = 30,
    extract_word_timestamps: bool = True,
    extra_pronunciation_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """End-to-end reusable pipeline artifact emitter: WAV master + raw WAV + SRT + VTT + audio-locked manifest."""
    cfg = VoiceEngineConfig.from_env({
        "voice_version": voice_version or "haidung_v2",
        "voice_profile": voice_profile or "storytelling",
        "quality_mode": quality_mode or "quality",
        "mastering_preset": mastering_preset or "auto",
        "extra_pronunciation_dict": extra_pronunciation_dict,
    })
    engine = HaiDangVoiceEngine(cfg)
    res = engine.synthesize(
        script_text,
        voice_version=cfg.voice_version,
        voice_profile=cfg.voice_profile,
        quality_mode=cfg.quality_mode,
        mastering_preset=cfg.mastering_preset,
        tag=episode_id,
        target_lufs=target_lufs,
        evaluate_full_qc=True,
        extract_word_timestamps=extract_word_timestamps,
    )

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    master_wav = out_dir / "narration_master.wav"
    raw_wav = out_dir / "narration_raw.wav"
    sf.write(str(master_wav), res.audio.astype(np.float32), res.sample_rate, subtype="PCM_24")
    sf.write(str(raw_wav), res.raw_audio.astype(np.float32), res.sample_rate, subtype="PCM_24")

    cues, srt_txt, vtt_txt = build_subtitles_from_timings(res.chunk_timings, total_duration_s=res.duration_s)
    srt_p = out_dir / "subtitles.vi.srt"
    vtt_p = out_dir / "subtitles.vi.vtt"
    srt_p.write_text(srt_txt, encoding="utf-8")
    vtt_p.write_text(vtt_txt, encoding="utf-8")

    total_frames = int(round(res.duration_s * fps))
    manifest = {
        "schema_version": "2.0.0",
        "episode_id": episode_id,
        "voice_version": res.voice_version,
        "voice_profile": res.voice_profile,
        "quality_mode": res.quality_mode,
        "speaker_name": LOCKED_SPEAKER_NAME,
        "ai_disclosure": MANDATORY_AI_DISCLOSURE,
        "sample_rate_hz": res.sample_rate,
        "fps": fps,
        "duration_s": res.duration_s,
        "frame_count": total_frames,
        "narration_master_wav": str(master_wav),
        "narration_raw_wav": str(raw_wav),
        "subtitles_srt": str(srt_p),
        "subtitles_vtt": str(vtt_p),
        "cues": cues,
        "chunk_timings": res.chunk_timings,
        "word_timestamps": res.word_timestamps,
        "qc_summary": res.qc_summary,
        "mastering_report": res.mastering_report,
        "fallbacks": res.fallbacks,
    }
    manifest_p = out_dir / "voice_manifest_v2.json"
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
