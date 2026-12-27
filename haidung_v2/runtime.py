"""Phase 5 — Shared Hải Đăng V1/V2 Local Inference Runtime (VieNeu-TTS-v3-Turbo).

Provides:
  - Process-wide cached offline VieNeu-TTS v3 Turbo ONNX model singleton (zero redundant reloads)
  - Faithful Hải Đăng V1 baseline synthesis (`synthesize_v1`) preserved as immutable fallback
  - Hải Đăng V2 expressive synthesis (`synthesize_v2`) combining:
      * Smart Voice Director (`director.py`)
      * Advanced Vietnamese Prosody Engine (`prosody.py`)
      * Config-driven Voice Profiles (`profiles.py`)
      * Direct intonation-preserving phonemization (`punc_norm=False`)
      * Verified backbone style tokens (`16`/`17`/`18`) & optional self-conditioned prosodic ref_codes
      * Fast mode (single-pass + bounded QC retry) & Quality mode (bounded multi-candidate ranking on
        expressive/difficult chunks only — never wasteful on simple segments!)
      * Version-isolated disk caching (V2 NEVER reuses V1 cached audio)
      * Conservative voice-stem mastering (`mastering.py`) with raw audio preserved
      * Logged automatic fallback to Hải Đăng V1 if any V2 chunk fails bounded recovery
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .config import (
    DEFAULT_CACHE_ROOT,
    LOCKED_MODEL_REVISION,
    LOCKED_SPEAKER_NAME,
    NATIVE_SAMPLE_RATE,
    VENDOR_ROOT,
    VoiceEngineConfig,
    compute_voice_cache_key,
    normalize_voice_version,
    resolve_vieneu_snapshot,
)
from .director import DirectedSegment, direct_script, strip_all_control_tags
from .mastering import MasteringConfig, apply_micro_fades, master_voice_stem, match_loudness_linear
from .profiles import ProsodicRefBank, get_profile
from .prosody import (
    SynthesisChunk,
    build_synthesis_chunks,
    join_chunks_with_adaptive_pauses,
    load_pronunciation_dictionary,
    phonemize_preserving_intonation,
)
from .qc import QCEvaluation, evaluate_segment_qc, transcribe_audio_offline


# ---------------------------------------------------------------------------
# Process-wide Offline Model Singleton
# ---------------------------------------------------------------------------

_MODEL_POOL: Dict[Tuple[str, int, str], Dict[str, Any]] = {}


def load_shared_vieneu(
    *,
    vendor_root: Path = VENDOR_ROOT,
    threads: int = 4,
    finetuned_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and cache the offline VieNeu-TTS v3 Turbo ONNX model + canonical Hải Đăng preset."""
    vr = Path(vendor_root).resolve()
    ckpt_key = str(Path(finetuned_checkpoint).resolve()) if finetuned_checkpoint else "base_onnx_int8"
    pool_key = (str(vr), max(1, min(8, int(threads))), ckpt_key)
    if pool_key in _MODEL_POOL:
        return _MODEL_POOL[pool_key]

    py_dir = vr / "py"
    hf_cache = vr / "hf_cache"
    snap = resolve_vieneu_snapshot(vr)

    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))

    from vieneu import Vieneu  # type: ignore

    # Note: If a merged fine-tuned ONNX checkpoint directory exists, load it cleanly;
    # otherwise fail loudly if user passed an invalid checkpoint path instead of faking it.
    if finetuned_checkpoint:
        cp = Path(finetuned_checkpoint)
        onnx_sub = cp / "onnx_int8" if (cp / "onnx_int8").is_dir() else cp
        if not (onnx_sub / "vieneu_prefill.onnx").is_file():
            raise FileNotFoundError(
                f"Fine-tuned checkpoint '{finetuned_checkpoint}' does not contain ONNX inference graphs "
                f"(vieneu_prefill.onnx). Export ONNX or omit finetuned_checkpoint to use base Hải Đăng."
            )
        backbone_repo = str(cp)
        onnx_dir = str(onnx_sub)
    else:
        backbone_repo = str(snap)
        onnx_dir = str(snap / "onnx_int8")

    t0 = time.perf_counter()
    model = Vieneu(
        mode="v3turbo",
        device="cpu",
        backend="onnx",
        threads=pool_key[1],
        precision="int8",
        backbone_repo=backbone_repo,
        onnx_dir=onnx_dir,
    )
    preset = model.get_preset_voice(LOCKED_SPEAKER_NAME)
    load_s = round(time.perf_counter() - t0, 3)

    ctx = {
        "model": model,
        "engine": model.engine,
        "preset": preset,
        "speaker_emb": np.asarray(preset["speaker_emb"], dtype=np.float32),
        "canonical_codes": np.asarray(preset["codes"], dtype=np.int64),
        "snapshot_dir": str(snap),
        "model_revision": snap.name,
        "load_time_s": load_s,
        "ref_bank": ProsodicRefBank(),
    }
    _MODEL_POOL[pool_key] = ctx
    return ctx


# ---------------------------------------------------------------------------
# Faithful Hải Đăng V1 Baseline Implementation (Preserved & Reusable Fallback)
# ---------------------------------------------------------------------------

V1_CARRIER = "Được rồi. "


def _v1_det_seed(tag: str, idx: int, attempt: int) -> int:
    h = hashlib.sha256(f"haidung-v1:{tag}:{idx}".encode("utf-8")).digest()
    base = 10000 + (int.from_bytes(h[:4], "big") % 820_000)
    return int((base + attempt * 151) % (2**31 - 1))


def _v1_find_silence_runs(x: np.ndarray, thr_db: float = -36.0, min_ms: int = 80, sr: int = NATIVE_SAMPLE_RATE) -> List[Tuple[int, int]]:
    win = int(round(sr * 0.010))
    nw = len(x) // win
    if nw == 0:
        return []
    rms = np.sqrt(np.mean(x[: nw * win].reshape(nw, win) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    q = np.where(db < thr_db)[0]
    if len(q) == 0:
        return []
    runs = np.split(q, np.where(np.diff(q) > 1)[0] + 1)
    mw = max(2, min_ms // 10)
    return [(int(r[0]) * 10, (int(r[-1]) + 1) * 10) for r in runs if len(r) >= mw]


def _v1_trim_tail(x: np.ndarray, pad_ms: float = 28.0, fade_out_ms: float = 10.0, sr: int = NATIVE_SAMPLE_RATE) -> np.ndarray:
    win = int(round(sr * 0.010))
    nw = max(1, len(x) // win)
    rms = np.sqrt(np.mean(x[: nw * win].reshape(nw, win) ** 2, axis=1))
    act = np.where(rms > 10.0 ** (-49.0 / 20.0))[0]
    if len(act) == 0:
        return x
    i1 = min(len(x), int((act[-1] + 1) * win) + int(round(pad_ms / 1000.0 * sr)))
    out = x[:i1].copy()
    fo = min(int(fade_out_ms / 1000.0 * sr), len(out) // 8)
    if fo > 1:
        out[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))
    return out


def _v1_strip_carrier(x: np.ndarray, allow_relaxed: bool = False, pre_roll_ms: int = 65, sr: int = NATIVE_SAMPLE_RATE) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    total_ms = len(x) / float(sr) * 1000.0
    passes = [("strict_wide", (410, 560), [(-36.0, 120), (-34.0, 120), (-32.0, 110)])]
    if allow_relaxed:
        passes.append(("relaxed_safe", (385, 620), [(-36.0, 95), (-32.0, 80), (-28.0, 65)]))
    for mode_name, (lo_ms, hi_ms), thrs in passes:
        for thr, mm in thrs:
            runs = _v1_find_silence_runs(x, thr, mm, sr=sr)
            cands = [r for r in runs if lo_ms <= r[0] <= hi_ms and (r[1] - r[0]) >= mm and r[1] < (total_ms - 180.0)]
            if cands:
                r0, r1 = cands[0]
                cut_ms = max(r0 + 25, r1 - pre_roll_ms)
                out = _v1_trim_tail(x[int(round(cut_ms / 1000.0 * sr)) :].copy(), sr=sr)
                fi = min(int(0.006 * sr), len(out) // 12)
                if fi > 1:
                    out[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
                return out, {"ok": True, "mode": mode_name, "gap_ms": [r0, r1], "cut_ms": cut_ms}
    return None, {"ok": False}


def synthesize_v1_sentence(
    ctx: Dict[str, Any],
    sentence_text: str,
    *,
    tag: str = "v1",
    index: int = 0,
    temperature: float = 0.80,
    max_attempts: int = 12,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Faithfully replicate Hải Đăng V1 per-sentence synthesis (carrier prefix + punc_norm=True + valley slice)."""
    model = ctx["model"]
    preset = ctx["preset"]
    clean = strip_all_control_tags(sentence_text)
    full_txt = V1_CARRIER + clean
    words_n = max(1, len(clean.split()))
    min_exp = max(0.22, words_n * 0.11)
    max_exp = max(7.5, words_n * 0.52)

    for att in range(max_attempts):
        seed = _v1_det_seed(tag, index, att)
        np.random.seed(seed)
        raw = np.asarray(
            model.infer(
                text=full_txt,
                voice=preset,
                temperature=temperature,
                top_k=25,
                top_p=0.95,
                repetition_penalty=1.2,
                repetition_window=64,
                max_new_frames=200,
                max_chars=256,
                batch_size=1,
            ),
            dtype=np.float64,
        ).reshape(-1)
        cut, cmeta = _v1_strip_carrier(raw, allow_relaxed=(att >= 5))
        if cut is None:
            continue
        dur = len(cut) / float(NATIVE_SAMPLE_RATE)
        pk = float(np.max(np.abs(cut))) if len(cut) else 0.0
        if pk > 0.794:
            cut = cut * (0.74 / pk)
        if min_exp <= dur <= max_exp:
            return cut.astype(np.float32), {"seed": seed, "attempts": att + 1, "sliceMeta": cmeta, "dur_s": round(dur, 4)}

    # Last-resort clean direct synthesis if carrier valley didn't match (still Hải Đăng V1)
    np.random.seed(_v1_det_seed(tag, index, 99))
    raw = np.asarray(
        model.infer(text=clean, voice=preset, temperature=temperature, top_k=25, top_p=0.95, repetition_penalty=1.2, batch_size=1),
        dtype=np.float32,
    ).reshape(-1)
    return apply_micro_fades(raw).astype(np.float32), {"seed": _v1_det_seed(tag, index, 99), "attempts": max_attempts + 1, "sliceMeta": {"ok": True, "mode": "direct_fallback"}}


@dataclass
class SynthesisResult:
    audio: np.ndarray
    raw_audio: np.ndarray
    sample_rate: int
    voice_version: str
    voice_profile: str
    quality_mode: str
    speaker_name: str
    duration_s: float
    generation_time_s: float
    rtf: float
    chunk_timings: List[Dict[str, Any]] = field(default_factory=list)
    directed_segments: List[Dict[str, Any]] = field(default_factory=list)
    chunks_meta: List[Dict[str, Any]] = field(default_factory=list)
    qc_summary: Dict[str, Any] = field(default_factory=dict)
    mastering_report: Dict[str, Any] = field(default_factory=dict)
    fallbacks: List[Dict[str, Any]] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    word_timestamps: List[Dict[str, Any]] = field(default_factory=list)

    def to_metadata_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("audio", None)
        d.pop("raw_audio", None)
        return d


# ---------------------------------------------------------------------------
# Unified High-Level Engine
# ---------------------------------------------------------------------------

class HaiDangVoiceEngine:
    """Reusable, backward-compatible local Vietnamese narration engine (Hải Đăng V1 + V2)."""

    def __init__(self, config: Optional[VoiceEngineConfig] = None) -> None:
        self.config = config or VoiceEngineConfig.from_env()
        self._ctx: Optional[Dict[str, Any]] = None
        self.pdict = load_pronunciation_dictionary(extra_dict=self.config.extra_pronunciation_dict)
        self.cache_dir = Path(self.config.cache_dir) if self.config.cache_dir else (DEFAULT_CACHE_ROOT / "chunks")

    def ensure_loaded(self) -> Dict[str, Any]:
        if self._ctx is None:
            self._ctx = load_shared_vieneu(
                vendor_root=Path(self.config.vendor_root),
                threads=self.config.threads,
                finetuned_checkpoint=self.config.finetuned_checkpoint,
            )
        return self._ctx

    def _infer_single_chunk(
        self,
        *,
        phonemes: str,
        style_token_id: int,
        ref_codes: np.ndarray,
        use_ref_codes: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        repetition_window: int,
        max_new_frames: int,
        seed: int,
    ) -> np.ndarray:
        ctx = self.ensure_loaded()
        eng = ctx["engine"]
        np.random.seed(int(seed))
        orig_resolver = eng._resolve_style_id
        eng._resolve_style_id = lambda s=None, _sid=int(style_token_id): _sid
        try:
            wav = eng.infer(
                phonemes=phonemes,
                speaker_emb=ctx["speaker_emb"],
                ref_codes=ref_codes,
                use_ref_codes=use_ref_codes,
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                repetition_window=int(repetition_window),
                max_new_frames=int(max_new_frames),
            )
        finally:
            eng._resolve_style_id = orig_resolver
        arr = np.asarray(wav, dtype=np.float64).reshape(-1)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32)
        pk = float(np.max(np.abs(arr)))
        if pk > 0.88:
            arr = arr * (0.84 / pk)
        return apply_micro_fades(arr, sr=NATIVE_SAMPLE_RATE, fade_in_ms=5.0, fade_out_ms=10.0).astype(np.float32)

    def _cache_paths(self, key: str) -> Tuple[Path, Path]:
        return self.cache_dir / f"{key}.wav", self.cache_dir / f"{key}.json"

    def _synthesize_v1(
        self,
        script_text: str,
        *,
        tag: str = "script",
        target_lufs: float = -16.0,
        evaluate_full_qc: bool = True,
    ) -> SynthesisResult:
        """Execute faithful Hải Đăng V1 baseline: naive punctuation split + carrier prefix + fixed 300ms pause."""
        ctx = self.ensure_loaded()
        t0 = time.perf_counter()
        clean = strip_all_control_tags(script_text)
        # Replicate V1 naive punctuation-based sentence splitting
        raw_paras = [p.strip() for p in re.split(r"\r?\n+", clean) if p.strip()]
        sents: List[Tuple[int, str]] = []
        for pi, para in enumerate(raw_paras):
            for s in re.split(r"(?<=[.!?…])\s+", para):
                s = s.strip()
                if s:
                    sents.append((pi, s))

        wavs: List[np.ndarray] = []
        timings: List[Dict[str, Any]] = []
        cursor = 0.0
        for idx, (pi, sent) in enumerate(sents):
            w, meta = synthesize_v1_sentence(ctx, sent, tag=tag, index=idx, temperature=0.80)
            dur = len(w) / float(NATIVE_SAMPLE_RATE)
            t_start = cursor
            t_end = cursor + dur
            wavs.append(w)
            pause_s = 0.0
            if idx < len(sents) - 1:
                pause_s = 0.48 if sents[idx + 1][0] != pi else 0.30
                wavs.append(np.zeros(int(round(pause_s * NATIVE_SAMPLE_RATE)), dtype=np.float32))
            cursor = t_end + pause_s
            timings.append({
                "chunk_id": f"V1_{idx+1:03d}",
                "paragraph_index": pi,
                "start_s": round(t_start, 4),
                "end_s": round(t_end, 4),
                "duration_s": round(dur, 4),
                "subtitle_text": sent,
                "spoken_text": sent,
                "added_silence_ms": round(pause_s * 1000.0, 1),
                "meta": meta,
            })

        raw_cat = np.concatenate(wavs).astype(np.float32) if wavs else np.zeros(0, dtype=np.float32)
        gen_s = time.perf_counter() - t0
        # Pure linear loudness matching (V1 has no EQ/de-ess/compressor — only scalar gain!)
        matched, lufs_info = match_loudness_linear(raw_cat, sr=NATIVE_SAMPLE_RATE, target_lufs=target_lufs)
        dur_s = len(matched) / float(NATIVE_SAMPLE_RATE)

        qc_dict: Dict[str, Any] = {}
        if evaluate_full_qc and len(matched) > 0:
            qc_ev = evaluate_segment_qc(
                matched,
                clean,
                sr=NATIVE_SAMPLE_RATE,
                speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                canonical_speaker_emb=ctx["speaker_emb"],
                enable_asr=self.config.enable_asr_qc,
                asr_model_size=self.config.asr_model_size,
                is_full_passage=True,
            )
            qc_ev.loudness = {
                "integrated_lufs": lufs_info.get("integrated_lufs", -99.0),
                "true_peak_dbtp": lufs_info.get("true_peak_dbtp", -99.0),
                "lra_lu": lufs_info.get("lra_lu", 0.0),
            }
            qc_dict = qc_ev.to_dict()

        return SynthesisResult(
            audio=matched,
            raw_audio=raw_cat,
            sample_rate=NATIVE_SAMPLE_RATE,
            voice_version="haidung_v1",
            voice_profile="v1_baseline",
            quality_mode="v1_baseline",
            speaker_name=LOCKED_SPEAKER_NAME,
            duration_s=round(dur_s, 4),
            generation_time_s=round(gen_s, 3),
            rtf=round(gen_s / max(dur_s, 0.01), 3),
            chunk_timings=timings,
            qc_summary=qc_dict,
            mastering_report={"mode": "v1_scalar_gain_only", **lufs_info},
        )

    def synthesize(
        self,
        script_text: str,
        *,
        voice_version: Optional[str] = None,
        voice_profile: Optional[str] = None,
        quality_mode: Optional[str] = None,
        mastering_preset: Optional[str] = None,
        tag: str = "script",
        target_lufs: Optional[float] = None,
        enable_mastering: Optional[bool] = None,
        enable_qc_rerank: Optional[bool] = None,
        enable_self_conditioning: bool = False,
        style_token_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
        use_cache: Optional[bool] = None,
        evaluate_full_qc: bool = True,
        eval_asr_model_size: Optional[str] = None,
        extract_word_timestamps: bool = False,
        extra_pronunciation_dict: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        """Synthesize Vietnamese narration with Hải Đăng V1, V2, or V2.1."""
        ver = normalize_voice_version(voice_version or self.config.voice_version)
        if ver == "haidung_v1":
            return self._synthesize_v1(
                script_text,
                tag=tag,
                target_lufs=target_lufs if target_lufs is not None else -16.0,
                evaluate_full_qc=evaluate_full_qc,
            )

        is_v21 = (ver == "haidung_v21")
        ctx = self.ensure_loaded()
        prof_name = str(voice_profile or self.config.voice_profile).strip().lower()
        q_mode = str(quality_mode or self.config.quality_mode).strip().lower()
        if mastering_preset is not None:
            m_preset = str(mastering_preset).strip().lower()
            if m_preset == "auto":
                m_preset = "natural" if is_v21 else "profile"
        else:
            m_preset = "natural" if (is_v21 and self.config.mastering_preset == "profile") else self.config.mastering_preset
        prof = get_profile(prof_name)
        do_master = (False if m_preset == "none" else (self.config.enable_mastering if enable_mastering is None else bool(enable_mastering)))
        do_qc = self.config.enable_auto_qc if enable_qc_rerank is None else bool(enable_qc_rerank)
        do_cache = self.config.cache_enabled if use_cache is None else bool(use_cache)
        pdict = (
            load_pronunciation_dictionary(extra_dict=extra_pronunciation_dict)
            if extra_pronunciation_dict
            else self.pdict
        )

        t0 = time.perf_counter()

        # Phase 2: Smart Voice Director (V2.1 enables natural continuity & organic ellipsis handling)
        directed = direct_script(
            script_text,
            profile_name=prof_name,
            pause_table_ms=prof.get("pauses_ms"),
            enable_native_cues=False,
            natural_continuity=is_v21,
        )
        # Phase 3: Prosody Engine (pronunciation normalization, contextual chunking, intonation-preserving G2P)
        chunks = build_synthesis_chunks(
            directed,
            profile_cfg=prof,
            pdict=pdict,
            style_token_override=style_token_override,
            temperature_override=temperature_override,
            natural_continuity=is_v21,
        )

        # Phase 4: Canonical verified Hải Đăng ref_codes (canonical speaker_emb stays LOCKED!)
        ref_key = str(prof.get("prosodic_ref_key", "canonical"))
        ref_codes = ctx["ref_bank"].get_ref_codes(
            ref_key,
            canonical_codes=ctx["canonical_codes"],
            canonical_speaker_emb=ctx["speaker_emb"],
            engine=ctx["engine"],
            enable_self_conditioning=enable_self_conditioning,
        )
        use_ref_codes = bool(prof.get("use_ref_codes", True))

        chunk_wavs: List[np.ndarray] = []
        chunk_reports: List[Dict[str, Any]] = []
        fallbacks: List[Dict[str, Any]] = []
        cache_hits = 0
        cache_misses = 0

        for idx, ch in enumerate(chunks):
            dyn_max_frames = min(350, max(38, int(len(ch.spoken_text) * 1.75) + 32)) if is_v21 else 240
            inf_params = {
                "style_token_id": ch.style_token_id,
                "use_ref_codes": use_ref_codes,
                "ref_key": ref_key if enable_self_conditioning else "canonical",
                "temperature": ch.temperature,
                "top_k": ch.top_k,
                "top_p": ch.top_p,
                "repetition_penalty": ch.repetition_penalty,
                "repetition_window": ch.repetition_window,
                "max_new_frames": dyn_max_frames,
            }
            ckey = compute_voice_cache_key(
                voice_version=ver,
                speaker_name=LOCKED_SPEAKER_NAME,
                model_revision=ctx["model_revision"],
                profile=prof_name,
                quality_mode=q_mode,
                spoken_text=ch.spoken_text,
                phonemes=ch.phonemes,
                inference_params=inf_params,
                mastering_params={"preset": m_preset} if is_v21 else {},
                checkpoint_id=self.config.finetuned_checkpoint or "base_onnx_int8",
            )
            c_wav, c_meta = self._cache_paths(ckey)
            if do_cache and c_wav.is_file() and c_meta.is_file():
                try:
                    arr_c, sr_c = sf.read(str(c_wav), dtype="float32")
                    if sr_c == NATIVE_SAMPLE_RATE and len(arr_c) > 2400:
                        chunk_wavs.append(arr_c.reshape(-1))
                        chunk_reports.append(json.loads(c_meta.read_text(encoding="utf-8")))
                        cache_hits += 1
                        continue
                except Exception:
                    pass

            cache_misses += 1
            # Bounded candidate pool by mode:
            # - fast:     1 candidate; acoustic/speaker QC first, Whisper ASR + retry ONLY on warning/failure
            # - adaptive: normal chunks -> 1 candidate + fast acoustic/speaker/rate check (escalate ASR only on anomaly);
            #             high-priority chunks (hooks, reveals, questions, dense foreign/numbers) -> up to 2 candidates
            #             with fast smart early-exit if candidate #1 is already near-flawless!
            # - quality:  2 candidates on difficult/expressive chunks, full Whisper ASR
            is_high_prio = (ch.priority_tier == "high")
            if q_mode == "quality" and do_qc and ch.is_difficult_or_expressive:
                base_cands = min(2, self.config.max_candidates)
                max_tries = self.config.max_retries
            elif q_mode == "adaptive" and do_qc:
                base_cands = min(2, self.config.max_candidates) if is_high_prio else 1
                max_tries = min(3, self.config.max_retries)
            else:
                base_cands = 1
                max_tries = self.config.max_retries if do_qc else 1

            best_wav: Optional[np.ndarray] = None
            best_qc: Optional[QCEvaluation] = None
            best_seed = 0
            tries_used = 0
            asr_calls_used = 0

            seed_base = 30000 + (int(ckey[:8], 16) % 700_000)

            for attempt in range(max_tries):
                seed = int((seed_base + attempt * 211) % (2**31 - 1))
                t_eff = ch.temperature if attempt < base_cands else round(max(0.68, ch.temperature - 0.04 * (attempt - base_cands + 1)), 3)
                rc_eff = ref_codes if attempt < max(2, base_cands) else ctx["canonical_codes"]
                st_eff = ch.style_token_id if attempt < max_tries - 1 else 16

                cand_wav = self._infer_single_chunk(
                    phonemes=ch.phonemes,
                    style_token_id=st_eff,
                    ref_codes=rc_eff,
                    use_ref_codes=use_ref_codes,
                    temperature=t_eff,
                    top_k=ch.top_k,
                    top_p=ch.top_p,
                    repetition_penalty=ch.repetition_penalty,
                    repetition_window=ch.repetition_window,
                    max_new_frames=dyn_max_frames,
                    seed=seed,
                )
                tries_used += 1

                if not do_qc:
                    best_wav = cand_wav
                    best_seed = seed
                    break

                if q_mode == "adaptive":
                    # Step 1: Always run ultra-fast acoustic + speaker-encoder QC first (~15 ms)!
                    ev = evaluate_segment_qc(
                        cand_wav,
                        ch.spoken_text,
                        sr=NATIVE_SAMPLE_RATE,
                        speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                        canonical_speaker_emb=ctx["speaker_emb"],
                        enable_asr=False,
                        is_full_passage=False,
                    )
                    # Check acoustic/rate/speaker anomaly for selective ASR escalation
                    n_words = max(1, len(ch.spoken_text.split()))
                    rate_suspicious = (n_words >= 5) and (ev.syllables_per_sec < 3.0 or ev.syllables_per_sec > 6.4)
                    # Escalate to lightweight Whisper ASR (beam=2) ONLY when acoustically passing AND
                    # (high-priority chunk OR rate/acoustic/speaker warning OR retry attempt > 0)
                    need_asr = (
                        self.config.enable_asr_qc
                        and ev.passed
                        and (is_high_prio or rate_suspicious or bool(ev.warnings) or attempt > 0)
                    )
                    if need_asr:
                        ev = evaluate_segment_qc(
                            cand_wav,
                            ch.spoken_text,
                            sr=NATIVE_SAMPLE_RATE,
                            speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                            canonical_speaker_emb=ctx["speaker_emb"],
                            enable_asr=True,
                            asr_model_size=self.config.asr_model_size,
                            asr_beam_size=2,
                            is_full_passage=False,
                        )
                        asr_calls_used += 1
                else:
                    run_chunk_asr = bool(
                        self.config.enable_asr_qc
                        and (q_mode == "quality" or attempt > 0)
                    )
                    ev = evaluate_segment_qc(
                        cand_wav,
                        ch.spoken_text,
                        sr=NATIVE_SAMPLE_RATE,
                        speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                        canonical_speaker_emb=ctx["speaker_emb"],
                        enable_asr=run_chunk_asr,
                        asr_model_size=self.config.asr_model_size,
                        asr_beam_size=3,
                        is_full_passage=False,
                    )
                    if run_chunk_asr:
                        asr_calls_used += 1
                    if self.config.enable_asr_qc and not run_chunk_asr and (not ev.passed or bool(ev.warnings)):
                        ev = evaluate_segment_qc(
                            cand_wav,
                            ch.spoken_text,
                            sr=NATIVE_SAMPLE_RATE,
                            speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                            canonical_speaker_emb=ctx["speaker_emb"],
                            enable_asr=True,
                            asr_model_size=self.config.asr_model_size,
                            asr_beam_size=2,
                            is_full_passage=False,
                        )
                        asr_calls_used += 1

                if best_qc is None or (ev.passed and not best_qc.passed) or (ev.passed == best_qc.passed and ev.composite_score > best_qc.composite_score):
                    best_wav = cand_wav
                    best_qc = ev
                    best_seed = seed

                # Adaptive early-exit:
                # - Normal chunks: accept immediately when acoustically/speaker-healthy with zero warnings (~0.58 RTF).
                # - High-priority chunks: accept Attempt 1 immediately when ASR + speaker + acoustic checks ALL pass cleanly
                #   (zero deletions, zero repetitions, WER <= 0.12, healthy speaker cosine >= 0.78); otherwise draw Candidate #2
                #   (and up to #3 if failing) for multi-candidate reranking!
                if q_mode == "adaptive" and best_qc.passed:
                    cos_ok = (best_qc.speaker_cosine is None) or (best_qc.duration_s < 2.0) or (best_qc.speaker_cosine >= 0.78)
                    wer_ok = (best_qc.wer is None) or (best_qc.wer <= 0.12)
                    del_ok = (best_qc.missing_words_count == 0) and (not best_qc.repeated_phrases)
                    if (not is_high_prio) and (not best_qc.warnings) and cos_ok:
                        break
                    if is_high_prio and tries_used == 1 and cos_ok and wer_ok and del_ok and (not best_qc.warnings):
                        break
                    if tries_used >= base_cands and best_qc.composite_score >= 86.0:
                        break

                # Standard V2 stopping rules
                if q_mode != "adaptive":
                    if tries_used >= base_cands and best_qc.passed and best_qc.composite_score >= 86.0:
                        break
                    if tries_used >= base_cands and best_qc.passed and q_mode == "fast":
                        break

            used_fallback = False
            if best_wav is None or len(best_wav) < 2400 or (do_qc and best_qc is not None and not best_qc.passed and self.config.fallback_version == "haidung_v1"):
                reason = best_qc.issues if best_qc is not None else ["empty_v2_audio"]
                fb_wav, fb_meta = synthesize_v1_sentence(ctx, ch.spoken_text, tag=f"{tag}_{ch.chunk_id}", index=idx)
                fb_ev = evaluate_segment_qc(
                    fb_wav,
                    ch.spoken_text,
                    sr=NATIVE_SAMPLE_RATE,
                    speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                    canonical_speaker_emb=ctx["speaker_emb"],
                    enable_asr=self.config.enable_asr_qc,
                    asr_model_size=self.config.asr_model_size,
                    asr_beam_size=2,
                    is_full_passage=False,
                ) if do_qc else None
                if best_wav is None or len(best_wav) < 2400 or (fb_ev is not None and best_qc is not None and (fb_ev.passed or fb_ev.composite_score > best_qc.composite_score)):
                    best_wav = fb_wav
                    best_qc = fb_ev
                    used_fallback = True
                    fallbacks.append({
                        "chunk_id": ch.chunk_id,
                        "spoken_text": ch.spoken_text,
                        "reason": reason,
                        "fallback_to": "haidung_v1",
                        "v1_meta": fb_meta,
                    })

            assert best_wav is not None
            rep = {
                "chunk_id": ch.chunk_id,
                "cache_key": ckey,
                "voice_version": "haidung_v1_fallback" if used_fallback else ver,
                "speaker": LOCKED_SPEAKER_NAME,
                "profile": prof_name,
                "quality_mode": q_mode,
                "mastering_preset": m_preset,
                "priority_tier": ch.priority_tier,
                "priority_reasons": ch.priority_reasons,
                "style_token_id": ch.style_token_id,
                "temperature": ch.temperature,
                "seed": best_seed,
                "tries_used": tries_used,
                "asr_calls_used": asr_calls_used,
                "used_fallback": used_fallback,
                "spoken_text": ch.spoken_text,
                "subtitle_text": ch.subtitle_text,
                "phonemes": ch.phonemes,
                "emotion": ch.emotion,
                "narrative_purpose": ch.narrative_purpose,
                "qc": best_qc.to_dict() if best_qc is not None else {},
            }
            if do_cache and not used_fallback:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_w = c_wav.with_suffix(".tmp.wav")
                sf.write(str(tmp_w), best_wav.astype(np.float32), NATIVE_SAMPLE_RATE, subtype="PCM_24")
                tmp_w.replace(c_wav)
                c_meta.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

            chunk_wavs.append(best_wav)
            chunk_reports.append(rep)
            if (idx + 1) % 8 == 0:
                gc.collect()

        # Phase 3.2: Silence-aware adaptive pause assembly (V2.1 preserves natural breath cushions!)
        raw_assembled, chunk_timings = join_chunks_with_adaptive_pauses(
            chunk_wavs,
            chunks,
            sr=NATIVE_SAMPLE_RATE,
            apply_gain_contour=True,
            preserve_breaths=is_v21,
        )
        gen_s = time.perf_counter() - t0

        # Phase 8 / V2.1 §5: Mastering (Natural transparent preset for V2.1, profile preset for V2, or linear LUFS match)
        m_cfg = MasteringConfig.from_profile_dict(
            prof.get("mastering"),
            target_lufs=target_lufs,
            preset_override=m_preset if m_preset in ("natural", "minimal") else None,
        )
        if do_master and len(raw_assembled) > 64:
            final_wav, master_rep = master_voice_stem(raw_assembled, sr=NATIVE_SAMPLE_RATE, cfg=m_cfg)
        else:
            final_wav, lin_rep = match_loudness_linear(
                raw_assembled,
                sr=NATIVE_SAMPLE_RATE,
                target_lufs=m_cfg.target_lufs,
            )
            master_rep = {"mode": "bypassed_linear_lufs_match", **lin_rep}

        dur_s = len(final_wav) / float(NATIVE_SAMPLE_RATE)

        # Full-passage QC (supports independent evaluation ASR model e.g. 'medium'!)
        qc_summary: Dict[str, Any] = {}
        word_ts: List[Dict[str, Any]] = []
        clean_full = strip_all_control_tags(script_text)
        eval_asr = eval_asr_model_size or self.config.asr_model_size
        if evaluate_full_qc and len(final_wav) > 0:
            qc_ev = evaluate_segment_qc(
                final_wav,
                clean_full,
                sr=NATIVE_SAMPLE_RATE,
                speaker_encoder_fn=ctx["engine"].extract_speaker_emb,
                canonical_speaker_emb=ctx["speaker_emb"],
                enable_asr=self.config.enable_asr_qc,
                asr_model_size=eval_asr,
                is_full_passage=True,
            )
            post_lufs = master_rep.get("post_lufs") or master_rep
            qc_ev.loudness = {
                "integrated_lufs": float(post_lufs.get("integrated_lufs", -99.0)),
                "true_peak_dbtp": float(post_lufs.get("true_peak_dbtp", -99.0)),
                "lra_lu": float(post_lufs.get("lra_lu", 0.0)),
            }
            qc_summary = qc_ev.to_dict()

        if extract_word_timestamps and len(final_wav) > 0:
            tr_w = transcribe_audio_offline(final_wav, sr=NATIVE_SAMPLE_RATE, model_size=self.config.asr_model_size, word_timestamps=True)
            word_ts = tr_w.get("words") or []

        return SynthesisResult(
            audio=final_wav,
            raw_audio=raw_assembled,
            sample_rate=NATIVE_SAMPLE_RATE,
            voice_version=ver,
            voice_profile=prof_name,
            quality_mode=q_mode,
            speaker_name=LOCKED_SPEAKER_NAME,
            duration_s=round(dur_s, 4),
            generation_time_s=round(gen_s, 3),
            rtf=round(gen_s / max(dur_s, 0.01), 3),
            chunk_timings=chunk_timings,
            directed_segments=[d.to_dict() for d in directed],
            chunks_meta=chunk_reports,
            qc_summary=qc_summary,
            mastering_report=master_rep,
            fallbacks=fallbacks,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            word_timestamps=word_ts,
        )
