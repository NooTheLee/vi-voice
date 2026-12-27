"""Phase 8 — Conservative Professional Voice-Stem Mastering Pipeline for Hải Đăng V2.

Design principles:
  - Preserves Hải Đăng's natural timbre, Vietnamese lexical tones, and natural breaths.
  - Zero pitch shifting, zero aggressive denoising, zero artificial bass boost, zero pumping.
  - Operates natively at 48 kHz float64/float32 and exports lossless PCM_24 WAV masters.
  - Keeps voice-stem mastering strictly separate from final video mix mastering.
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import NATIVE_SAMPLE_RATE, resolve_ffmpeg


@dataclass
class MasteringConfig:
    preset: str = "warm_narrative"
    dc_remove: bool = True
    hpf_hz: float = 72.0
    warmth_db: float = 0.8          # Subtle low-mid warmth @ 180 Hz (Q=0.9), capped <= 1.5 dB
    mud_trim_db: float = -0.7       # Gentle boxiness trim @ 340 Hz (Q=1.2)
    presence_db: float = 0.8        # Natural vocal clarity @ 3000 Hz (Q=1.1), capped <= 1.5 dB
    deess_enable: bool = True
    deess_threshold_dbfs: float = -25.0
    deess_max_cut_db: float = 2.2
    comp_ratio: float = 1.75
    comp_threshold_dbfs: float = -23.0
    comp_knee_db: float = 8.0
    comp_attack_ms: float = 20.0
    comp_release_ms: float = 145.0
    silence_floor_trim: bool = True  # Attenuates dead digital noise floor < -54 dBFS only (preserves breaths!)
    target_lufs: float = -16.0       # Dry voice comparison / stem standard (-18.0 for video mix stems)
    true_peak_ceiling_dbtp: float = -1.5
    fade_in_ms: float = 6.0
    fade_out_ms: float = 12.0

    @classmethod
    def natural(cls, *, target_lufs: float = -16.0, true_peak_ceiling_dbtp: float = -1.5) -> "MasteringConfig":
        """V2.1 Natural Mastering Preset — preserves canonical speaker identity and natural dynamics.

        Empirically derived from 10-variant DSP ablation:
          - Removes DC offset & sub-60 Hz rumble ONLY (zero-phase 2nd-order Butterworth)
          - Disables EQ, compressor (the primary cause of -0.035 speaker cosine loss in V2),
            de-esser, and noise-floor gate (preserves natural breaths and micro-dynamics)
          - Applies clean EBU R128 loudness normalization + 4x oversampled true-peak safety limiter.
        """
        return cls(
            preset="natural",
            dc_remove=True,
            hpf_hz=60.0,
            warmth_db=0.0,
            mud_trim_db=0.0,
            presence_db=0.0,
            deess_enable=False,
            deess_max_cut_db=0.0,
            comp_ratio=1.0,
            silence_floor_trim=False,
            target_lufs=float(target_lufs),
            true_peak_ceiling_dbtp=float(true_peak_ceiling_dbtp),
            fade_in_ms=4.0,
            fade_out_ms=10.0,
        )

    @classmethod
    def minimal(cls, *, target_lufs: float = -18.0, true_peak_ceiling_dbtp: float = -1.5) -> "MasteringConfig":
        """Ultra-transparent stem preset (-18 LUFS default, DC + 45 Hz HPF + safety limiter only)."""
        return cls(
            preset="minimal",
            dc_remove=True,
            hpf_hz=45.0,
            warmth_db=0.0,
            mud_trim_db=0.0,
            presence_db=0.0,
            deess_enable=False,
            deess_max_cut_db=0.0,
            comp_ratio=1.0,
            silence_floor_trim=False,
            target_lufs=float(target_lufs),
            true_peak_ceiling_dbtp=float(true_peak_ceiling_dbtp),
            fade_in_ms=4.0,
            fade_out_ms=10.0,
        )

    @classmethod
    def from_profile_dict(
        cls,
        d: Optional[Dict[str, Any]],
        *,
        target_lufs: Optional[float] = None,
        preset_override: Optional[str] = None,
    ) -> "MasteringConfig":
        po = str(preset_override or "").strip().lower()
        if po == "natural":
            default_tgt = float(d.get("target_lufs", -16.0)) if d else -16.0
            return cls.natural(target_lufs=float(target_lufs if target_lufs is not None else default_tgt))
        if po == "minimal":
            default_tgt = float(d.get("target_lufs", -18.0)) if d else -18.0
            return cls.minimal(target_lufs=float(target_lufs if target_lufs is not None else default_tgt))
        if not d:
            cfg = cls()
        else:
            valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
            cfg = cls(**valid)
        if target_lufs is not None:
            cfg.target_lufs = float(target_lufs)
        # Safety clamps: NEVER allow heavy EQ coloration or aggressive compression
        cfg.warmth_db = float(np.clip(cfg.warmth_db, -1.5, 1.5))
        cfg.mud_trim_db = float(np.clip(cfg.mud_trim_db, -2.0, 0.5))
        cfg.presence_db = float(np.clip(cfg.presence_db, -1.5, 1.5))
        cfg.comp_ratio = float(np.clip(cfg.comp_ratio, 1.0, 2.4))
        cfg.deess_max_cut_db = float(np.clip(cfg.deess_max_cut_db, 0.0, 3.5))
        return cfg


def _peaking_eq_sos(fc: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """RBJ Audio EQ Cookbook peaking biquad returned in SOS format."""
    if abs(gain_db) < 0.02:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * max(0.1, q))
    c = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * c
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * c
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_corrective_eq(x: np.ndarray, sr: int, cfg: MasteringConfig) -> np.ndarray:
    """Gentle zero-phase corrective EQ (each biquad applied at half-gain forward-backward)."""
    y = x.astype(np.float64, copy=True)
    if len(y) < 64:
        return y
    for fc, gdb, q in (
        (180.0, cfg.warmth_db, 0.9),
        (340.0, cfg.mud_trim_db, 1.2),
        (3000.0, cfg.presence_db, 1.1),
    ):
        if abs(gdb) >= 0.05:
            # sosfiltfilt squares magnitude response, so pass gdb / 2.0 for exact target dB!
            sos = _peaking_eq_sos(fc, gdb * 0.5, q, sr)
            y = sosfiltfilt(sos, y)
    return y


def _selective_deess(x: np.ndarray, sr: int, threshold_db: float, max_cut_db: float) -> Tuple[np.ndarray, float]:
    """Frequency-selective split-band de-esser (5.5–9.5 kHz) activating ONLY on sibilant spikes."""
    if max_cut_db <= 0.05 or len(x) < 128:
        return x, 0.0
    sos = butter(2, [5500.0 / (sr * 0.5), 9500.0 / (sr * 0.5)], btype="band", output="sos")
    sib = sosfiltfilt(sos, x)
    rest = x - sib
    hop = max(1, int(round(sr * 0.002)))
    n = len(x)
    pad = (hop - (n % hop)) % hop
    rms = np.sqrt(np.mean(np.pad(sib, (0, pad)).reshape(-1, hop) ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    gr = np.clip((rms_db - threshold_db) * 0.5, 0.0, max_cut_db)
    # Smooth 6 ms release so zero flutter
    a_rel = math.exp(-2.0 / 12.0)
    sm = np.zeros_like(gr)
    cur = 0.0
    for i in range(len(gr)):
        v = float(gr[i])
        cur = v if v > cur else a_rel * cur + (1.0 - a_rel) * v
        sm[i] = cur
    blk_t = (np.arange(len(sm), dtype=np.float64) + 0.5) * hop
    gr_s = np.interp(np.arange(n, dtype=np.float64), blk_t, sm)
    out = rest + sib * np.power(10.0, -gr_s / 20.0)
    return out, round(float(np.max(sm)) if len(sm) else 0.0, 2)


def _soft_knee_compressor(
    x: np.ndarray,
    sr: int,
    *,
    threshold_db: float,
    ratio: float,
    knee_db: float,
    attack_ms: float,
    release_ms: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if ratio <= 1.01 or len(x) < 128:
        return x.copy(), {"max_gr_db": 0.0, "p95_gr_db": 0.0, "active_pct": 0.0}
    hop = max(1, int(round(sr * 0.001)))
    n = len(x)
    pad = (hop - (n % hop)) % hop
    blocks = np.pad(x, (0, pad)).reshape(-1, hop)
    det = 0.60 * np.max(np.abs(blocks), axis=1) + 0.40 * np.sqrt(np.mean(blocks * blocks, axis=1))
    det_db = 20.0 * np.log10(np.maximum(det, 1e-8))

    half_k = knee_db * 0.5
    over = det_db - threshold_db
    gr_t = np.zeros_like(det_db)
    slope = 1.0 - (1.0 / ratio)
    above = over >= half_k
    in_k = (over > -half_k) & (~above)
    gr_t[above] = slope * over[above]
    if knee_db > 1e-6:
        gr_t[in_k] = slope * ((over[in_k] + half_k) ** 2) / (2.0 * knee_db)

    a_att = math.exp(-1.0 / max(0.5, attack_ms))
    a_rel = math.exp(-1.0 / max(1.0, release_ms))
    gr_env = np.zeros_like(gr_t)
    cur = 0.0
    for i in range(len(gr_t)):
        tgt = float(gr_t[i])
        cur = (a_att * cur + (1.0 - a_att) * tgt) if tgt > cur else (a_rel * cur + (1.0 - a_rel) * tgt)
        gr_env[i] = cur

    blk_t = (np.arange(len(gr_env), dtype=np.float64) + 0.5) * hop
    gr_s = np.interp(np.arange(n, dtype=np.float64), blk_t, gr_env)
    y = x * np.power(10.0, -gr_s / 20.0)
    act = gr_env[gr_env > 0.15]
    return y, {
        "max_gr_db": round(float(np.max(gr_env)), 2),
        "p95_gr_db": round(float(np.percentile(gr_env, 95)), 2),
        "active_pct": round(100.0 * len(act) / max(1, len(gr_env)), 2),
    }


def _gentle_silence_floor_clean(x: np.ndarray, sr: int, floor_db: float = -54.0, max_atten_db: float = 10.0) -> np.ndarray:
    """Smoothly attenuates ONLY sub--54 dBFS codec hiss in dead pauses; leaves breaths (-46..-30 dBFS) intact."""
    if len(x) < int(0.05 * sr):
        return x
    hop = max(1, int(round(sr * 0.005)))
    n = len(x)
    pad = (hop - (n % hop)) % hop
    rms = np.sqrt(np.mean(np.pad(x, (0, pad)).reshape(-1, hop) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    # Smooth downward expander below floor_db
    below = np.clip(floor_db - db, 0.0, 20.0)
    atten = np.minimum(max_atten_db, below * 0.7)
    # Very gentle 35 ms attack / 80 ms release so breaths never get clipped
    a_up = math.exp(-5.0 / 35.0)
    a_dn = math.exp(-5.0 / 15.0)
    sm = np.zeros_like(atten)
    cur = 0.0
    for i in range(len(atten)):
        t = float(atten[i])
        cur = (a_up * cur + (1.0 - a_up) * t) if t > cur else (a_dn * cur + (1.0 - a_dn) * t)
        sm[i] = cur
    blk_t = (np.arange(len(sm), dtype=np.float64) + 0.5) * hop
    att_s = np.interp(np.arange(n, dtype=np.float64), blk_t, sm)
    return x * np.power(10.0, -att_s / 20.0)


def _true_peak_limiter(x: np.ndarray, sr: int, ceiling_dbtp: float = -1.5) -> Tuple[np.ndarray, Dict[str, float]]:
    """4x-oversampled lookahead true-peak limiter catching ONLY isolated peaks above ceiling."""
    ceil_lin = float(10.0 ** (ceiling_dbtp / 20.0))
    n = len(x)
    if n < 32:
        return np.clip(x, -ceil_lin, ceil_lin), {"max_limit_gr_db": 0.0, "limited_pct": 0.0}
    os_abs = np.abs(resample_poly(x, 4, 1))
    if len(os_abs) < n * 4:
        os_abs = np.pad(os_abs, (0, n * 4 - len(os_abs)))
    tp_s = np.max(os_abs[: n * 4].reshape(n, 4), axis=1)
    req_g = np.minimum(1.0, ceil_lin / np.maximum(tp_s, 1e-12))

    hop = max(1, int(round(sr * 0.0005)))
    pad = (hop - (n % hop)) % hop
    rg_blk = np.min(np.pad(req_g, (0, pad), constant_values=1.0).reshape(-1, hop), axis=1)
    la_blks = max(1, int(round(0.003 * sr / hop)))
    looked = rg_blk.copy()
    for k in range(1, la_blks + 1):
        looked[:-k] = np.minimum(looked[:-k], rg_blk[k:])

    a_rel = math.exp(-0.5 / 35.0)
    g_env = np.ones_like(looked)
    cur = 1.0
    for i in range(len(looked)):
        t = float(looked[i])
        cur = t if t < cur else (a_rel * cur + (1.0 - a_rel) * t)
        g_env[i] = cur

    blk_t = (np.arange(len(g_env), dtype=np.float64) + 0.5) * hop
    g_s = np.interp(np.arange(n, dtype=np.float64), blk_t, g_env)
    y = x * g_s
    min_g = float(np.min(g_s)) if len(g_s) else 1.0
    return y, {
        "max_limit_gr_db": round(-20.0 * math.log10(max(min_g, 1e-6)), 2),
        "limited_pct": round(100.0 * int(np.sum(g_s < 0.995)) / max(1, n), 3),
    }


def measure_lufs_array(x: np.ndarray, sr: int = NATIVE_SAMPLE_RATE) -> Dict[str, float]:
    """Measure exact EBU R128 integrated loudness and true peak via ffmpeg loudnorm."""
    ffmpeg = resolve_ffmpeg()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        sf.write(str(tmp), np.clip(x, -0.9999, 0.9999).astype(np.float32), sr, subtype="PCM_24")
        p = subprocess.run(
            [
                ffmpeg, "-y", "-vn", "-i", str(tmp),
                "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        m = re.search(r'\{[^{}]*"input_i"[^{}]*\}', p.stderr or "", re.S)
        if not m:
            rms = float(np.sqrt(np.mean(x * x))) if len(x) else 1e-6
            return {"integrated_lufs": round(20.0 * math.log10(max(rms, 1e-8)), 2), "true_peak_dbtp": -2.0, "lra_lu": 0.0}
        import json
        d = json.loads(m.group(0))
        return {
            "integrated_lufs": round(float(d.get("input_i", -20.0)), 2),
            "true_peak_dbtp": round(float(d.get("input_tp", -2.0)), 2),
            "lra_lu": round(float(d.get("input_lra", 0.0)), 2),
        }
    finally:
        tmp.unlink(missing_ok=True)


def apply_micro_fades(x: np.ndarray, sr: int = NATIVE_SAMPLE_RATE, fade_in_ms: float = 6.0, fade_out_ms: float = 12.0) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    fi = min(int(round(fade_in_ms / 1000.0 * sr)), len(y) // 8)
    fo = min(int(round(fade_out_ms / 1000.0 * sr)), len(y) // 8)
    if fi > 1:
        y[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
    if fo > 1:
        y[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))
    return y


def master_voice_stem(
    wav: np.ndarray,
    sr: int = NATIVE_SAMPLE_RATE,
    cfg: Optional[MasteringConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply conservative, transparent voice mastering and return (mastered_float32, report)."""
    c = cfg or MasteringConfig()
    x = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < 64:
        return x.astype(np.float32), {"skipped": True, "reason": "too_short"}

    y = x.copy()
    dc_removed = 0.0
    if c.dc_remove:
        dc_removed = float(np.mean(y))
        y -= dc_removed

    if c.hpf_hz > 15.0:
        sos_hp = butter(2, c.hpf_hz / (sr * 0.5), btype="high", output="sos")
        y = sosfiltfilt(sos_hp, y)

    y = _apply_corrective_eq(y, sr, c)

    deess_cut = 0.0
    if c.deess_enable:
        y, deess_cut = _selective_deess(y, sr, c.deess_threshold_dbfs, c.deess_max_cut_db)

    y, comp_stats = _soft_knee_compressor(
        y,
        sr,
        threshold_db=c.comp_threshold_dbfs,
        ratio=c.comp_ratio,
        knee_db=c.comp_knee_db,
        attack_ms=c.comp_attack_ms,
        release_ms=c.comp_release_ms,
    )

    if c.silence_floor_trim:
        y = _gentle_silence_floor_clean(y, sr)

    y = apply_micro_fades(y, sr=sr, fade_in_ms=c.fade_in_ms, fade_out_ms=c.fade_out_ms)

    pre = measure_lufs_array(y, sr=sr)
    gain_db = float(np.clip(c.target_lufs - pre["integrated_lufs"], -12.0, 14.0))
    y_g = y * (10.0 ** (gain_db / 20.0))
    y_lim, lim_stats = _true_peak_limiter(y_g, sr=sr, ceiling_dbtp=c.true_peak_ceiling_dbtp)
    post = measure_lufs_array(y_lim, sr=sr)

    # One subtle trim pass if limiter nudged LUFS by > 0.35 dB
    delta = c.target_lufs - post["integrated_lufs"]
    if abs(delta) > 0.35 and lim_stats["max_limit_gr_db"] < 3.0:
        gain_db += float(np.clip(delta, -2.5, 2.5))
        y_lim, lim_stats = _true_peak_limiter(
            y * (10.0 ** (gain_db / 20.0)),
            sr=sr,
            ceiling_dbtp=c.true_peak_ceiling_dbtp,
        )
        post = measure_lufs_array(y_lim, sr=sr)

    y_out = apply_micro_fades(y_lim, sr=sr, fade_in_ms=3.0, fade_out_ms=8.0)
    return y_out.astype(np.float32), {
        "config": asdict(c),
        "dc_removed": round(dc_removed, 6),
        "deess_max_cut_db": deess_cut,
        "compressor": comp_stats,
        "true_peak_limiter": lim_stats,
        "makeup_gain_db": round(gain_db, 2),
        "pre_lufs": pre,
        "post_lufs": post,
    }


def match_loudness_linear(wav: np.ndarray, sr: int = NATIVE_SAMPLE_RATE, target_lufs: float = -16.0, ceiling_dbtp: float = -1.2) -> Tuple[np.ndarray, Dict[str, float]]:
    """Loudness-match a dry baseline clip using pure linear gain (+ safety ceiling guard) for fair A/B listening."""
    x = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < 64:
        return x.astype(np.float32), {"gain_db": 0.0}
    pre = measure_lufs_array(x, sr=sr)
    gain_db = float(np.clip(target_lufs - pre["integrated_lufs"], -12.0, 14.0))
    if pre["true_peak_dbtp"] + gain_db > ceiling_dbtp:
        gain_db = ceiling_dbtp - pre["true_peak_dbtp"]
    y = x * (10.0 ** (gain_db / 20.0))
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    ceil_lin = float(10.0 ** (ceiling_dbtp / 20.0))
    if pk > ceil_lin:
        y = y * (ceil_lin / pk)
    post = measure_lufs_array(y, sr=sr)
    return y.astype(np.float32), {"gain_db": round(gain_db, 2), **post}
