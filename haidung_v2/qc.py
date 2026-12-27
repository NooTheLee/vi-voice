"""Phase 6 — Automatic Voice Quality Control, Vietnamese ASR Evaluation & Speaker Verification.

100% local & offline using:
  - Vendored `speaker_encoder.onnx` (192-d x-vector cosine similarity to canonical Hải Đăng)
  - Locally cached `faster-whisper` (`small`/`medium`) for Vietnamese transcript verification (WER/CER,
    missing/repeated/hallucinated word detection, normalized for Vietnamese numbers/acronyms)
  - Pure NumPy/SciPy acoustic & prosody diagnostics (F0 contour, energy dynamics, pause distribution,
    speech rate, clipping, abrupt truncation, onset cleanliness, boundary clicks, EBU R128 loudness)
"""
from __future__ import annotations

import math
import re
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr

from .config import NATIVE_SAMPLE_RATE, resolve_ffmpeg, resolve_whisper_snapshot


# Lazy offline Whisper singleton (zero repeated model reloads)
_WHISPER_CACHE: Dict[str, Any] = {}


def get_offline_whisper(model_size: str = "small") -> Optional[Any]:
    if model_size in _WHISPER_CACHE:
        return _WHISPER_CACHE[model_size]
    snap = resolve_whisper_snapshot(model_size)
    if snap is None:
        return None
    try:
        from faster_whisper import WhisperModel  # type: ignore

        wm = WhisperModel(str(snap), device="cpu", compute_type="int8", local_files_only=True)
        _WHISPER_CACHE[model_size] = wm
        return wm
    except Exception:
        return None


# Vietnamese number-to-word & pronunciation-equivalent normalizer for fair ASR WER/CER
_DIGIT_MAP = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn",
    "5": "năm", "6": "sáu", "7": "bảy", "8": "tám", "9": "chín",
}

# Disciplined pronunciation-aware & foreign-name alias table for fair ASR transcript matching.
# ONLY maps genuine phonetic/orthographic ASR transcriptions of foreign proper nouns, acronyms,
# and Vietnamese number variants — NEVER weakens validation of real Vietnamese content words,
# missing words, or garbled pronunciations (e.g., 'Yasuo' -> 'số' remains an error!).
_ASR_EQUIV_SUBS: List[Tuple[str, str]] = [
    # Foreign game/lore proper nouns (exact multi-syllable phonetic equivalents observed in Whisper)
    (r"\b(?:da|gia|già|ya|đa|za|ta)\s*(?:su|xu|sùa|zu)\s*(?:ô|o|oh|âu)?\b", "yasuo"),
    (r"\b(?:già\s*sùa|già\s*suô|ya\s*suô|za\s*zu\s*o)\b", "yasuo"),
    (r"\b(?:giô\s*nê|dô\s*nê|yô\s*nê|jone|jonne|zone|zoni|zonay|yonee|yone)\b", "yone"),
    (r"\b(?:ai\s*ô\s*ni\s*a|ai\s*oniya|ai\s*o\s*nia|aeonia|aionia)\b", "ionia"),
    (r"\b(?:nốc\s*xớt|noxus)\b", "noxus"),
    (r"\b(?:ri\s*vừn|riven)\b", "riven"),
    (r"\b(?:đề\s*ma\s*xi\s*a|demacia)\b", "demacia"),
    (r"\b(?:pin\s*tâu\s*vơ|piltover)\b", "piltover"),
    (r"\b(?:a\s*da\s*ka\s*na|azakana)\b", "azakana"),
    (r"\b(?:vi\s*ê\s*gô|viego)\b", "viego"),
    # Foreign/scientific names & places
    (r"\b(?:gờ\s*rin\s*len|grin\s*len)\b", "greenland"),
    (r"\b(?:ga\s*la\s*pa\s*gốt|galápagos)\b", "galapagos"),
    (r"\b(?:bo\s*đờ\s*cô\s*li)\b", "border collie"),
    (r"\b(?:các\s*bon|cac\s*bon|cacbon)\b", "carbon"),
    (r"\b(?:ra\s*đi\s*ô\s*carbon)\b", "radiocarbon"),
    (r"\b(?:gioi\s*xtích|doi\s*tích|gioi\s*tích)\b", "joystick"),
    # Acronyms & tech/platform terms (context-guarded where homophones exist in Vietnamese!)
    (r"\bây\s*ai\b", "ai"),
    (r"\b(?:gi\s*pi\s*iu|g\s*p\s*u)\b", "gpu"),
    (r"\b(?:xi\s*pi\s*iu|c\s*p\s*u)\b", "cpu"),
    (r"\b(?:gi\s*đi\s*pi|g\s*d\s*p)\b", "gdp"),
    (r"\b(?:iu\s*nét\s*cô|iu\s*nét\s*xờ\s*cô|u\s*nét\s*cô)\b", "unesco"),
    (r"\bna\s*sa\b", "nasa"),
    (r"\b(?:ô\s*en\s*en\s*ích|o\s*nít)\b", "onnx"),
    (r"\blúp\b", "lufs"),
    # Context-guarded ASR homophones (ONLY inside unmistakable technical phrase context!)
    (r"\b(âm\s+mười\s+(?:bốn|sáu|tám)|mười\s+(?:bốn|sáu|tám)|chuẩn)\s+(?:lúc|lớp)\b", r"\1 lufs"),
    (r"\b(youtube)\s+shots?\b", r"\1 shorts"),
    (r"\b(facebook|instagram)\s+reel\b", r"\1 reels"),
    (r"\btik\s+tok\b", "tiktok"),
    (r"\b(?:latansi|litency|latenci)\b", "latency"),
    (r"\bthruput\b", "throughput"),
    (r"\bclip\s+bình\b", "clipping"),
    (r"\bhalucination\b", "hallucination"),
    # Units & Vietnamese number reading variants
    (r"\bđộ\s*xê\b|\bđộ\s*c\b", "độ c"),
    (r"\bki\s*lô\s*mét\s*mỗi\s*giờ\b|\bkm\s*h\b", "km h"),
    (r"\bcộng\s*trừ\b", "cộng trừ"),
    (r"\bphần\s*trăm\b", "phần trăm"),
    (r"\bđồng\b", "đồng"),
    (r"\btiếng\s*tư\b", "bốn"),
    (r"\bmốt\b", "một"),
    (r"\blăm\b", "năm"),
    (r"\btư\b", "bốn"),
    (r"\blinh\b|\blẻ\b", "không"),
    (r"\bngàn\b", "nghìn"),
]


def _int_to_vi_simple(n: int) -> str:
    if n < 0:
        return "âm " + _int_to_vi_simple(-n)
    if n < 10:
        return _DIGIT_MAP[str(n)]
    if n < 20:
        rem = n % 10
        if rem == 0:
            return "mười"
        if rem == 5:
            return "mười năm"
        return f"mười {_DIGIT_MAP[str(rem)]}"
    if n < 100:
        t, u = divmod(n, 10)
        base = f"{_DIGIT_MAP[str(t)]} mươi"
        return base if u == 0 else f"{base} {_DIGIT_MAP[str(u)]}"
    if n < 1000:
        h, r = divmod(n, 100)
        base = f"{_DIGIT_MAP[str(h)]} trăm"
        if r == 0:
            return base
        if r < 10:
            return f"{base} không {_DIGIT_MAP[str(r)]}"
        return f"{base} {_int_to_vi_simple(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        base = f"{_int_to_vi_simple(th)} nghìn"
        if r == 0:
            return base
        if r < 100:
            return f"{base} không trăm {_int_to_vi_simple(r)}"
        return f"{base} {_int_to_vi_simple(r)}"
    return " ".join(_DIGIT_MAP.get(ch, ch) for ch in str(n))


def normalize_vi_for_asr_eval(text: str) -> str:
    """Normalize Vietnamese + mixed text so ASR WER/CER measures genuine speech fidelity."""
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    # Strip bracketed director tags if any
    s = re.sub(r"\[[^\]]+\]", " ", s)
    # Normalize common symbols
    s = s.replace("±", " cộng trừ ").replace("≈", " xấp xỉ ").replace("°c", " độ c ").replace("%", " phần trăm ")
    s = re.sub(r"(\d+)\.(\d{3})(?!\d)", r"\1\2", s)  # 50.000 -> 50000
    s = re.sub(r"(\d+)\s*đ\b", r"\1 đồng", s)
    s = re.sub(r"(\d+)\s*km/h\b", r"\1 km h", s)
    s = re.sub(r"(\d+)\s*h\b", r"\1 giờ", s)
    # Dates dd/mm/yyyy
    s = re.sub(
        r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b",
        lambda m: f"{_int_to_vi_simple(int(m.group(1)))} tháng {_int_to_vi_simple(int(m.group(2)))} năm {_int_to_vi_simple(int(m.group(3)))}",
        s,
    )
    # Decimals 7,5 or 28.4
    s = re.sub(
        r"\b(\d+)[,.](\d+)\b",
        lambda m: f"{_int_to_vi_simple(int(m.group(1)))} phẩy {_int_to_vi_simple(int(m.group(2)))}",
        s,
    )
    # Negative numbers
    s = re.sub(r"(?<!\w)-(\d+)\b", lambda m: f"âm {_int_to_vi_simple(int(m.group(1)))}", s)
    # Remaining integers
    s = re.sub(r"\b(\d+)\b", lambda m: _int_to_vi_simple(int(m.group(1))), s)
    # Hyphens to space
    s = s.replace("-", " ").replace("–", " ").replace("—", " ")
    # Remove punctuation
    s = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, repl in _ASR_EQUIV_SUBS:
        s = re.sub(pat, repl, s)
    return re.sub(r"\s+", " ", s).strip()


def _levenshtein(seq_a: List[Any], seq_b: List[Any]) -> Tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) between reference seq_a and hypothesis seq_b."""
    m, n = len(seq_a), len(seq_b)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)  # 0=match, 1=sub, 2=del, 3=ins
    for i in range(1, m + 1):
        dp[i, 0] = i
        bt[i, 0] = 2
    for j in range(1, n + 1):
        dp[0, j] = j
        bt[0, j] = 3
    for i in range(1, m + 1):
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            if ai == seq_b[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
                bt[i, j] = 0
            else:
                sub = dp[i - 1, j - 1] + 1
                dl = dp[i - 1, j] + 1
                ins = dp[i, j - 1] + 1
                best = min(sub, dl, ins)
                dp[i, j] = best
                bt[i, j] = 1 if best == sub else (2 if best == dl else 3)
    subs = dels = inss = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i, j]
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            dels += 1
            i -= 1
        else:
            inss += 1
            j -= 1
    return int(dp[m, n]), subs, dels, inss


def compute_wer_cer(reference_text: str, hypothesis_text: str) -> Dict[str, Any]:
    ref_norm = normalize_vi_for_asr_eval(reference_text)
    hyp_norm = normalize_vi_for_asr_eval(hypothesis_text)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    w_dist, w_sub, w_del, w_ins = _levenshtein(ref_words, hyp_words)
    wer = w_dist / max(1, len(ref_words))

    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    c_dist, _, _, _ = _levenshtein(ref_chars, hyp_chars)
    cer = c_dist / max(1, len(ref_chars))

    # Detect consecutive repeated words/bigrams in hypothesis that are NOT repeated in reference
    rep_words: List[str] = []
    for k in range(1, len(hyp_words)):
        if hyp_words[k] == hyp_words[k - 1]:
            pair = f"{hyp_words[k-1]} {hyp_words[k]}"
            if pair not in ref_norm:
                rep_words.append(pair)
    for k in range(2, len(hyp_words) - 1):
        bg = f"{hyp_words[k-2]} {hyp_words[k-1]}"
        bg2 = f"{hyp_words[k]} {hyp_words[k+1]}"
        if bg == bg2 and f"{bg} {bg2}" not in ref_norm:
            rep_words.append(bg)

    return {
        "ref_normalized": ref_norm,
        "hyp_normalized": hyp_norm,
        "ref_word_count": len(ref_words),
        "hyp_word_count": len(hyp_words),
        "wer": round(float(wer), 4),
        "cer": round(float(cer), 4),
        "substitutions": int(w_sub),
        "deletions": int(w_del),
        "insertions": int(w_ins),
        "repeated_phrases": sorted(set(rep_words)),
    }


def transcribe_audio_offline(
    wav: np.ndarray,
    sr: int = NATIVE_SAMPLE_RATE,
    *,
    model_size: str = "small",
    word_timestamps: bool = False,
    beam_size: int = 3,
) -> Dict[str, Any]:
    wm = get_offline_whisper(model_size)
    if wm is None:
        return {"available": False, "text": "", "words": []}
    mono = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(mono) < int(0.08 * sr):
        return {"available": True, "text": "", "words": []}
    w16 = soxr.resample(mono.astype(np.float32), sr, 16000).astype(np.float32) if sr != 16000 else mono.astype(np.float32)
    segs, info = wm.transcribe(
        w16,
        language="vi",
        beam_size=max(1, int(beam_size)),
        vad_filter=False,
        word_timestamps=word_timestamps,
        condition_on_previous_text=False,
    )
    texts: List[str] = []
    words: List[Dict[str, Any]] = []
    for seg in segs:
        t = seg.text.strip()
        if t:
            texts.append(t)
        if word_timestamps and seg.words:
            for w in seg.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "prob": round(float(getattr(w, "probability", 1.0)), 3),
                })
    return {
        "available": True,
        "text": " ".join(texts).strip(),
        "words": words,
        "language_prob": round(float(getattr(info, "language_probability", 0.0)), 3),
    }


def measure_pitch_stats(wav: np.ndarray, sr: int = NATIVE_SAMPLE_RATE) -> Dict[str, float]:
    """Estimate voiced F0 statistics via normalized autocorrelation (75–320 Hz male narrator range)."""
    mono = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(mono) < int(0.08 * sr):
        return {"f0_median_hz": 0.0, "f0_std_hz": 0.0, "f0_iqr_hz": 0.0, "f0_p90_p10_hz": 0.0, "voiced_frames": 0}
    w16 = soxr.resample(mono.astype(np.float32), sr, 16000) if sr != 16000 else mono
    win = int(0.040 * 16000)
    hop = int(0.015 * 16000)
    min_lag = int(16000 / 320.0)
    max_lag = int(16000 / 75.0)
    f0s: List[float] = []
    for i in range(0, len(w16) - win, hop):
        fr = w16[i : i + win].astype(np.float64)
        rms = float(np.sqrt(np.mean(fr * fr)))
        if rms < 0.012:
            continue
        fr -= np.mean(fr)
        ac = np.correlate(fr, fr, mode="full")[win - 1 :]
        if ac[0] <= 1e-8:
            continue
        seg = ac[min_lag:max_lag]
        pk = int(np.argmax(seg))
        if seg[pk] / ac[0] > 0.55:
            f0s.append(16000.0 / (min_lag + pk))
    if len(f0s) < 3:
        return {"f0_median_hz": 0.0, "f0_std_hz": 0.0, "f0_iqr_hz": 0.0, "f0_p90_p10_hz": 0.0, "voiced_frames": len(f0s)}
    a = np.asarray(f0s, dtype=np.float64)
    return {
        "f0_median_hz": round(float(np.median(a)), 2),
        "f0_std_hz": round(float(np.std(a)), 2),
        "f0_iqr_hz": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
        "f0_p90_p10_hz": round(float(np.percentile(a, 90) - np.percentile(a, 10)), 2),
        "voiced_frames": int(len(a)),
    }


def measure_pause_and_energy_stats(
    wav: np.ndarray,
    sr: int = NATIVE_SAMPLE_RATE,
    *,
    silence_thresh_db: float = -40.0,
) -> Dict[str, Any]:
    mono = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float64).reshape(-1)
    n = len(mono)
    dur = n / float(sr)
    if n < int(0.02 * sr):
        return {
            "duration_s": round(dur, 4),
            "silence_ratio": 1.0,
            "internal_pause_count": 0,
            "internal_pauses_ms": [],
            "pause_median_ms": 0.0,
            "pause_max_ms": 0.0,
            "lead_silence_ms": round(dur * 1000.0, 1),
            "tail_silence_ms": 0.0,
            "active_rms_dbfs": -96.0,
            "energy_dynamic_range_db": 0.0,
            "energy_std_db": 0.0,
            "abrupt_ending_rms_dbfs": -96.0,
            "abrupt_ending": False,
            "onset_click_ratio": 0.0,
        }

    win = int(round(sr * 0.010))  # 10 ms frames
    nw = n // win
    frames = mono[: nw * win].reshape(nw, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    silent_mask = db < silence_thresh_db

    # Active speech bounds
    active_idx = np.flatnonzero(~silent_mask)
    if len(active_idx) == 0:
        lead_ms = round(dur * 1000.0, 1)
        tail_ms = 0.0
        internal_pauses: List[int] = []
    else:
        a0, a1 = int(active_idx[0]), int(active_idx[-1])
        lead_ms = round(a0 * 10.0, 1)
        tail_ms = round((nw - 1 - a1) * 10.0, 1)
        # Find internal silence runs >= 60 ms strictly inside [a0, a1]
        sub_sil = np.flatnonzero(silent_mask[a0 : a1 + 1])
        internal_pauses = []
        if len(sub_sil) > 0:
            runs = np.split(sub_sil, np.where(np.diff(sub_sil) > 1)[0] + 1)
            for r in runs:
                dur_ms = len(r) * 10
                if dur_ms >= 60:
                    internal_pauses.append(int(dur_ms))

    # Active energy stats (20 ms frames for smooth speech envelope)
    win20 = int(round(sr * 0.020))
    nw20 = max(1, n // win20)
    rms20 = np.sqrt(np.mean(mono[: nw20 * win20].reshape(nw20, win20) ** 2, axis=1))
    act20 = rms20[rms20 > 10.0 ** (-38.0 / 20.0)]
    if len(act20) >= 3:
        act20_db = 20.0 * np.log10(act20)
        act_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(act20 ** 2))), 1e-8)))
        edyn_db = float(np.percentile(act20_db, 90) - np.percentile(act20_db, 10))
        estd_db = float(np.std(act20_db))
    else:
        act_rms_db, edyn_db, estd_db = -96.0, 0.0, 0.0

    # Abrupt ending check: high energy in final 15 ms with < 10 ms tail silence
    end_15ms = mono[-min(n, int(0.015 * sr)) :]
    end_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(end_15ms ** 2))), 1e-8)))
    abrupt_ending = bool(tail_ms <= 10.0 and end_rms_db > -24.0)

    # Onset click check: huge first-2ms jump relative to active RMS
    first_2ms_pk = float(np.max(np.abs(mono[: min(n, int(0.002 * sr))])))
    act_rms_lin = 10.0 ** (act_rms_db / 20.0) if act_rms_db > -80 else 0.05
    onset_click_ratio = round(first_2ms_pk / max(act_rms_lin, 1e-4), 3)

    return {
        "duration_s": round(dur, 4),
        "silence_ratio": round(float(np.mean(silent_mask)), 4),
        "internal_pause_count": len(internal_pauses),
        "internal_pauses_ms": internal_pauses,
        "pause_median_ms": round(float(np.median(internal_pauses)), 1) if internal_pauses else 0.0,
        "pause_max_ms": round(float(max(internal_pauses)), 1) if internal_pauses else 0.0,
        "lead_silence_ms": lead_ms,
        "tail_silence_ms": tail_ms,
        "active_rms_dbfs": round(act_rms_db, 2),
        "energy_dynamic_range_db": round(edyn_db, 2),
        "energy_std_db": round(estd_db, 2),
        "abrupt_ending_rms_dbfs": round(end_rms_db, 2),
        "abrupt_ending": abrupt_ending,
        "onset_click_ratio": onset_click_ratio,
    }


def measure_ebur128_wav(wav_path: Path) -> Dict[str, float]:
    ffmpeg = resolve_ffmpeg()
    p = subprocess.run(
        [
            ffmpeg, "-y", "-vn", "-i", str(wav_path),
            "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    m = re.search(r'\{[^{}]*"input_i"[^{}]*\}', p.stderr or "", re.S)
    if not m:
        return {"integrated_lufs": -99.0, "true_peak_dbtp": -99.0, "lra_lu": 0.0}
    import json
    d = json.loads(m.group(0))
    def _f(v: Any, default: float) -> float:
        try:
            x = float(v)
            return x if math.isfinite(x) else default
        except Exception:
            return default
    return {
        "integrated_lufs": round(_f(d.get("input_i"), -99.0), 2),
        "true_peak_dbtp": round(_f(d.get("input_tp"), -99.0), 2),
        "lra_lu": round(_f(d.get("input_lra"), 0.0), 2),
    }


@dataclass
class QCEvaluation:
    passed: bool
    composite_score: float
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duration_s: float = 0.0
    peak_dbfs: float = -96.0
    clipped_samples: int = 0
    has_nan_or_inf: bool = False
    dc_offset: float = 0.0
    syllables_per_sec: float = 0.0
    speaker_cosine: Optional[float] = None
    asr_text: str = ""
    wer: Optional[float] = None
    cer: Optional[float] = None
    missing_words_count: int = 0
    inserted_words_count: int = 0
    repeated_phrases: List[str] = field(default_factory=list)
    pitch: Dict[str, float] = field(default_factory=dict)
    pauses_and_energy: Dict[str, Any] = field(default_factory=dict)
    loudness: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_segment_qc(
    wav: np.ndarray,
    expected_text: str,
    *,
    sr: int = NATIVE_SAMPLE_RATE,
    speaker_encoder_fn: Optional[Any] = None,
    canonical_speaker_emb: Optional[np.ndarray] = None,
    enable_asr: bool = True,
    asr_model_size: str = "small",
    asr_beam_size: int = 3,
    wav_path_for_lufs: Optional[Path] = None,
    is_full_passage: bool = False,
) -> QCEvaluation:
    """Comprehensive automated QC and multi-criteria candidate scoring."""
    xd = np.mean(wav, axis=1) if wav.ndim == 2 else np.asarray(wav, dtype=np.float64).reshape(-1)
    n = len(xd)
    dur = n / float(sr)
    issues: List[str] = []
    warnings: List[str] = []

    if n == 0 or dur < 0.12:
        return QCEvaluation(passed=False, composite_score=0.0, issues=["Empty or ultra-short audio output"], duration_s=round(dur, 4))

    has_nan = bool(np.isnan(xd).any() or np.isinf(xd).any())
    if has_nan:
        return QCEvaluation(passed=False, composite_score=0.0, issues=["Audio contains NaN or Inf"], has_nan_or_inf=True, duration_s=round(dur, 4))

    pk = float(np.max(np.abs(xd)))
    peak_db = round(20.0 * math.log10(max(pk, 1e-12)), 2)
    clipped = int(np.sum(np.abs(xd) >= 0.999))
    dc = round(float(np.mean(xd)), 6)

    if clipped > 0:
        issues.append(f"Audio clipping detected ({clipped} samples >= 0.999)")
    if peak_db < -34.0:
        issues.append(f"Near-silent audio output (peak {peak_db} dBFS)")

    pe = measure_pause_and_energy_stats(xd, sr=sr)
    pitch = measure_pitch_stats(xd, sr=sr)

    # Speaking rate estimation (Vietnamese syllables ≈ whitespace words of normalized text)
    norm_ref = normalize_vi_for_asr_eval(expected_text)
    syl_count = max(1, len(norm_ref.split()))
    active_speech_s = max(0.15, dur * (1.0 - pe["silence_ratio"]))
    sps = round(syl_count / active_speech_s, 2)

    if pe["abrupt_ending"]:
        issues.append(f"Abrupt sentence ending (final 15 ms RMS {pe['abrupt_ending_rms_dbfs']} dBFS)")
    if pe["onset_click_ratio"] > 2.8:
        warnings.append(f"Elevated onset transient ratio ({pe['onset_click_ratio']})")
    if not is_full_passage and pe["pause_max_ms"] > 1250.0:
        issues.append(f"Excessively long internal silence ({pe['pause_max_ms']} ms)")
    elif is_full_passage and pe["pause_max_ms"] > 1800.0:
        issues.append(f"Excessively long silence in passage ({pe['pause_max_ms']} ms)")
    if syl_count >= 5 and (sps < 1.8 or sps > 8.5):
        issues.append(f"Abnormal speaking rate ({sps} syl/s for {syl_count} syllables in {active_speech_s:.2f}s active speech)")

    # Speaker identity verification via OnnxSpeakerEncoder (duration-aware)
    spk_cos: Optional[float] = None
    if speaker_encoder_fn is not None and canonical_speaker_emb is not None and dur >= 0.35:
        try:
            emb = np.asarray(speaker_encoder_fn(xd.astype(np.float32), sr), dtype=np.float32).reshape(-1)
            ref = np.asarray(canonical_speaker_emb, dtype=np.float32).reshape(-1)
            denom = float(np.linalg.norm(emb) * np.linalg.norm(ref))
            if denom > 1e-8:
                spk_cos = round(float(np.dot(emb, ref) / denom), 4)
        except Exception:
            spk_cos = None

    if spk_cos is not None:
        if dur >= 3.5 and spk_cos < 0.72:
            issues.append(f"Speaker identity drift (cos={spk_cos:.3f} < 0.72 on {dur:.2f}s clip)")
        elif dur >= 1.8 and spk_cos < 0.62:
            issues.append(f"Low speaker similarity (cos={spk_cos:.3f} < 0.62 on {dur:.2f}s clip)")
        elif dur >= 3.5 and spk_cos < 0.78:
            warnings.append(f"Moderate speaker similarity (cos={spk_cos:.3f})")

    # Offline Vietnamese ASR check
    asr_text = ""
    wer: Optional[float] = None
    cer: Optional[float] = None
    dels = 0
    inss = 0
    reps: List[str] = []
    if enable_asr and syl_count >= 2:
        tr = transcribe_audio_offline(
            xd.astype(np.float32),
            sr=sr,
            model_size=asr_model_size,
            word_timestamps=False,
            beam_size=asr_beam_size,
        )
        if tr.get("available"):
            asr_text = tr["text"]
            wc = compute_wer_cer(expected_text, asr_text)
            wer = wc["wer"]
            cer = wc["cer"]
            dels = wc["deletions"]
            inss = wc["insertions"]
            reps = wc["repeated_phrases"]
            if reps:
                issues.append(f"Repeated speech detected: {reps[:3]}")
            # Allow slightly looser WER on ultra-short (<4 word) or heavy loanword segments where Whisper mis-transcribes
            wer_hard = 0.55 if syl_count <= 4 else 0.38
            cer_hard = 0.42 if syl_count <= 4 else 0.28
            if wer > wer_hard and cer > cer_hard:
                issues.append(f"High ASR mismatch (WER={wer:.2f}, CER={cer:.2f}, del={dels}, ins={inss})")
            elif dels >= max(3, int(0.28 * syl_count)):
                issues.append(f"Potential missing words ({dels} deletions / {syl_count} ref words)")
            elif inss >= max(4, int(0.35 * syl_count)):
                issues.append(f"Potential hallucinated speech ({inss} insertions / {syl_count} ref words)")
            elif wer > 0.22:
                warnings.append(f"Moderate ASR discrepancy (WER={wer:.2f}, CER={cer:.2f})")

    loudness: Dict[str, float] = {}
    if wav_path_for_lufs is not None and wav_path_for_lufs.is_file():
        loudness = measure_ebur128_wav(wav_path_for_lufs)

    # Multi-criteria candidate ranking score (0..100) matching §10 priority order:
    # 1. Semantic correctness (35 pts)
    # 2. Intelligibility & artifact absence (25 pts)
    # 3. Speaker identity (20 pts)
    # 4. Natural rhythm & prosody expressiveness (15 pts)
    # 5. Audio continuity (5 pts)
    score = 100.0
    if wer is not None and cer is not None:
        sem_err = 0.55 * min(1.0, wer) + 0.45 * min(1.0, cer)
        score -= 35.0 * sem_err
    if reps:
        score -= 18.0
    if clipped > 0:
        score -= 20.0
    if pe["abrupt_ending"]:
        score -= 15.0
    if pe["onset_click_ratio"] > 2.8:
        score -= 6.0
    if syl_count >= 5:
        if sps < 2.2 or sps > 7.2:
            score -= 10.0
        elif not (3.0 <= sps <= 5.8):
            score -= 3.0
    if spk_cos is not None:
        if dur >= 2.0:
            score -= max(0.0, (0.86 - spk_cos) * 55.0)
        else:
            score -= max(0.0, (0.65 - spk_cos) * 20.0)
    # Prosody richness reward/penalty (avoid flat monotone F0 range < 35 Hz on multi-word utterances)
    if dur >= 2.0 and pitch["voiced_frames"] >= 10:
        if pitch["f0_p90_p10_hz"] < 30.0:
            score -= 6.0
        elif pitch["f0_p90_p10_hz"] > 170.0:
            score -= 4.0  # Possible pitch instability/glitch
    if pe["pause_max_ms"] > 1100.0 and not is_full_passage:
        score -= 8.0

    score = round(float(max(0.0, min(100.0, score))), 2)
    passed = len(issues) == 0
    return QCEvaluation(
        passed=passed,
        composite_score=score,
        issues=issues,
        warnings=warnings,
        duration_s=round(dur, 4),
        peak_dbfs=peak_db,
        clipped_samples=clipped,
        has_nan_or_inf=has_nan,
        dc_offset=dc,
        syllables_per_sec=sps,
        speaker_cosine=spk_cos,
        asr_text=asr_text,
        wer=wer,
        cer=cer,
        missing_words_count=dels,
        inserted_words_count=inss,
        repeated_phrases=reps,
        pitch=pitch,
        pauses_and_energy=pe,
        loudness=loudness,
    )
