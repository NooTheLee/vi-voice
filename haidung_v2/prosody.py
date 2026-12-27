"""Phase 3 — Advanced Vietnamese Prosody Engine for Hải Đăng V2.

Implements:
  3.1 Semantic sentence/clause segmentation & contextual grouping
  3.2 Silence-aware adaptive pause scheduling (measures real model edge silence; zero double silence)
  3.3 Dynamic speaking rhythm & micro-contour assembly (preserves Vietnamese lexical tones!)
  3.4 Unified Vietnamese pronunciation normalization (strict separation of original, spoken, subtitle, annotations)
  3.5 Intonation-preserving direct phonemization (`punc_norm=False` preserves `?` / `!` on short hooks!)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import NATIVE_SAMPLE_RATE, PRONUNCIATION_DICT_PATH
from .director import DirectedSegment, strip_all_control_tags


# ---------------------------------------------------------------------------
# 3.4 Vietnamese Pronunciation Normalization
# ---------------------------------------------------------------------------

_VI_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def number_to_vietnamese(n: int, *, colloquial_four: bool = False) -> str:
    """Convert an integer into natural spoken Northern Vietnamese."""
    if n < 0:
        return "âm " + number_to_vietnamese(-n, colloquial_four=colloquial_four)
    if n < 10:
        return _VI_DIGITS[n]
    if n < 20:
        u = n % 10
        if u == 0:
            return "mười"
        if u == 5:
            return "mười lăm"
        return f"mười {_VI_DIGITS[u]}"
    if n < 100:
        t, u = divmod(n, 10)
        head = f"{_VI_DIGITS[t]} mươi"
        if u == 0:
            return head
        if u == 1:
            return f"{head} mốt"
        if u == 4 and colloquial_four:
            return f"{head} tư"
        if u == 5:
            return f"{head} lăm"
        return f"{head} {_VI_DIGITS[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        head = f"{_VI_DIGITS[h]} trăm"
        if r == 0:
            return head
        if r < 10:
            return f"{head} linh {_VI_DIGITS[r]}"
        return f"{head} {number_to_vietnamese(r, colloquial_four=colloquial_four)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        head = f"{number_to_vietnamese(th)} nghìn"
        if r == 0:
            return head
        if r < 100:
            return f"{head} không trăm {number_to_vietnamese(r, colloquial_four=colloquial_four)}"
        return f"{head} {number_to_vietnamese(r, colloquial_four=colloquial_four)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        head = f"{number_to_vietnamese(m)} triệu"
        if r == 0:
            return head
        return f"{head} {number_to_vietnamese(r, colloquial_four=colloquial_four)}"
    b, r = divmod(n, 1_000_000_000)
    head = f"{number_to_vietnamese(b)} tỷ"
    return head if r == 0 else f"{head} {number_to_vietnamese(r, colloquial_four=colloquial_four)}"


def load_pronunciation_dictionary(
    path: Path = PRONUNCIATION_DICT_PATH,
    extra_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if extra_dict:
        for section in (
            "acronymsAndBrands",
            "gameAndLoreTerms",
            "foreignAndScientificNames",
            "historicalTermsAndNames",
            "colloquialYears",
            "unitsAndSymbols",
            "loanwordsAndNames",
        ):
            if section in extra_dict and isinstance(extra_dict[section], dict):
                tgt = "foreignAndScientificNames" if section == "loanwordsAndNames" else section
                data.setdefault(tgt, {}).update(extra_dict[section])
    return data


def _format_vi_date(match: re.Match) -> str:
    d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= d <= 31 and 1 <= m <= 12):
        return match.group(0)
    d_str = f"mùng {number_to_vietnamese(d)}" if d <= 10 else number_to_vietnamese(d)
    m_str = "tư" if m == 4 else number_to_vietnamese(m)
    y_str = number_to_vietnamese(y, colloquial_four=(y % 10 == 4 and (y % 100) >= 20))
    return f"{d_str} tháng {m_str} năm {y_str}"


def _format_vi_currency_vnd(match: re.Match) -> str:
    raw_num = match.group(1).replace(".", "").replace(",", "")
    if not raw_num.isdigit():
        return match.group(0)
    return f"{number_to_vietnamese(int(raw_num))} đồng"


def _format_vi_decimal(match: re.Match) -> str:
    sign = "âm " if match.group(1) == "-" else ""
    whole = int(match.group(2))
    frac_raw = match.group(3)
    if len(frac_raw) <= 2:
        frac_str = number_to_vietnamese(int(frac_raw)) if not frac_raw.startswith("0") else " ".join(_VI_DIGITS[int(c)] for c in frac_raw)
    else:
        frac_str = " ".join(_VI_DIGITS[int(c)] for c in frac_raw)
    return f"{sign}{number_to_vietnamese(whole)} phẩy {frac_str}"


def normalize_for_speech(
    text: str,
    pdict: Optional[Dict[str, Any]] = None,
    *,
    extra_dict: Optional[Dict[str, Any]] = None,
) -> str:
    """Transform display Vietnamese text into clean spoken TTS form without altering subtitles."""
    d = pdict if pdict is not None else load_pronunciation_dictionary(extra_dict=extra_dict)
    out = strip_all_control_tags(text)
    if not out:
        return ""

    # 1. Dates dd/mm/yyyy
    out = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _format_vi_date, out)

    # 2. Currencies: 50.000đ, 50.000 đ, $100
    out = re.sub(r"\b(\d{1,3}(?:\.\d{3})+|\d+)\s*đ\b", _format_vi_currency_vnd, out)
    out = re.sub(
        r"\$\s*(\d+(?:[.,]\d+)?)",
        lambda m: f"{m.group(1)} đô la",
        out,
    )

    # 3. Colloquial / historical years when preceded by 'năm' or exact dictionary entry
    years = d.get("colloquialYears") or {}
    for yr, spoken in sorted(years.items(), key=lambda kv: len(kv[0]), reverse=True):
        out = re.sub(rf"(?<!\d){re.escape(yr)}(?!\d)", spoken, out)

    # 4. Compound units BEFORE general numbers so 120 km/h, 28,4°C, 24h read naturally
    out = re.sub(r"\b(\d+)\s*h\b", lambda m: f"{number_to_vietnamese(int(m.group(1)))} giờ", out)
    for sym, spoken in sorted((d.get("unitsAndSymbols") or {}).items(), key=lambda kv: len(kv[0]), reverse=True):
        if sym.isalpha() or "/" in sym:
            out = re.sub(rf"(?<!\w){re.escape(sym)}(?!\w)", f" {spoken} ", out)
        else:
            out = out.replace(sym, f" {spoken} ")

    # 5. Decimal numbers with comma (Vietnamese standard: 7,5 / 28,4 / 1,5)
    out = re.sub(r"(?<!\w)(-?)(\d+),(\d+)\b", _format_vi_decimal, out)

    # 6. Negative integers (e.g., -14 LUFS)
    out = re.sub(
        r"(?<!\w)-(\d+)\b",
        lambda m: f"âm {number_to_vietnamese(int(m.group(1)))}",
        out,
    )

    # 7. Thousands-formatted numbers (e.g. 50.000) & standalone integers
    out = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+)\b",
        lambda m: number_to_vietnamese(int(m.group(1).replace(".", ""))),
        out,
    )
    out = re.sub(
        r"\b(\d{1,6})\b",
        lambda m: number_to_vietnamese(int(m.group(1)), colloquial_four=(int(m.group(1)) % 10 == 4 and 20 <= int(m.group(1)) % 100)),
        out,
    )

    # 8. Dictionary overrides (longest key first; skip native English words unless explicitly listed)
    merged_lex: Dict[str, str] = {}
    for sec in ("foreignAndScientificNames", "gameAndLoreTerms", "acronymsAndBrands"):
        for k, v in (d.get(sec) or {}).items():
            merged_lex[k] = v

    for k, v in sorted(merged_lex.items(), key=lambda kv: len(kv[0]), reverse=True):
        # Case-sensitive for all-caps acronyms (AI, GPU, GDP, NASA, UNESCO) so Vietnamese words like 'ai' ('who') are NEVER touched!
        if k.isupper() and len(k) <= 6:
            out = re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", v, out)
        else:
            out = re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", v, out)

    # 9. Clean whitespace while preserving natural Vietnamese punctuation
    out = re.sub(r"\s+([.,!?;:…])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


# ---------------------------------------------------------------------------
# 3.1 Semantic Chunking & Contextual Grouping
# ---------------------------------------------------------------------------

_CONJ_BREAKS = frozenset({
    "nhưng", "nhưng mà", "thế nhưng", "tuy nhiên", "còn", "và", "vì", "nên",
    "khi", "để", "nếu", "mà", "hoặc", "rồi", "sau khi", "trước khi", "bởi vì",
})


@dataclass
class SynthesisChunk:
    """A semantically coherent unit ready for TTS inference."""

    chunk_id: str
    segment_indices: List[int]
    paragraph_index: int
    subtitle_text: str
    spoken_text: str
    phonemes: str
    emotion: str
    narrative_purpose: str
    speaking_pace: str
    energy_level: str
    style_token_id: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    repetition_window: int
    gain_contour_db: float
    pause_after_ms: int
    boundary_after: str
    is_difficult_or_expressive: bool = False
    priority_tier: str = "normal"  # "high" | "normal" for Adaptive Quality Mode
    priority_reasons: List[str] = field(default_factory=list)
    annotations: List[str] = field(default_factory=list)
    emphasis_targets: List[str] = field(default_factory=list)
    sub_sentences: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _split_oversized_sentence(text: str, max_chars: int) -> List[str]:
    """Split a single sentence exceeding max_chars ONLY at natural clause/conjunction boundaries."""
    s = text.strip()
    if len(s) <= max_chars:
        return [s]

    # Prefer splitting after commas/semicolons/colons near midpoint without creating tiny orphan tails
    mid = len(s) // 2
    best_pos = -1
    best_dist = 10**9
    for m in re.finditer(r"[,;:]\s+", s):
        pos = m.end()
        left_len = pos - 1
        right_len = len(s) - pos
        if left_len >= 25 and right_len >= 22 and left_len <= max_chars:
            dist = abs(left_len - mid)
            if dist < best_dist:
                best_dist = dist
                best_pos = pos
    if best_pos != -1:
        return _split_oversized_sentence(s[:best_pos].strip(), max_chars) + _split_oversized_sentence(s[best_pos:].strip(), max_chars)

    # Otherwise split right BEFORE a natural Vietnamese conjunction near midpoint
    words = s.split()
    best_w = -1
    best_d = 10**9
    for i in range(3, len(words) - 3):
        left = " ".join(words[:i])
        if len(left) > max_chars:
            break
        w_low = words[i].lower().strip(",.;:!?")
        prev_low = words[i - 1].lower().strip(",.;:!?")
        # Never split inside a compound number or capitalized proper name pair
        if words[i - 1][0].isupper() and words[i][0].isupper():
            continue
        if w_low in _CONJ_BREAKS and prev_low not in _CONJ_BREAKS:
            d = abs(len(left) - mid)
            if d < best_d:
                best_d = d
                best_w = i
    if best_w == -1:
        # Balanced fallback avoiding capitalized name pairs
        for i in range(3, len(words) - 2):
            left = " ".join(words[:i])
            if len(left) > max_chars:
                break
            if words[i - 1][0].isupper() and words[i][0].isupper():
                continue
            d = abs(len(left) - mid)
            if d < best_d:
                best_d = d
                best_w = i
    if best_w == -1:
        best_w = max(1, len(words) // 2)
    return _split_oversized_sentence(" ".join(words[:best_w]), max_chars) + _split_oversized_sentence(" ".join(words[best_w:]), max_chars)


# ---------------------------------------------------------------------------
# 3.5 Direct Intonation-Preserving Phonemizer (`punc_norm=False`)
# ---------------------------------------------------------------------------

_SEA_NORM: Any = None
_SEA_G2P: Any = None


def _ensure_sea_g2p() -> Tuple[Any, Any]:
    global _SEA_NORM, _SEA_G2P
    if _SEA_NORM is None or _SEA_G2P is None:
        import sys
        from .config import VENDOR_ROOT

        py_dir = str(VENDOR_ROOT / "py")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        from sea_g2p import G2P, Normalizer  # type: ignore

        _SEA_NORM = Normalizer(lang="vi")
        _SEA_G2P = G2P(lang="vi")
    return _SEA_NORM, _SEA_G2P


def phonemize_preserving_intonation(spoken_text: str) -> str:
    """Phonemize normalized Vietnamese spoken text while PRESERVING `?` and `!` on short sentences.

    Fixes VieNeu V1's `punc_norm=True` bug where sentences < 5 words (`Cái gì?`, `Là ai?`, `Khoan đã!`)
    had their trailing `?` / `!` forcibly replaced by `.`, flattening question/exclamation pitch contours.
    """
    norm, g2p = _ensure_sea_g2p()
    txt = unicodedata.normalize("NFC", str(spoken_text or "")).strip()
    if not txt:
        return ""
    # Preserve explicit <|emotion_k|> tokens if present
    if "<|emotion_" in txt:
        parts = re.split(r"(<\|emotion_\d+\|>)", txt)
        out_parts: List[str] = []
        for p in parts:
            if not p or not p.strip():
                continue
            if p.startswith("<|emotion_"):
                out_parts.append(p.strip())
            else:
                n_p = norm.normalize(p.strip(), punc_norm=False)
                ph_p = g2p.convert(n_p, punc_norm=False).strip()
                if ph_p:
                    out_parts.append(ph_p)
        ph = " ".join(out_parts)
    else:
        norm_txt = norm.normalize(txt, punc_norm=False)
        ph = g2p.convert(norm_txt, punc_norm=False).strip()

    # Keep `?` and `!` intact! Only append `.` if NO terminal punctuation exists at all.
    if ph and ph[-1] not in ".!?,;:":
        ph = ph + "."
    return ph


def build_synthesis_chunks(
    directed_segments: List[DirectedSegment],
    *,
    profile_cfg: Dict[str, Any],
    pdict: Optional[Dict[str, Any]] = None,
    extra_dict: Optional[Dict[str, Any]] = None,
    style_token_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    natural_continuity: bool = False,
) -> List[SynthesisChunk]:
    """Group DirectedSegments into semantically fluent SynthesisChunks with full pronunciation & intonation control."""
    dict_obj = pdict if pdict is not None else load_pronunciation_dictionary(extra_dict=extra_dict)
    ch_cfg = profile_cfg.get("chunking") or {}
    target_chars = int(ch_cfg.get("target_chars", 150))
    max_chars = int(ch_cfg.get("max_chars", 215))
    min_chars = int(ch_cfg.get("min_chars", 16))
    merge_hooks = bool(ch_cfg.get("merge_short_hooks", False))

    base_style_id = int(style_token_override if style_token_override is not None else profile_cfg.get("backbone_style_token_id", 16))
    if natural_continuity:
        # V2.1 empirically validated 2-sentence contextual grouping sweet spot:
        # Pairs 2 consecutive related sentences (~190-245 chars) into ONE continuous autoregressive breath arc
        # while staying strictly below the ~285-char long-chunk drift zone and keeping punchy opening hooks distinct!
        if base_style_id in (17, 18):
            target_chars = max(target_chars, 235)
            max_chars = max(max_chars, 285)
        else:
            target_chars = max(target_chars, 195)
            max_chars = max(max_chars, 250)
        merge_hooks = False  # Experiment B3 proved separate hooks preserve +27.4 Hz F0 hook energy!

    samp = profile_cfg.get("sampling") or {}
    base_temp = float(temperature_override if temperature_override is not None else samp.get("temperature", 0.80))
    top_k = int(samp.get("top_k", 28))
    top_p = float(samp.get("top_p", 0.94))
    rep_pen = float(samp.get("repetition_penalty", 1.18))
    rep_win = int(samp.get("repetition_window", 64))
    pauses = profile_cfg.get("pauses_ms") or {}

    # Pre-normalize spoken text per segment
    seg_spoken = [normalize_for_speech(s.subtitle_text, dict_obj) for s in directed_segments]

    # Group compatible adjacent segments to preserve conversational/narrative flow!
    groups: List[List[int]] = []
    cur: List[int] = []
    cur_len = 0

    def _effective_style(seg: DirectedSegment) -> int:
        if style_token_override is not None:
            return int(style_token_override)
        # Punchy opening hooks use natural bright token 16
        if seg.narrative_purpose == "hook":
            return 16
        if natural_continuity:
            # Preserve paragraph timbre continuity in storytelling/dramatic/mystery profiles (base 18):
            # avoid mid-paragraph whiplash into broadcast token 17 just because of a [serious] tag!
            if base_style_id == 18 and seg.style_token_override == 17:
                return 18
            if seg.style_token_override is not None and seg.annotations:
                return int(seg.style_token_override)
            return base_style_id
        if seg.style_token_override is not None and seg.annotations:
            return int(seg.style_token_override)
        return base_style_id

    for idx, seg in enumerate(directed_segments):
        sp = seg_spoken[idx]
        if not sp:
            continue
        if not cur:
            cur = [idx]
            cur_len = len(sp)
            continue

        prev_seg = directed_segments[cur[-1]]
        same_para = seg.paragraph_index == prev_seg.paragraph_index
        same_style = _effective_style(seg) == _effective_style(prev_seg)
        same_whisper = seg.whisper_mode == prev_seg.whisper_mode
        cand_len = cur_len + 1 + len(sp)

        # Allow merging an ultra-short hook ("Cái gì?") with its immediate question ONLY when profile enables it
        hook_merge_ok = (
            merge_hooks
            and prev_seg.narrative_purpose == "hook"
            and len(seg_spoken[cur[-1]]) <= 14
            and seg.paragraph_index == prev_seg.paragraph_index
            and cand_len <= max_chars
        )
        can_merge = (
            same_para
            and same_style
            and same_whisper
            and cand_len <= target_chars
            and (
                (prev_seg.allow_merge_with_next and seg.allow_merge_with_prev)
                or hook_merge_ok
                or (cur_len < min_chars and prev_seg.boundary_after not in ("explicit_pause", "dramatic_reveal", "paragraph"))
            )
        )
        if can_merge:
            cur.append(idx)
            cur_len = cand_len
        else:
            groups.append(cur)
            cur = [idx]
            cur_len = len(sp)

    if cur:
        groups.append(cur)

    chunks: List[SynthesisChunk] = []
    cid = 1
    for grp in groups:
        lead_seg = directed_segments[grp[0]]
        last_seg = directed_segments[grp[-1]]
        combined_sub = " ".join(directed_segments[i].subtitle_text for i in grp).strip()
        combined_spk = " ".join(seg_spoken[i] for i in grp).strip()
        if lead_seg.native_cue_before:
            combined_spk = f"{lead_seg.native_cue_before} {combined_spk}"

        sub_parts = _split_oversized_sentence(combined_spk, max_chars=max_chars)
        style_id = _effective_style(lead_seg)
        temp = round(float(np.clip(base_temp + lead_seg.temp_delta, 0.65, 0.90)), 3)
        all_ann = [a for i in grp for a in directed_segments[i].annotations]
        all_emp = []
        for i in grp:
            for e in directed_segments[i].emphasis_targets:
                if e not in all_emp:
                    all_emp.append(e)

        is_difficult = (
            lead_seg.narrative_purpose in ("hook", "dramatic_reveal", "punchline", "twist_turn")
            or last_seg.narrative_purpose in ("dramatic_reveal", "punchline")
            or len(combined_spk) <= 22
            or any(h.startswith("foreign:") or h in ("acronyms", "numbers_units_dates") for i in grp for h in directed_segments[i].pronunciation_hints)
            or bool(all_ann)
        )

        # Adaptive Quality Mode priority classification (selective high-value targeting, not blanket!):
        # Targets opening hooks, dramatic reveals/ellipses, direct rhetorical questions, and dense foreign/acronym/numeric chunks.
        prio_reasons: List[str] = []
        if cid == 1 or lead_seg.narrative_purpose == "hook":
            prio_reasons.append("opening_hook")
        if ("..." in combined_sub) or ("…" in combined_sub) or lead_seg.narrative_purpose == "dramatic_reveal":
            prio_reasons.append("dramatic_reveal")
        if combined_sub.rstrip().endswith("?") and len(combined_spk) <= 155:
            prio_reasons.append("rhetorical_question")
        pron_hints_all = sorted({h for i in grp for h in directed_segments[i].pronunciation_hints})
        if len(pron_hints_all) >= 2:
            prio_reasons.append("dense_pronunciation_risk")
        prio_tier = "high" if prio_reasons else "normal"

        # Build proportional subtitle slices when a single oversized sentence splits
        for pi, sp_part in enumerate(sub_parts):
            is_last_part = pi == len(sub_parts) - 1
            if len(sub_parts) == 1:
                disp_sub = combined_sub
            else:
                # Split display subtitle cleanly at matching word ratio
                w_sub = combined_sub.split()
                n_parts = len(sub_parts)
                w0 = int(round(len(w_sub) * (pi / n_parts)))
                w1 = len(w_sub) if is_last_part else int(round(len(w_sub) * ((pi + 1) / n_parts)))
                disp_sub = " ".join(w_sub[w0:w1]).strip() or combined_sub

            ph = phonemize_preserving_intonation(sp_part)
            chunks.append(
                SynthesisChunk(
                    chunk_id=f"C{cid:03d}",
                    segment_indices=list(grp),
                    paragraph_index=lead_seg.paragraph_index,
                    subtitle_text=disp_sub,
                    spoken_text=sp_part,
                    phonemes=ph,
                    emotion=lead_seg.emotion,
                    narrative_purpose=lead_seg.narrative_purpose,
                    speaking_pace=lead_seg.speaking_pace,
                    energy_level=lead_seg.energy_level,
                    style_token_id=style_id,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=rep_pen,
                    repetition_window=rep_win,
                    gain_contour_db=lead_seg.gain_contour_db,
                    pause_after_ms=last_seg.pause_after_ms if is_last_part else int(pauses.get("phrase", 90)),
                    boundary_after=last_seg.boundary_after if is_last_part else "phrase",
                    is_difficult_or_expressive=is_difficult,
                    priority_tier=prio_tier if pi == 0 else "normal",
                    priority_reasons=list(prio_reasons) if pi == 0 else [],
                    annotations=all_ann if pi == 0 else [],
                    emphasis_targets=all_emp[:6],
                    sub_sentences=[
                        {
                            "index": i,
                            "subtitle_text": directed_segments[i].subtitle_text,
                            "spoken_text": seg_spoken[i],
                            "emotion": directed_segments[i].emotion,
                            "narrative_purpose": directed_segments[i].narrative_purpose,
                        }
                        for i in grp
                    ] if len(sub_parts) == 1 else [{"index": grp[0], "subtitle_text": disp_sub, "spoken_text": sp_part}],
                )
            )
            cid += 1

    return chunks


# ---------------------------------------------------------------------------
# 3.2 Silence-Aware Adaptive Pause Joining (Zero Double-Silence!)
# ---------------------------------------------------------------------------

def measure_edge_silence_samples(wav: np.ndarray, sr: int = NATIVE_SAMPLE_RATE, thresh_db: float = -42.0) -> Tuple[int, int]:
    """Return (lead_silence_samples, tail_silence_samples) on 10 ms RMS envelope."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = len(x)
    win = max(1, int(round(sr * 0.010)))
    nw = n // win
    if nw == 0:
        return n, 0
    rms = np.sqrt(np.mean(x[: nw * win].reshape(nw, win) ** 2, axis=1))
    above = np.flatnonzero(rms > 10.0 ** (thresh_db / 20.0))
    if len(above) == 0:
        return n, 0
    lead = int(above[0]) * win
    tail = n - int(above[-1] + 1) * win
    return lead, tail


def trim_excess_edge_silence(
    wav: np.ndarray,
    sr: int = NATIVE_SAMPLE_RATE,
    *,
    max_lead_ms: float = 45.0,
    max_tail_ms: float = 65.0,
    fade_in_ms: float = 6.0,
    fade_out_ms: float = 10.0,
    thresh_db: float = -44.0,
) -> np.ndarray:
    """Trim only dead digital edge silence beyond natural cushion, preserving breath & consonant onset."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < int(0.05 * sr):
        return x.astype(np.float32)
    lead, tail = measure_edge_silence_samples(x, sr=sr, thresh_db=thresh_db)
    keep_lead = int(round(max_lead_ms / 1000.0 * sr))
    keep_tail = int(round(max_tail_ms / 1000.0 * sr))
    a = max(0, lead - keep_lead)
    b = len(x) - max(0, tail - keep_tail)
    if b <= a + int(0.04 * sr):
        out = x.copy()
    else:
        out = x[a:b].copy()
    fi = min(int(round(fade_in_ms / 1000.0 * sr)), len(out) // 10)
    fo = min(int(round(fade_out_ms / 1000.0 * sr)), len(out) // 10)
    if fi > 1:
        out[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
    if fo > 1:
        out[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))
    return out.astype(np.float32)


def join_chunks_with_adaptive_pauses(
    chunk_wavs: List[np.ndarray],
    chunks_meta: List[SynthesisChunk],
    *,
    sr: int = NATIVE_SAMPLE_RATE,
    apply_gain_contour: bool = True,
    preserve_breaths: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Assemble synthesized chunks with context-aware, silence-compensated pauses and exact timestamps."""
    if not chunk_wavs:
        return np.zeros(0, dtype=np.float32), []

    # Gentle inter-chunk RMS consistency + subtle emotional gain contour
    cleaned: List[np.ndarray] = []
    act_rms_list: List[float] = []
    lead_cap = 52.0 if preserve_breaths else 42.0
    tail_cap = 85.0 if preserve_breaths else 65.0
    trim_thr = -46.0 if preserve_breaths else -44.0
    for w in chunk_wavs:
        cw = trim_excess_edge_silence(w, sr=sr, max_lead_ms=lead_cap, max_tail_ms=tail_cap, thresh_db=trim_thr)
        cleaned.append(cw)
        act = cw[np.abs(cw) > 0.015]
        if len(act) > 120:
            act_rms_list.append(float(np.sqrt(np.mean(act.astype(np.float64) ** 2))))
    med_rms = float(np.median(act_rms_list)) if act_rms_list else 0.08

    leveled: List[np.ndarray] = []
    max_lvl = 1.2 if preserve_breaths else 1.6
    for cw, cm in zip(cleaned, chunks_meta):
        x = cw.astype(np.float64)
        act = x[np.abs(x) > 0.015]
        if len(act) > 120 and med_rms > 1e-5:
            cur_rms = float(np.sqrt(np.mean(act ** 2)))
            diff_db = 20.0 * np.log10(med_rms / max(cur_rms, 1e-8))
            adj_db = float(np.clip(diff_db * 0.65, -max_lvl, max_lvl)) if abs(diff_db) > 0.6 else 0.0
        else:
            adj_db = 0.0
        if apply_gain_contour:
            adj_db += float(np.clip(cm.gain_contour_db, -2.2, 0.8))
        x = x * (10.0 ** (adj_db / 20.0))
        pk = float(np.max(np.abs(x))) if len(x) else 0.0
        if pk > 0.88:
            x *= 0.85 / pk
        leveled.append(x.astype(np.float32))

    parts: List[np.ndarray] = []
    timings: List[Dict[str, Any]] = []
    cursor_samples = 0

    for i, (arr, cm) in enumerate(zip(leveled, chunks_meta)):
        t0 = cursor_samples / float(sr)
        parts.append(arr)
        cursor_samples += len(arr)
        t1 = cursor_samples / float(sr)

        added_pause_ms = 0.0
        effective_pause_ms = 0.0
        if i < len(leveled) - 1:
            target_ms = max(40.0, float(cm.pause_after_ms))
            _, tail_s = measure_edge_silence_samples(arr, sr=sr, thresh_db=-42.0)
            lead_n, _ = measure_edge_silence_samples(leveled[i + 1], sr=sr, thresh_db=-42.0)
            existing_ms = (tail_s + lead_n) / float(sr) * 1000.0
            need_ms = max(0.0, target_ms - existing_ms)
            pad_n = int(round(need_ms / 1000.0 * sr))
            if pad_n > 0:
                parts.append(np.zeros(pad_n, dtype=np.float32))
                cursor_samples += pad_n
            added_pause_ms = round(need_ms, 1)
            effective_pause_ms = round(existing_ms + need_ms, 1)

        timings.append({
            "chunk_id": cm.chunk_id,
            "paragraph_index": cm.paragraph_index,
            "start_s": round(t0, 4),
            "end_s": round(t1, 4),
            "duration_s": round(t1 - t0, 4),
            "subtitle_text": cm.subtitle_text,
            "spoken_text": cm.spoken_text,
            "emotion": cm.emotion,
            "narrative_purpose": cm.narrative_purpose,
            "boundary_after": cm.boundary_after,
            "target_pause_after_ms": cm.pause_after_ms if i < len(leveled) - 1 else 0,
            "added_silence_ms": added_pause_ms,
            "effective_pause_ms": effective_pause_ms,
            "sub_sentences": cm.sub_sentences,
        })

    return np.concatenate(parts).astype(np.float32), timings
