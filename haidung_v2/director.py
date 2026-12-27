"""Phase 2 — Smart Voice Director for Hải Đăng V2.

Analyzes Vietnamese script semantics, narrative structure, emotional intent, emphasis targets,
transitions, and internal bracketed annotations (`[storytelling]`, `[surprised]`, `[curious]`,
`[dramatic]`, `[whisper]`, `[serious]`, `[excited]`, `[pause]`, etc.) completely locally using
deterministic linguistic rules.

Guarantees:
  - Preserves semantic wording of the original script verbatim (zero invented words/facts).
  - Never allows unsupported control tags to leak into spoken text or displayed subtitles.
  - Translates director intentions into concrete synthesis controls supported by VieNeu-TTS v3 Turbo.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_EMOTIONS = (
    "neutral",
    "conversational",
    "curious",
    "surprised",
    "excited",
    "suspenseful",
    "serious",
    "dramatic",
    "humorous",
    "reflective",
    "sad",
    "warm",
    "confident",
)

# Map internal [tag] aliases -> normalized directive
_TAG_TO_EMOTION: Dict[str, str] = {
    "neutral": "neutral",
    "storytelling": "warm",
    "narrative": "warm",
    "conversational": "conversational",
    "casual": "conversational",
    "curious": "curious",
    "inquisitive": "curious",
    "surprised": "surprised",
    "shocked": "surprised",
    "excited": "excited",
    "energetic": "excited",
    "suspenseful": "suspenseful",
    "suspense": "suspenseful",
    "mystery": "suspenseful",
    "serious": "serious",
    "authoritative": "serious",
    "dramatic": "dramatic",
    "intense": "dramatic",
    "humorous": "humorous",
    "playful": "humorous",
    "playfully": "humorous",
    "funny": "humorous",
    "reflective": "reflective",
    "thoughtful": "reflective",
    "thoughtfully": "reflective",
    "sad": "sad",
    "somber": "sad",
    "somberly": "sad",
    "warm": "warm",
    "warmly": "warm",
    "confident": "confident",
    "whisper": "suspenseful",
    "quietly": "reflective",
}

# Verified native non-verbal tags (kept ONLY when explicitly opted in; otherwise translated cleanly)
_NATIVE_CUE_TAGS = {
    "cười": "<|emotion_1|>",
    "cuoi": "<|emotion_1|>",
    "chuckle": "<|emotion_1|>",
    "soft chuckle": "<|emotion_1|>",
    "thở dài": "<|emotion_2|>",
    "tho dai": "<|emotion_2|>",
    "sigh": "<|emotion_2|>",
    "hắng giọng": "<|emotion_3|>",
    "hang giong": "<|emotion_3|>",
    "clear throat": "<|emotion_3|>",
}

# Map emotion -> acoustic/model actuation hints (verified on VieNeu-TTS v3 Turbo rev 61b85e3d)
_EMOTION_ACTUATION: Dict[str, Dict[str, Any]] = {
    "neutral":        {"style_token_id": None, "temp_delta":  0.00, "pace": "natural",         "energy": "medium",      "gain_db":  0.0},
    "conversational": {"style_token_id": 16,   "temp_delta": +0.02, "pace": "natural",         "energy": "medium",      "gain_db":  0.0},
    "curious":        {"style_token_id": 16,   "temp_delta": +0.02, "pace": "natural",         "energy": "medium",      "gain_db": +0.2},
    "surprised":      {"style_token_id": 16,   "temp_delta": +0.04, "pace": "brisk",           "energy": "hook_peak",   "gain_db": +0.6},
    "excited":        {"style_token_id": 16,   "temp_delta": +0.04, "pace": "brisk",           "energy": "high",        "gain_db": +0.5},
    "humorous":       {"style_token_id": 16,   "temp_delta": +0.03, "pace": "brisk",           "energy": "high",        "gain_db": +0.3},
    "confident":      {"style_token_id": 17,   "temp_delta": -0.04, "pace": "natural",         "energy": "medium",      "gain_db": +0.2},
    "serious":        {"style_token_id": 17,   "temp_delta": -0.04, "pace": "measured",        "energy": "medium",      "gain_db":  0.0},
    "warm":           {"style_token_id": 18,   "temp_delta":  0.00, "pace": "natural",         "energy": "medium",      "gain_db":  0.0},
    "dramatic":       {"style_token_id": 18,   "temp_delta": +0.01, "pace": "measured",        "energy": "high",        "gain_db": +0.3},
    "suspenseful":    {"style_token_id": 18,   "temp_delta": -0.02, "pace": "measured",        "energy": "low",         "gain_db": -0.6},
    "reflective":     {"style_token_id": 18,   "temp_delta": -0.03, "pace": "slow_reflective", "energy": "low",         "gain_db": -0.7},
    "sad":            {"style_token_id": 18,   "temp_delta": -0.04, "pace": "slow_reflective", "energy": "low",         "gain_db": -0.9},
}

_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_PAUSE_TAG_RE = re.compile(r"^(?:brief\s+)?pause(?:\s*[:=]\s*(\d+)\s*(ms|s)?)?$", re.IGNORECASE)

_HOOK_PATTERNS = re.compile(
    r"^(?:cái gì|khoan đã|nhưng mà khoan|ủa|thật á|bạn có tin|bạn có biết|đợi đã|chờ chút|nghe này)",
    re.IGNORECASE,
)
_TURN_PATTERNS = re.compile(
    r"^(?:nhưng|thế nhưng|tuy nhiên|hóa ra|nhưng mà|trái lại|thực tế là|vấn đề là|bất ngờ thay|đáng nói là)",
    re.IGNORECASE,
)
_NEWS_PATTERNS = re.compile(
    r"(?:theo nghiên cứu|theo báo cáo|cơ quan chức năng|lượng tìm kiếm|tăng trưởng|tăng vọt|doanh thu|gdp|triệu|phần trăm|%)",
    re.IGNORECASE,
)
_DRAMATIC_PATTERNS = re.compile(
    r"(?:giết chết|quay trở lại|rút khỏi vỏ|rung chuyển|sụp đổ|bất ngờ|mặt nạ|lạnh lẽo|chiến trận|sinh tử|thảm họa)",
    re.IGNORECASE,
)
_HUMOR_PATTERNS = re.compile(
    r"(?:muốn xỉu|thằng em|thằng anh|nghe thì tưởng|vô lý đúng không|dọn hậu quả|kiềm chế|chề kiếm|bó tay|hài hước|troll)",
    re.IGNORECASE,
)
_REFLECTIVE_PATTERNS = re.compile(
    r"(?:khoảnh khắc|cứ ngỡ|ngoảnh lại|phai màu|chẳng thể|dấu ấn|đi trước thời đại|nhiều thế kỷ|tha thứ|cuối cùng)",
    re.IGNORECASE,
)
_SUSPENSE_PATTERNS = re.compile(
    r"(?:\.\.\.|…|\blà ai\b|\bbí ẩn\b|\bnhúc nhích\b|\bkhí lạnh\b|\bẩn chứa\b|\bkhông hề biết\b)",
    re.IGNORECASE,
)


@dataclass
class DirectedSegment:
    """Internal semantic & prosodic representation produced by Smart Voice Director."""

    index: int
    paragraph_index: int
    original_text: str
    subtitle_text: str
    narrative_purpose: str
    emotion: str
    speaking_pace: str
    energy_level: str
    emphasis_targets: List[str] = field(default_factory=list)
    pause_before_ms: int = 0
    pause_after_ms: int = 260
    boundary_after: str = "sentence"  # phrase | clause | sentence | dramatic_reveal | paragraph | explicit_pause
    sentence_relation: str = "continuation"
    pronunciation_hints: List[str] = field(default_factory=list)
    annotations: List[str] = field(default_factory=list)
    whisper_mode: bool = False
    style_token_override: Optional[int] = None
    temp_delta: float = 0.0
    gain_contour_db: float = 0.0
    allow_merge_with_prev: bool = True
    allow_merge_with_next: bool = True
    native_cue_before: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def strip_all_control_tags(text: str) -> str:
    """Remove ALL bracketed internal tags cleanly for display subtitles or safe fallback."""
    cleaned = _TAG_RE.sub(" ", unicodedata.normalize("NFC", str(text or "")))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:…])", r"\1", cleaned)
    return cleaned.strip()


def _split_sentences_quote_aware(para: str) -> List[str]:
    """Split a paragraph into sentences while respecting quotes, numbers (1.5, 50.000), and ellipses."""
    s = unicodedata.normalize("NFC", para).strip()
    if not s:
        return []
    out: List[str] = []
    start = 0
    i = 0
    n = len(s)
    in_quote = False
    depth = 0
    openers = {"(", "“", "«", "「"}
    closers = {")", "”", "»", "」"}
    while i < n:
        ch = s[i]
        if ch == '"':
            in_quote = not in_quote
        elif ch in openers:
            depth += 1
        elif ch in closers and depth > 0:
            depth -= 1
        elif ch in ".!?…" and not in_quote and depth == 0:
            # Do NOT split inside decimal/thousands numbers like 50.000 or 1.5
            if ch == "." and i > 0 and i + 1 < n and s[i - 1].isdigit() and s[i + 1].isdigit():
                i += 1
                continue
            # Do NOT split mid-sentence ellipses like "lúc này... là ai?" into separate sentences here;
            # ellipses are handled as controlled dramatic sub-clause pauses!
            if (ch == "…" or s[i : i + 3] == "..."):
                j = i + 3 if s[i : i + 3] == "..." else i + 1
                rest = s[j:].lstrip()
                if rest and rest[0].islower():
                    i = j
                    continue
            j = i + 1
            while j < n and s[j] in ".!?…":
                j += 1
            while j < n and s[j] in '"\'”»)':
                j += 1
            if j >= n or s[j].isspace():
                frag = s[start:j].strip()
                if frag:
                    out.append(frag)
                start = i = j
                continue
            i = j
            continue
        i += 1
    if start < n:
        tail = s[start:].strip()
        if tail:
            out.append(tail)
    return out


def _extract_emphasis_targets(text: str) -> List[str]:
    targets: List[str] = []
    # Numbers, currencies, percentages, dates
    for m in re.finditer(r"\b\d+(?:[.,/]\d+)*(?:\s*(?:%|°C|km/h|m/s|đ|triệu|tỷ|nghìn|quan|năm|giờ|h))?\b", text, re.IGNORECASE):
        tok = m.group(0).strip()
        if tok and tok not in targets:
            targets.append(tok)
    # Contrast/hook phrases
    for pat in (
        r"\b(?:cái gì|khoan đã|nhưng mà khoan|thế nhưng|hóa ra|tuy nhiên|hoàn toàn có thật|là ai)\b",
    ):
        for m in re.finditer(pat, text, re.IGNORECASE):
            tok = m.group(0).strip()
            if tok and tok not in targets:
                targets.append(tok)
    # Capitalized multi-word names / foreign entities (skip sentence-initial single word)
    for m in re.finditer(r"(?<!^)\b[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ][a-zàáâãèéêìíòóôõùúăđĩũơưA-Z0-9-]{1,}(?:\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯ][a-zàáâãèéêìíòóôõùúăđĩũơưA-Z0-9-]+)*\b", text):
        tok = m.group(0).strip()
        if len(tok) >= 2 and tok not in targets:
            targets.append(tok)
    return targets[:8]


def _extract_pronunciation_hints(text: str) -> List[str]:
    hints: List[str] = []
    if re.search(r"\d+[.,]\d+|\d+/\d+/\d+|%|°C|±|km/h|đ\b", text):
        hints.append("numbers_units_dates")
    if re.search(r"\b[A-Z]{2,}\b", text):
        hints.append("acronyms")
    if re.search(r"\b[A-Za-z]{3,}\b", text):
        # Check for non-Vietnamese ASCII words (letters f, j, w, z or consonant clusters)
        for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9-]{1,}\b", text):
            w = m.group(0)
            if re.search(r"[fjwzFJWZ]|sh|ch|th|ph|ou|oo|ee|ai|io|ya|yo", w):
                if w not in hints:
                    hints.append(f"foreign:{w}")
    return hints[:8]


def _infer_semantics(
    clean_text: str,
    *,
    is_first: bool,
    is_last: bool,
    explicit_emotion: Optional[str],
    whisper_mode: bool,
    profile_name: str,
) -> Tuple[str, str, str]:
    """Return (narrative_purpose, emotion, sentence_relation)."""
    low = clean_text.lower().strip()
    ends_q = clean_text.rstrip().endswith("?")
    ends_excl = clean_text.rstrip().endswith("!")
    has_ellipsis = ("..." in clean_text) or ("…" in clean_text)

    # Relation
    if is_first:
        rel = "opening"
    elif _TURN_PATTERNS.search(low):
        rel = "contrast_turn"
    elif has_ellipsis or ends_q:
        rel = "buildup_to_reveal" if has_ellipsis else "question_to_answer"
    elif is_last:
        rel = "closing"
    else:
        rel = "continuation"

    # Narrative purpose
    if _HOOK_PATTERNS.search(low) or (is_first and (ends_q or ends_excl)):
        purpose = "hook"
    elif has_ellipsis:
        purpose = "dramatic_reveal"
    elif _TURN_PATTERNS.search(low):
        purpose = "twist_turn"
    elif ends_q:
        purpose = "question"
    elif is_last and _REFLECTIVE_PATTERNS.search(low):
        purpose = "conclusion"
    elif _HUMOR_PATTERNS.search(low):
        purpose = "punchline"
    elif _NEWS_PATTERNS.search(low):
        purpose = "explanation"
    elif _DRAMATIC_PATTERNS.search(low):
        purpose = "dramatic_reveal"
    elif _REFLECTIVE_PATTERNS.search(low):
        purpose = "reflection"
    else:
        purpose = "conclusion" if is_last else "setup"

    # Emotion resolution: explicit tag ALWAYS takes precedence
    if explicit_emotion and explicit_emotion in SUPPORTED_EMOTIONS:
        emotion = explicit_emotion
    elif whisper_mode:
        emotion = "suspenseful"
    elif _HOOK_PATTERNS.search(low):
        emotion = "surprised" if (ends_q or ends_excl) else "curious"
    elif _HUMOR_PATTERNS.search(low):
        emotion = "humorous"
    elif _SUSPENSE_PATTERNS.search(low):
        emotion = "suspenseful"
    elif _DRAMATIC_PATTERNS.search(low):
        emotion = "dramatic"
    elif _REFLECTIVE_PATTERNS.search(low):
        emotion = "reflective"
    elif _NEWS_PATTERNS.search(low):
        emotion = "confident" if profile_name == "news" else "serious"
    elif ends_q:
        emotion = "curious"
    elif ends_excl:
        emotion = "excited" if profile_name in ("viral_short", "genz", "conversational") else "dramatic"
    else:
        profile_defaults = {
            "storytelling": "warm",
            "conversational": "conversational",
            "genz": "humorous",
            "news": "confident",
            "dramatic": "dramatic",
            "documentary": "serious",
            "mystery": "suspenseful",
            "viral_short": "excited",
        }
        emotion = profile_defaults.get(profile_name, "neutral")

    return purpose, emotion, rel


def direct_script(
    script_text: str,
    *,
    profile_name: str = "storytelling",
    pause_table_ms: Optional[Dict[str, int]] = None,
    enable_native_cues: bool = False,
    natural_continuity: bool = False,
) -> List[DirectedSegment]:
    """Analyze a Vietnamese narration script into ordered DirectedSegments.

    Supports plain text OR scripts annotated with internal tags such as:
      [storytelling], [surprised], [curious], [dramatic], [whisper],
      [serious], [excited], [pause], [pause=450ms], [reflective], [sad], [humorous], etc.
    When `natural_continuity=True` (Hải Đăng V2.1), short dramatic ellipsis reveals (`... là ai?`)
    stay unified inside their parent sentence so the TTS model generates natural build-up pauses
    and contextual intonation organically rather than isolating 0.5 s orphan fragments.
    """
    pauses = pause_table_ms or {
        "phrase": 95,
        "clause": 180,
        "sentence": 300,
        "dramatic_reveal": 480,
        "paragraph": 600,
        "explicit_pause": 420,
    }
    raw_nfc = unicodedata.normalize("NFC", str(script_text or "")).strip()
    if not raw_nfc:
        return []

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+|\r?\n+", raw_nfc) if p.strip()]
    segments: List[DirectedSegment] = []

    # First tokenize each paragraph around explicit tags & sentences so tags bind to the exact following span
    raw_items: List[Dict[str, Any]] = []
    for p_idx, para in enumerate(paragraphs):
        # Split paragraph into chunks whenever an explicit [tag] starts a new directive or [pause] occurs
        parts = re.split(r"(\[[^\[\]]+\])", para)
        active_emotion: Optional[str] = None
        active_whisper = False
        pending_pause_ms = 0
        pending_annotations: List[str] = []
        pending_native_cue: Optional[str] = None
        force_break_before = False

        for token in parts:
            if not token:
                continue
            m = _TAG_RE.fullmatch(token.strip())
            if m:
                inner = m.group(1).strip()
                inner_low = inner.lower()
                pm = _PAUSE_TAG_RE.fullmatch(inner_low)
                if pm:
                    if pm.group(1):
                        val = int(pm.group(1))
                        unit = (pm.group(2) or "ms").lower()
                        pending_pause_ms = max(pending_pause_ms, val * 1000 if unit == "s" else val)
                    else:
                        pending_pause_ms = max(pending_pause_ms, int(pauses.get("explicit_pause", 420)))
                    pending_annotations.append(f"[{inner}]")
                    force_break_before = True
                elif inner_low in _NATIVE_CUE_TAGS:
                    pending_annotations.append(f"[{inner}]")
                    if enable_native_cues:
                        pending_native_cue = _NATIVE_CUE_TAGS[inner_low]
                    else:
                        # Safe non-artifact translation: brief natural beat pause + subtle emotional cue
                        if inner_low in ("thở dài", "tho dai", "sigh"):
                            active_emotion = "reflective"
                            pending_pause_ms = max(pending_pause_ms, int(pauses.get("clause", 180)))
                        elif inner_low in ("cười", "cuoi", "chuckle", "soft chuckle"):
                            active_emotion = "humorous"
                elif inner_low in _TAG_TO_EMOTION:
                    active_emotion = _TAG_TO_EMOTION[inner_low]
                    active_whisper = inner_low in ("whisper", "quietly")
                    pending_annotations.append(f"[{inner}]")
                    # In V2.1 natural continuity mode, only force a hard chunk split on whisper or major dramatic shift;
                    # ordinary mid-paragraph tone markers allow smooth contextual pairing when backbone style matches.
                    if (not natural_continuity) or active_whisper or inner_low in ("surprised", "excited", "dramatic"):
                        force_break_before = True
                else:
                    # Unknown bracketed control tag: strip safely, record in annotations, NEVER speak!
                    pending_annotations.append(f"[{inner}:ignored]")
                continue

            # Regular text span — split into sentences, and handle mid-sentence ellipses carefully
            sents = _split_sentences_quote_aware(token)
            for s_idx, sent in enumerate(sents):
                em = re.search(r"(\.\.\.|…)\s+", sent)
                sub_spans: List[Tuple[str, bool]] = []
                # In V2.1 natural_continuity mode, keep short post-ellipsis reveals (<= 28 chars, e.g. '... là ai?')
                # unified with their buildup clause (empirically +0.017 speaker cosine & +14.8 Hz F0 expressiveness,
                # with natural ~560 ms organic pause generated by VieNeu!). Only split when both halves are full clauses.
                min_right_for_split = 32 if natural_continuity else 3
                min_left_for_split = 32 if natural_continuity else 12
                if em and em.start() >= min_left_for_split and len(sent) - em.end() >= min_right_for_split:
                    left = sent[: em.start()].rstrip(" ,;:") + "."
                    right = sent[em.end() :].strip()
                    sub_spans.append((left, True))
                    sub_spans.append((right, False))
                else:
                    sub_spans.append((sent, False))

                for sub_idx, (sub_txt, is_pre_ellipsis) in enumerate(sub_spans):
                    clean_sub = strip_all_control_tags(sub_txt)
                    if not clean_sub:
                        continue
                    is_span_start = (s_idx == 0 and sub_idx == 0)
                    raw_items.append({
                        "paragraph_index": p_idx,
                        "original_text": sub_txt.strip(),
                        "subtitle_text": clean_sub,
                        "explicit_emotion": active_emotion,
                        "whisper_mode": active_whisper,
                        "pause_before_ms": pending_pause_ms if is_span_start else 0,
                        "annotations": list(pending_annotations) if is_span_start else [],
                        "native_cue_before": pending_native_cue if is_span_start else None,
                        "force_break_before": force_break_before if is_span_start else False,
                        "is_pre_ellipsis": is_pre_ellipsis,
                        "is_post_ellipsis": (sub_idx > 0),
                    })
                    if is_span_start:
                        pending_pause_ms = 0
                        pending_annotations = []
                        pending_native_cue = None
                        force_break_before = False

    total = len(raw_items)
    for idx, item in enumerate(raw_items):
        clean_txt = item["subtitle_text"]
        is_first = idx == 0
        is_last = idx == total - 1
        nxt = raw_items[idx + 1] if not is_last else None

        purpose, emotion, rel = _infer_semantics(
            clean_txt,
            is_first=is_first,
            is_last=is_last,
            explicit_emotion=item["explicit_emotion"],
            whisper_mode=item["whisper_mode"],
            profile_name=profile_name,
        )
        if item["is_post_ellipsis"]:
            purpose = "dramatic_reveal"
            rel = "buildup_to_reveal"

        act = _EMOTION_ACTUATION.get(emotion, _EMOTION_ACTUATION["neutral"])
        gain_db = float(act["gain_db"])
        if item["whisper_mode"]:
            gain_db = min(gain_db, -1.8)

        # Determine boundary & adaptive pause AFTER this segment
        if is_last:
            boundary_after = "end"
            pause_after = 0
        elif item["is_pre_ellipsis"]:
            boundary_after = "dramatic_reveal"
            pause_after = int(pauses.get("dramatic_reveal", 480))
        elif nxt is not None and nxt["pause_before_ms"] > 0:
            boundary_after = "explicit_pause"
            pause_after = int(nxt["pause_before_ms"])
        elif nxt is not None and nxt["paragraph_index"] != item["paragraph_index"]:
            boundary_after = "paragraph"
            pause_after = int(pauses.get("paragraph", 600))
        elif purpose == "hook" and clean_txt.rstrip().endswith(("?", "!")):
            # Snappy hook-to-body transition (short energetic beat, not dead air!)
            boundary_after = "clause"
            pause_after = int(pauses.get("clause", 160))
        elif nxt is not None and _TURN_PATTERNS.search(nxt["subtitle_text"].lower()):
            boundary_after = "dramatic_reveal"
            pause_after = int(round(pauses.get("sentence", 300) * 1.25))
        elif clean_txt.rstrip().endswith(("?", "!")):
            boundary_after = "sentence"
            pause_after = int(round(pauses.get("sentence", 300) * 1.05))
        else:
            boundary_after = "sentence"
            pause_after = int(pauses.get("sentence", 300))

        # Decide whether prosody segmenter may merge this sentence with neighbors for fluid flow
        allow_merge_prev = not (
            item["force_break_before"]
            or item["pause_before_ms"] > 0
            or item["is_post_ellipsis"]
            or rel == "contrast_turn"
            or purpose == "hook"
            or (idx > 0 and raw_items[idx - 1]["paragraph_index"] != item["paragraph_index"])
        )
        allow_merge_next = not (
            item["is_pre_ellipsis"]
            or boundary_after in ("paragraph", "explicit_pause", "dramatic_reveal")
            or purpose == "hook"
        )

        segments.append(
            DirectedSegment(
                index=idx,
                paragraph_index=item["paragraph_index"],
                original_text=item["original_text"],
                subtitle_text=clean_txt,
                narrative_purpose=purpose,
                emotion=emotion,
                speaking_pace=str(act["pace"]),
                energy_level="whisper_low" if item["whisper_mode"] else str(act["energy"]),
                emphasis_targets=_extract_emphasis_targets(clean_txt),
                pause_before_ms=int(item["pause_before_ms"]),
                pause_after_ms=pause_after,
                boundary_after=boundary_after,
                sentence_relation=rel,
                pronunciation_hints=_extract_pronunciation_hints(clean_txt),
                annotations=item["annotations"],
                whisper_mode=bool(item["whisper_mode"]),
                style_token_override=act["style_token_id"],
                temp_delta=float(act["temp_delta"]),
                gain_contour_db=round(gain_db, 2),
                allow_merge_with_prev=allow_merge_prev,
                allow_merge_with_next=allow_merge_next,
                native_cue_before=item["native_cue_before"],
            )
        )
    return segments
