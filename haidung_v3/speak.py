"""Turn a Vietnamese script into a finished voice-over with a cloned voice (see README.md).

  .\\.venv\\Scripts\\python.exe haidung_v3\\speak.py --file kich-ban.txt             # voice A (default)
  .\\.venv\\Scripts\\python.exe haidung_v3\\speak.py --file kich-ban.txt --take 2
  .\\.venv\\Scripts\\python.exe haidung_v3\\speak.py --text "Xin chào." --out output\\chao.wav

Per voice it writes NAME.wav (mastered 48 kHz), .mp3, .srt, .vtt and .json (manifest).
Exit code: 0 all checks passed, 3 files written but some parts need a listen, 1 or 2 error.

The Hải Đăng V2.1 pipeline (director, chunking, QC retries, pauses, mastering) does the work;
this script only swaps the cloned voice into an in-memory copy of its model context.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from haidung_v2.adapter import build_subtitles_from_timings  # noqa: E402
from haidung_v2.config import (  # noqa: E402
    MANDATORY_AI_DISCLOSURE,
    VALID_PROFILES,
    VALID_QUALITY_MODES,
    VoiceEngineConfig,
    resolve_ffmpeg,
)
from haidung_v2.director import strip_all_control_tags  # noqa: E402
from haidung_v2.runtime import HaiDangVoiceEngine, load_shared_vieneu  # noqa: E402

DEFAULT_VOICE = "A"
MAX_WORD_ERROR = 0.20


def engine_for(entry, quality, take):
    cfg = VoiceEngineConfig(voice_version="haidung_v21", quality_mode=quality, fallback_version="none",
                            cache_enabled=False, threads=4)  # the V2 cache key ignores the voice, so no cache
    engine = HaiDangVoiceEngine(cfg)
    base = load_shared_vieneu(vendor_root=Path(cfg.vendor_root), threads=cfg.threads)
    emb = np.asarray(entry["speaker_emb"], dtype=np.float32)
    codes = np.asarray(entry["codes"], dtype=np.int64)
    engine._ctx = {**base, "speaker_emb": emb, "canonical_codes": codes,
                   "preset": {**base["preset"], "speaker_emb": emb, "codes": codes}}
    if take > 1:
        infer = engine._infer_single_chunk
        engine._infer_single_chunk = lambda **kw: infer(**{**kw, "seed": kw["seed"] + 1009 * (take - 1)})
    return engine


def render(label, entry, text, wav_path, args):
    res = engine_for(entry, args.quality, args.take).synthesize(
        text, voice_profile=args.profile, target_lufs=args.lufs, temperature_override=args.temperature,
        use_cache=False, evaluate_full_qc=True, tag=f"v3_{label}",
    )
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    paths = {k: wav_path.with_suffix(f".{k}") for k in ("wav", "mp3", "srt", "vtt", "json")}
    sf.write(str(paths["wav"]), res.audio.astype(np.float32), res.sample_rate, subtype="PCM_24")
    subprocess.run([resolve_ffmpeg(), "-v", "error", "-y", "-i", str(paths["wav"]), "-codec:a", "libmp3lame",
                    "-b:a", "192k", str(paths["mp3"])], check=True)
    _, srt, vtt = build_subtitles_from_timings(res.chunk_timings, total_duration_s=res.duration_s)
    paths["srt"].write_text(srt, encoding="utf-8")
    paths["vtt"].write_text(vtt, encoding="utf-8")

    review = []
    for chunk, timing in zip(res.chunks_meta, res.chunk_timings):
        qc = chunk.get("qc") or {}
        wer = qc.get("wer")
        if not qc.get("passed", True) or (wer is not None and wer > MAX_WORD_ERROR):
            review.append({"chunk_id": chunk["chunk_id"], "start_s": timing["start_s"], "end_s": timing["end_s"],
                           "text": chunk["subtitle_text"], "word_error_rate": wer, "issues": qc.get("issues", [])})
    full = res.qc_summary
    passed = not review and full.get("passed", True)
    manifest = {
        "status": "ok" if passed else "needs_review",
        "voice": label,
        "ai_disclosure": MANDATORY_AI_DISCLOSURE,
        "profile": args.profile,
        "quality": args.quality,
        "take": args.take,
        "duration_s": res.duration_s,
        "generation_time_s": res.generation_time_s,
        "word_error_rate": full.get("wer"),
        "speaker_cosine": full.get("speaker_cosine"),
        "issues": full.get("issues", []),
        "needs_review": review,
        "files": {k: str(v) for k, v in paths.items()},
        "chunk_timings": res.chunk_timings,
    }
    paths["json"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{label}] {manifest['status']}  {res.duration_s:.1f}s  -> {paths['wav']}", flush=True)
    return passed


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    voices = json.loads((HERE / "voices_v3.json").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description="Tạo voice hoàn chỉnh bằng giọng đã clone")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="Kịch bản .txt UTF-8")
    src.add_argument("--text")
    ap.add_argument("--voice", default=DEFAULT_VOICE, help=f"{', '.join(voices)} hoặc all (mặc định {DEFAULT_VOICE})")
    ap.add_argument("--out", type=Path, help="Tệp WAV đầu ra (với --voice all sẽ thêm _A, _B, _C)")
    ap.add_argument("--profile", default="storytelling", choices=VALID_PROFILES)
    ap.add_argument("--quality", default="quality", choices=VALID_QUALITY_MODES)
    ap.add_argument("--lufs", type=float, default=-16.0, help="Độ to đầu ra")
    ap.add_argument("--temperature", type=float, help="Ghi đè temperature của profile")
    ap.add_argument("--take", type=int, default=1, help="2, 3... để có cách đọc khác")
    args = ap.parse_args()

    wanted = args.voice.strip()
    labels = list(voices) if wanted.lower() == "all" else [wanted.upper()]
    if any(x not in voices for x in labels):
        ap.error(f"--voice phải là {', '.join(voices)} hoặc all")
    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8-sig")
    if not strip_all_control_tags(text).strip():
        ap.error("Không có chữ nào để đọc.")

    stem = args.file.stem if args.file else f"voice_{time.strftime('%Y%m%d_%H%M%S')}"
    if args.take > 1:
        stem += f"_take{args.take}"
    passed = True
    for label in labels:
        if args.out:
            wav_path = args.out.with_name(f"{args.out.stem}_{label}.wav") if len(labels) > 1 else args.out.with_suffix(".wav")
        else:
            wav_path = ROOT / "output" / "haidung_v3" / f"{stem}_{label}.wav"
        passed &= render(label, voices[label], text, wav_path.resolve(), args)
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
