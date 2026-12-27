"""Download the models speak.py needs (about 750 MB, once). Safe to run again.

  python setup_models.py

VieNeu-TTS v3 Turbo and the MOSS codec go to vendor/vieneu-tts/hf_cache, Whisper small
(used to check every rendered part) goes to .cache. After this, speak.py runs offline.
"""
from __future__ import annotations

import subprocess
import sys

from haidung_v2.config import (
    LOCKED_CODEC_REPO,
    LOCKED_MODEL_REPO,
    LOCKED_MODEL_REVISION,
    REPO_ROOT,
    VENDOR_ROOT,
    resolve_ffmpeg,
    resolve_whisper_snapshot,
)

TTS_HUB = VENDOR_ROOT / "hf_cache" / "hub"
WHISPER_HUB = REPO_ROOT / ".cache" / "huggingface" / "hub"
TTS_FILES = ["config.json", "denoiser.onnx", "speaker_encoder.onnx", "onnx_int8/*"]
CODEC_REVISION = "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"
WHISPER_REPO = "Systran/faster-whisper-small"
WHISPER_REVISION = "536b0662742c02347bc0e980a01041f333bce120"


def fetch(repo, revision, hub, patterns=None):
    from huggingface_hub import snapshot_download

    print(f"{repo} @ {revision[:8]}", flush=True)
    snapshot_download(repo, revision=revision, cache_dir=str(hub), allow_patterns=patterns)
    # The engine asks for "main" while offline, so point main at the pinned revision.
    ref = hub / f"models--{repo.replace('/', '--')}" / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(revision, encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    fetch(LOCKED_MODEL_REPO, LOCKED_MODEL_REVISION, TTS_HUB, TTS_FILES)
    fetch(LOCKED_CODEC_REPO, CODEC_REVISION, TTS_HUB)
    snap = resolve_whisper_snapshot("small")
    if snap is None or not (snap / "model.bin").is_file():
        fetch(WHISPER_REPO, WHISPER_REVISION, WHISPER_HUB)
    subprocess.run([resolve_ffmpeg(), "-version"], check=True, stdout=subprocess.DEVNULL)
    print("Xong. Chạy thử: python haidung_v3/speak.py --file haidung_v3/kich-ban-mau.txt")


if __name__ == "__main__":
    main()
