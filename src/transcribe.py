"""Speech-to-text helpers using faster-whisper (lighter than openai-whisper).

The model (default: "base", about 140 MB) is downloaded on first use.
Set WHISPER_MODEL_SIZE to tiny/base/small/medium to change the trade-off.
"""

from __future__ import annotations

import os
import tempfile


class TranscriptionUnavailableError(RuntimeError):
    pass


_model = None


def _load_model():
    global _model
    if _model is not None:
        return _model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionUnavailableError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc
    size = os.environ.get("WHISPER_MODEL_SIZE", "base")
    _model = WhisperModel(size, device="cpu", compute_type="int8")
    return _model


def transcribe_audio_file(path: str) -> str:
    model = _load_model()
    segments, _info = model.transcribe(path, beam_size=5)
    return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_audio_bytes(data: bytes, suffix: str = ".wav") -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return transcribe_audio_file(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
