"""Video helpers: extract audio (ffmpeg) and sample frames (OpenCV)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile


class VideoProcessingError(RuntimeError):
    pass


def extract_audio_from_video(video_path: str) -> str | None:
    """Extract the audio track to a WAV file. Returns path or None if no audio."""
    if shutil.which("ffmpeg") is None:
        raise VideoProcessingError(
            "ffmpeg is not installed. Install it (https://ffmpeg.org/download.html) "
            "or use the provided Dockerfile which includes it."
        )
    out_path = video_path + ".audio.wav"
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", out_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not os.path.exists(out_path):
        return None
    return out_path


def extract_frames(video_path: str, max_frames: int = 6):
    """Sample up to max_frames evenly spaced frames as PIL Images."""
    try:
        import cv2
    except ImportError as exc:
        raise VideoProcessingError(
            "opencv-python-headless is not installed. Run: pip install -r requirements.txt"
        ) from exc
    from PIL import Image

    capture = cv2.VideoCapture(video_path)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames = []
    if total > 0:
        step = max(total // max_frames, 1)
        positions = list(range(0, total, step))[:max_frames]
    else:
        positions = [0]
    for pos in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = capture.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames


def extract_text_from_video(video_path: str) -> dict:
    """Transcribe speech and OCR on-screen text from a video file.

    Returns {"transcript": str, "frame_text": str, "combined": str}.
    """
    from src.ocr import OCRUnavailableError, extract_text_from_image
    from src.transcribe import transcribe_audio_file

    transcript = ""
    audio_path = extract_audio_from_video(video_path)
    if audio_path:
        try:
            transcript = transcribe_audio_file(audio_path)
        finally:
            try:
                os.unlink(audio_path)
            except OSError:
                pass

    frame_texts = []
    for frame in extract_frames(video_path):
        try:
            text = extract_text_from_image(frame)
        except OCRUnavailableError:
            break
        if text and text not in frame_texts:
            frame_texts.append(text)
    frame_text = " ".join(frame_texts)

    combined = " ".join(part for part in [transcript, frame_text] if part).strip()
    return {"transcript": transcript, "frame_text": frame_text, "combined": combined}


def save_uploaded_video(data: bytes, suffix: str = ".mp4") -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.close()
    return tmp.name
