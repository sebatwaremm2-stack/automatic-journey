#!/usr/bin/env python3
"""Transcribe a video file to plain text and SRT subtitles.

Pipeline:
  video -> ffmpeg (16 kHz mono WAV) -> speech-to-text -> .txt and .srt

Usage:
  python transcribe.py path/to/video.mp4 [--out-dir out] [--model base]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    start: float  # seconds
    end: float    # seconds
    text: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp: HH:MM:SS,mmm."""
    if seconds < 0:
        seconds = 0.0
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def to_srt(segments: list[Segment]) -> str:
    """Render segments as an SRT subtitle document."""
    blocks = []
    index = 0
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        index += 1
        blocks.append(
            f"{index}\n"
            f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n"
            f"{text}\n"
        )
    return "\n".join(blocks)


def to_plain_text(segments: list[Segment]) -> str:
    """Render segments as a readable transcript, one segment per line."""
    lines = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            lines.append(f"[{format_timestamp(seg.start)[:8]}] {text}")
    return "\n".join(lines) + "\n"


def extract_audio(video: Path, wav_out: Path) -> None:
    """Extract mono 16 kHz PCM audio, the format speech models expect."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found on PATH")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_out),
    ]
    subprocess.run(cmd, check=True)


def transcribe_audio(wav_path: Path, model_name: str) -> list[Segment]:
    """Run speech-to-text using faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    raw_segments, _info = model.transcribe(str(wav_path), vad_filter=True)
    return [Segment(s.start, s.end, s.text) for s in raw_segments]


def process_video(video: Path, out_dir: Path, model_name: str) -> tuple[Path, Path]:
    """Transcribe one video and write its .txt and .srt outputs."""
    if not video.is_file():
        raise FileNotFoundError(f"video not found: {video}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_audio(video, wav)
        segments = transcribe_audio(wav, model_name)

    txt_path = out_dir / f"{stem}.txt"
    srt_path = out_dir / f"{stem}.srt"
    txt_path.write_text(to_plain_text(segments), encoding="utf-8")
    srt_path.write_text(to_srt(segments), encoding="utf-8")
    return txt_path, srt_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe a video to text and SRT.")
    parser.add_argument("video", type=Path, help="path to the video file")
    parser.add_argument("--out-dir", type=Path, default=Path("transcripts"),
                        help="directory for outputs (default: transcripts/)")
    parser.add_argument("--model", default="base",
                        help="Whisper model size: tiny, base, small, medium, large-v3")
    args = parser.parse_args(argv)

    try:
        txt, srt = process_video(args.video, args.out_dir, args.model)
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {txt}")
    print(f"wrote {srt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
