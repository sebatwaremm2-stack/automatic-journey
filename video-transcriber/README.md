# video-transcriber

Turn a video into a transcript (`.txt`) and subtitles (`.srt`).

It extracts the audio with `ffmpeg`, runs speech-to-text locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), and writes:

- `<name>.txt`: one timestamped line per spoken segment
- `<name>.srt`: standard subtitle file for video players and editors

## Requirements

- Python 3.10+
- `ffmpeg` on your PATH
- Internet access on first run, so Whisper can download its model from Hugging Face

## Setup

```bash
cd video-transcriber
pip install -r requirements.txt
```

## Usage

```bash
python transcribe.py path/to/video.mp4
python transcribe.py path/to/video.mp4 --out-dir out --model small
```

Model sizes trade speed for accuracy: `tiny`, `base` (default), `small`,
`medium`, `large-v3`. Larger models are noticeably more accurate on
conversational speech and much slower on CPU.

## Tests

```bash
python -m unittest -v test_transcribe
```

## Layout

- `transcribe.py`: CLI plus the audio extraction, transcription, and formatting code
- `test_transcribe.py`: unit tests for timestamp and subtitle formatting
- `requirements.txt`: Python dependencies
