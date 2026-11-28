---
name: amagi-clipper
description: Use when the user wants short vertical clips (Reels, Shorts, TikTok) cut from a long podcast, webinar, interview, or stream recording. Transcribes locally with faster-whisper, scores every 20-75 s run of whole sentences for how well it stands alone, and renders the top N as 9:16 mp4s with burned-in word-by-word captions. No API key.
---

# amagi-clipper

## When to use

Use this when the user has a long recording on disk and asks for clips,
Shorts, Reels, highlights, or "the best moments" from it. It runs
locally, calls no LLM, and needs no API key. It needs ffmpeg on PATH.

## How to invoke

```
amagi-clipper <file> [-o OUTDIR] [-n 5] [--min 20] [--max 75] [--layout auto|crop|face|blur|audiogram] [--model small] [--dry-run]
```

Run it through Bash or PowerShell. Examples:

```
# Five clips from a video podcast, center-cropped to 9:16
amagi-clipper ./episode42.mp4 -n 5

# Audio-only episode: waveform clips with the hook as a headline
amagi-clipper ./episode42.m4a -n 3

# Just show what it would cut, render nothing
amagi-clipper ./episode42.mp4 --dry-run
```

The last stdout line is the run folder. Each line before it is one clip:
rank, score, start-end, length, file, and the clip's first sentence.

Transcription is the slow part. The transcript is cached as
`transcript.json` in the run folder, so a second run on the same file with
different `-n`, `--min`, `--max`, or `--layout` skips Whisper. Use
`--transcript <path>` to reuse one from somewhere else.

## What to read afterward

Open `clips.md` in the run folder. For each clip it lists the score out of
100, the score parts (hook, standalone, ending, length, boundaries,
delivery), the plain-language reasons, and the full quoted text. Use it to
tell the user which clips are strongest and why. `clips.json` has the same
data for scripts. Each clip also has an `.srt` for platforms that take
caption files.

## Choosing a layout

- `crop` (default for video): fills the 9:16 frame from the center. Good
  for a single speaker on camera.
- `face`: fills the 9:16 frame and follows the biggest face. Use it when a
  single speaker sits off-center. Needs the optional OpenCV extra
  (`pip install "amagi-clipper[face]"`, or
  `pipx inject amagi-clipper opencv-python-headless`) and downloads a small
  face model on first use.
- `blur`: the whole 16:9 picture sits over a blurred copy of itself.
  Better for two-shot or screen-share recordings where a center crop
  would cut someone off.
- `audiogram` (default for audio-only): a waveform plus the clip's first
  sentence as a headline.

## Limitations to tell the user

- Scoring is a transparent heuristic (opening line, complete thought,
  clean pauses, filler words, pace), not an LLM judging what is funny or
  insightful. Review the picks before posting.
- `crop` is a center crop. It does not track faces.
- `face` follows the biggest face, not whoever is talking. It jumps
  left or right without panning.
- If the GPU is present but its CUDA libraries are missing, it logs that and
  falls back to the CPU.
- Whisper on CPU is slow: `small` can take longer than the recording
  itself. With an NVIDIA GPU it is much faster. `--model tiny` or `base`
  trades accuracy for speed.
