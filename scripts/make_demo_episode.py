"""Rebuild tests/fixtures/demo_episode.m4a: a short two-host 'podcast' read by the offline Windows voices.

Windows only (System.Speech), needs ffmpeg on PATH. The script text is written for this repo.
Some stretches are written to make good clips and some (mid-thought openers, filler) to make bad ones,
so the scorer has something to tell apart.

    python scripts/make_demo_episode.py
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

A, B = "Microsoft David Desktop", "Microsoft Zira Desktop"
SCRIPT = [
    (A, "Welcome back to the show. Today we're talking about how small podcasts actually grow."),
    (B, "Yeah, so, um, I think we should start with the numbers from last month."),
    (A, "Sure. We put out four episodes, and each one got a few hundred listens."),
    (B, "And that was mostly from the newsletter, I think."),
    (A, "Right."),
    (B, "Here's the truth nobody tells you about growing a podcast. The full episode is not what brings new "
        "people in. Short clips are. A new listener will not commit an hour to a show they have never heard of. "
        "But they will watch forty seconds of a good conversation while they scroll. If those forty seconds make "
        "them curious, they go and find the episode. So every episode you publish should come with five or six "
        "short clips, cut from the best moments."),
    (A, "That makes sense. So how do you pick the moments?"),
    (B, "Well, it depends, um, on a lot of things, like, you know, the topic and stuff."),
    (A, "Okay."),
    (A, "Why do most clips fail? Because they start in the middle of a thought. If the first words on screen "
        "are, and so that's why, the viewer has no idea what you are talking about, and they swipe away. A good "
        "clip opens with a line that makes sense on its own. It asks a question, or it makes a bold claim, and "
        "then the rest of the clip pays it off. Start where the idea starts. End where it lands."),
    (B, "That is exactly what we did wrong last year."),
    (A, "It was."),
    (B, "Stop paying thirty dollars a month for clip software. You already have the recording. A free tool on "
        "your own computer can transcribe it, find the parts that stand alone, and cut them into vertical videos "
        "with captions. The captions matter more than you think, because most people watch with the sound off. "
        "Three short clips a week will do more for a small show than one long episode with no clips at all."),
    (A, "Okay, that's it for this week. Thanks for listening, and we'll see you next time."),
]
GAP_S = 0.9


def speak(voice: str, text: str, out: Path) -> None:
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.SelectVoice('{voice}');"
        f"$s.SetOutputToWaveFile('{out}');"
        f"$s.Speak('{text.replace(chr(39), chr(39) * 2)}');"
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main() -> None:
    dest = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "demo_episode.m4a"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        for i, (voice, text) in enumerate(SCRIPT):
            wav = tmp / f"line_{i:02d}.wav"
            speak(voice, text, wav)
            parts.append(wav)
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in parts:
            cmd += ["-i", str(p)]
        chains = "".join(
            f"[{i}:a]aresample=22050,aformat=channel_layouts=mono,apad=pad_dur={GAP_S}[p{i}];" for i in range(len(parts))
        )
        concat = "".join(f"[p{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[out]"
        cmd += ["-filter_complex", chains + concat, "-map", "[out]", "-c:a", "aac", "-b:a", "48k", str(dest)]
        subprocess.run(cmd, check=True)
    print(dest)


if __name__ == "__main__":
    main()
