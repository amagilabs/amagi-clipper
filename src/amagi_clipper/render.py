"""Cut one clip with ffmpeg: vertical frame, burned-in captions, H.264/AAC mp4."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .facecrop import crop_x_expr
from .media import require

LAYOUTS = ("crop", "face", "blur", "audiogram")


def filter_graph(layout: str, width: int, height: int, ass_name: str, bg: str = "0x111827",
                 positions: list[tuple[float, float]] | None = None) -> str:
    """Build the -filter_complex string. ass_name must be a bare filename (ffmpeg runs in its folder).

    positions (layout "face"): (start time, face center as a share of width) pairs. Without them
    the face layout is the same as the center crop.
    """
    subs = f"subtitles=filename='{ass_name}'"
    w, h = width, height
    if layout in ("crop", "face"):
        x = f":x='{crop_x_expr(positions)}'" if layout == "face" and positions else ""
        return (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}{x},setsar=1,"
                f"format=yuv420p,{subs}[v]")
    if layout == "blur":
        return (f"[0:v]split[a][b];"
                f"[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=24:2[bg];"
                f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p,{subs}[v]")
    if layout == "audiogram":
        wave_h = round(h * 0.25)
        return (f"[0:a]showwaves=s={w}x{wave_h}:mode=cline:scale=sqrt:rate=30:colors=0xF8FAFC[wv];"
                f"color=c={bg}:s={w}x{h}:r=30[bg];"
                f"[bg][wv]overlay=0:(H-h)/2:shortest=1,setsar=1,format=yuv420p,{subs}[v]")
    raise ValueError(f"unknown layout {layout!r}; pick one of {', '.join(LAYOUTS)}")


def ffmpeg_cmd(src: Path, start: float, duration: float, graph: str, out_name: str, crf: int = 20) -> list[str]:
    return [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
        "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-r", "30",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-movflags", "+faststart", "-shortest", out_name,
    ]


def render_clip(src: Path, start: float, duration: float, layout: str, width: int, height: int,
                out_dir: Path, stem: str, ass_text: str, crf: int = 20,
                positions: list[tuple[float, float]] | None = None) -> Path:
    """Write <stem>.ass and <stem>.mp4 into out_dir and return the mp4 path."""
    require("ffmpeg")
    out_dir.mkdir(parents=True, exist_ok=True)
    ass_name, mp4_name = f"{stem}.ass", f"{stem}.mp4"
    (out_dir / ass_name).write_text(ass_text, encoding="utf-8")
    graph = filter_graph(layout, width, height, ass_name, positions=positions)
    # Run inside out_dir so the subtitles filter gets a bare filename: Windows drive
    # letters and backslashes need awkward escaping inside a filter graph.
    cmd = ffmpeg_cmd(src.resolve(), start, duration, graph, mp4_name, crf)
    proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {mp4_name}: {proc.stderr.strip()[-600:]}")
    return out_dir / mp4_name
