"""Caption files for a clip: an .ass file to burn in (word-by-word highlight) and a plain .srt."""
from __future__ import annotations

import re

STRIP_PUNCT = re.compile(r"^[\"'(\[]+|[\"')\],;:]+$")


def chunk_words(words: list[dict], max_words: int = 3, max_chars: int = 14) -> list[list[dict]]:
    """Split words into short on-screen chunks. A chunk also ends after sentence punctuation."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        text_len = len(" ".join(x["word"] for x in cur + [w]))
        if cur and (len(cur) >= max_words or text_len > max_chars):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?]$", w["word"]):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def shift(words: list[dict], offset: float) -> list[dict]:
    return [{**w, "start": max(0.0, w["start"] - offset), "end": max(0.0, w["end"] - offset)} for w in words]


def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def display(word: str, upper: bool) -> str:
    word = STRIP_PUNCT.sub("", word) or word
    return word.upper() if upper else word


def hex_to_ass(color: str) -> str:
    """'#FFD400' -> '&H00D4FF' (ASS override colors are BBGGRR)."""
    c = color.lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", c):
        raise ValueError(f"color must look like #RRGGBB, got {color!r}")
    r, g, b = c[0:2], c[2:4], c[4:6]
    return f"&H{b}{g}{r}".upper()


def build_ass(words: list[dict], width: int, height: int, font: str = "Arial", font_size: int | None = None,
              highlight: str = "#FFD400", upper: bool = True, clip_end: float | None = None,
              headline: str | None = None) -> str:
    """ASS subtitles with times relative to the clip start. Each chunk shows whole; the spoken word is highlighted.

    `headline`, if given, sits at the top of the frame for the whole clip (used for audiogram clips).
    """
    size = font_size or max(24, round(height * 0.05))
    margin_v = round(height * 0.22)
    outline = max(2, round(size * 0.08))
    hl = hex_to_ass(highlight)
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        f"Style: Caption,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline},0,2,60,60,{margin_v},1",
        f"Style: Headline,{font},{round(size * 0.8)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,"
        f"{max(1, outline // 2)},0,8,90,90,{round(height * 0.12)},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if headline:
        end = clip_end if clip_end is not None else (words[-1]["end"] + 0.3 if words else 0.0)
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(end)},Headline,,0,0,0,,{ass_escape(headline)}")
    chunks = chunk_words(words)
    for ci, chunk in enumerate(chunks):
        nxt = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None
        chunk_end = chunk[-1]["end"] + 0.3
        if nxt is not None:
            # Hold the chunk through short pauses so captions don't blink off between phrases.
            chunk_end = nxt if nxt - chunk[-1]["end"] < 1.0 else min(chunk_end, nxt)
        if clip_end is not None:
            chunk_end = min(chunk_end, clip_end)
        for wi, w in enumerate(chunk):
            start = w["start"]
            end = chunk[wi + 1]["start"] if wi + 1 < len(chunk) else chunk_end
            if end <= start:
                continue
            parts = []
            for k, x in enumerate(chunk):
                t = ass_escape(display(x["word"], upper))
                parts.append(f"{{\\c{hl}&}}{t}{{\\c&HFFFFFF&}}" if k == wi else t)
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{' '.join(parts)}")
    return "\n".join(lines) + "\n"


def build_srt(words: list[dict]) -> str:
    out = []
    for i, chunk in enumerate(chunk_words(words, max_words=7, max_chars=42), 1):
        text = " ".join(w["word"] for w in chunk)
        out.append(f"{i}\n{srt_time(chunk[0]['start'])} --> {srt_time(chunk[-1]['end'])}\n{text}\n")
    return "\n".join(out)
