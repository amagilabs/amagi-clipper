"""Integration tests: real ffmpeg, a fake transcript (no Whisper download)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from amagi_clipper import cli
from amagi_clipper.media import parse_probe, probe
from amagi_clipper.render import filter_graph

FIXTURE = Path(__file__).parent / "fixtures" / "demo_episode.m4a"
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not on PATH")


def fake_words(total=60.0, wps=2.5):
    """Six 9-second sentences with 1 s pauses between them."""
    text = "Here is why short clips win every single time for a small podcast."
    words, t = [], 0.5
    while t + 10 < total:
        toks = text.split()
        step = 9.0 / len(toks)
        for w in toks:
            words.append({"start": round(t, 3), "end": round(t + step * 0.8, 3), "word": w})
            t += step
        t += 1.0
    return {"language": "en", "duration": total, "model": "fake", "words": words}


def make_media(tmp_path, video: bool, seconds=60):
    out = tmp_path / ("talk.mp4" if video else "talk.m4a")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}"]
    if video:
        cmd += ["-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:duration={seconds}",
                "-map", "1:v", "-map", "0:a", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    return out


def ffprobe_json(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_parse_probe_ignores_cover_art():
    data = {"format": {"duration": "12.5"}, "streams": [
        {"codec_type": "audio"},
        {"codec_type": "video", "width": 600, "height": 600, "disposition": {"attached_pic": 1}},
    ]}
    info = parse_probe(data)
    assert info == {"duration": 12.5, "has_video": False, "has_audio": True, "width": None, "height": None}


def test_filter_graph_layouts():
    assert "crop=1080:1920" in filter_graph("crop", 1080, 1920, "c.ass")
    assert "boxblur" in filter_graph("blur", 1080, 1920, "c.ass")
    assert "showwaves" in filter_graph("audiogram", 1080, 1920, "c.ass")
    assert filter_graph("crop", 720, 1280, "clip_01.ass").endswith("subtitles=filename='clip_01.ass'[v]")
    with pytest.raises(ValueError):
        filter_graph("zoom", 1080, 1920, "c.ass")


def test_parse_size():
    assert cli.parse_size("720x1280") == (720, 1280)
    for bad in ("720", "721x1280", "big"):
        with pytest.raises(Exception):
            cli.parse_size(bad)


def test_missing_input_exits_2(tmp_path, capsys):
    assert cli.main([str(tmp_path / "nope.mp4")]) == 2
    assert "no such file" in capsys.readouterr().err


@needs_ffmpeg
@pytest.mark.parametrize("video,layout", [(True, "crop"), (True, "blur"), (False, "auto")])
def test_cli_renders_vertical_captioned_clips(tmp_path, monkeypatch, capsys, video, layout):
    src = make_media(tmp_path, video)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: fake_words())
    out = tmp_path / "out"
    rc = cli.main([str(src), "-o", str(out), "-n", "2", "--min", "15", "--max", "25",
                   "--layout", layout, "--size", "360x640"])
    stdout = capsys.readouterr().out.strip().splitlines()
    assert rc == 0
    run_dir = Path(stdout[-1])
    assert run_dir == out / "talk"
    report = json.loads((run_dir / "clips.json").read_text(encoding="utf-8"))
    assert len(report["clips"]) == 2
    for clip in report["clips"]:
        mp4 = run_dir / clip["file"]
        info = ffprobe_json(mp4)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        assert (v["width"], v["height"]) == (360, 640)
        assert any(s["codec_type"] == "audio" for s in info["streams"])
        assert abs(float(info["format"]["duration"]) - clip["duration"]) < 0.6
        assert 15 <= clip["end"] - clip["start"] <= 26
        assert (run_dir / clip["file"].replace(".mp4", ".srt")).read_text(encoding="utf-8").startswith("1\n")
        assert (run_dir / clip["file"].replace(".mp4", ".ass")).exists()
    assert "## 1." in (run_dir / "clips.md").read_text(encoding="utf-8")
    assert (run_dir / "transcript.json").exists()


@needs_ffmpeg
def test_cli_dry_run_reuses_cached_transcript(tmp_path, monkeypatch, capsys):
    src = make_media(tmp_path, video=False)
    calls = []

    def fake(*a, **k):
        calls.append(1)
        return fake_words()

    monkeypatch.setattr(cli, "transcribe", fake)
    args = [str(src), "-o", str(tmp_path / "out"), "-n", "3", "--min", "15", "--max", "25", "--dry-run", "--model", "fake"]
    assert cli.main(args) == 0
    assert cli.main(args) == 0
    assert len(calls) == 1
    run_dir = tmp_path / "out" / "talk"
    assert not list(run_dir.glob("*.mp4"))
    assert "not rendered" in (run_dir / "clips.md").read_text(encoding="utf-8")


@needs_ffmpeg
def test_cli_blur_on_audio_only_is_an_error(tmp_path, monkeypatch, capsys):
    src = make_media(tmp_path, video=False)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: fake_words())
    assert cli.main([str(src), "-o", str(tmp_path / "o"), "--min", "15", "--max", "25", "--layout", "blur"]) == 2
    assert "needs a video track" in capsys.readouterr().err


@needs_ffmpeg
def test_cli_too_short_exits_1(tmp_path, monkeypatch, capsys):
    src = make_media(tmp_path, video=False, seconds=12)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: fake_words(total=12))
    assert cli.main([str(src), "-o", str(tmp_path / "o")]) == 1
    assert "Try a lower --min" in capsys.readouterr().err


@needs_ffmpeg
def test_fixture_is_audio_only():
    info = probe(FIXTURE)
    assert info["has_audio"] and not info["has_video"]
    assert 130 < info["duration"] < 160


@pytest.mark.skipif(os.environ.get("AMAGI_CLIPPER_E2E") != "1", reason="set AMAGI_CLIPPER_E2E=1 to run Whisper end to end")
@needs_ffmpeg
def test_end_to_end_with_whisper(tmp_path, capsys):
    """Real faster-whisper (tiny) on the demo episode. Downloads the model on first run."""
    rc = cli.main([str(FIXTURE), "-o", str(tmp_path), "-n", "2", "--model", "tiny", "--size", "360x640"])
    assert rc == 0
    report = json.loads((tmp_path / "demo_episode" / "clips.json").read_text(encoding="utf-8"))
    assert len(report["clips"]) == 2
    hooks = " ".join(c["hook"].lower() for c in report["clips"])
    assert "truth" in hooks or "clips fail" in hooks or "stop paying" in hooks


def test_transcribe_falls_back_to_cpu_when_auto_gpu_fails(monkeypatch):
    from amagi_clipper import media

    monkeypatch.setattr(media, "pick_device", lambda d: ("cuda", "float16"))
    calls = []

    def run(wav, model, dev, compute, lang):
        calls.append(dev)
        if dev == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return {"language": "en", "duration": 1.0, "model": model, "words": []}

    assert media.transcribe(Path("x.wav"), "tiny", "auto", run=run)["model"] == "tiny"
    assert calls == ["cuda", "cpu"]
    calls.clear()
    with pytest.raises(RuntimeError):
        media.transcribe(Path("x.wav"), "tiny", "cuda", run=run)
    assert calls == ["cuda"]
