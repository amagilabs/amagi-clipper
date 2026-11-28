"""--layout face: planning logic, model handling, and real-ffmpeg framing with a stand-in detector.

The stand-in treats a bright square as the face, so nothing is downloaded and OpenCV is not needed.
"""
import http.client
import io
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from amagi_clipper import cli, facecrop
from amagi_clipper.captions import build_ass
from amagi_clipper.facecrop import (MAX_POSITIONS, FaceCropUnavailable, Move, crop_x_expr, follow_face,
                                    parse_cuts, pick_face, plan_moves, read_ppm_stream, scene_cuts, time_moves)
from amagi_clipper.render import filter_graph, render_clip
from test_render_cli import fake_words, make_media, needs_ffmpeg


def bright_square(frame):
    ys, xs = np.nonzero((frame > 200).all(axis=2))
    if not len(xs):
        return []
    width = frame.shape[1]
    return [((xs.min() + xs.max() + 1) / 2 / width, (xs.max() - xs.min() + 1) / width)]


# ---------------------------------------------------------------- planning

def test_pick_face_takes_biggest_then_sticks_with_it():
    left, right = (0.2, 0.10), (0.8, 0.12)
    assert pick_face([left, right], None) == right
    assert pick_face([left, right], 0.21) == left          # slightly bigger stranger does not steal the frame
    assert pick_face([left, (0.8, 0.30)], 0.21) == (0.8, 0.30)
    assert pick_face([], 0.5) is None


def test_plan_holds_still_through_jitter_and_misses():
    samples = [None, 0.30, 0.32, None, 0.29, 0.31, 0.33, 0.30]
    moves = plan_moves(samples, fps=5)
    assert len(moves) == 1
    assert moves[0].x == pytest.approx(0.305, abs=0.01)


def test_plan_moves_only_after_the_face_stays_moved():
    blip = [0.3] * 10 + [0.8] * 3 + [0.3] * 10
    assert len(plan_moves(blip, fps=5)) == 1
    moved = [0.3] * 10 + [0.8] * 8
    moves = plan_moves(moved, fps=5)
    assert [m.x for m in moves] == [0.3, 0.8]
    assert (moves[1].seen_before, moves[1].seen_at) == (pytest.approx(1.8), pytest.approx(2.0))


def test_plan_ignores_brief_false_hit_at_the_start():
    moves = plan_moves([0.9] + [0.3] * 12, fps=5)
    assert [m.x for m in moves] == [0.3]
    assert moves[0].seen_at == 0.0


def test_plan_with_no_face_is_empty():
    assert plan_moves([None] * 20) == []
    assert plan_moves([]) == []


def test_time_moves_snaps_to_a_cut_between_sightings():
    moves = [Move(0.0, 0.0, 0.3), Move(1.8, 2.4, 0.8)]
    assert time_moves(moves, [(1.9, 0.1), (2.033, 0.6), (2.2, 0.2)], fps=5) == [(0.0, 0.3), (2.033, 0.8)]
    assert time_moves(moves, [(0.5, 0.9), (5.0, 0.9)], fps=5)[1][0] == pytest.approx(2.3)  # no cut nearby


def test_parse_cuts():
    log = ("[Parsed_metadata_2 @ 0x1] frame:0    pts:1000000 pts_time:1.5\n"
           "[Parsed_metadata_2 @ 0x1] lavfi.scene_score=0.193125\n")
    assert parse_cuts(log) == [(1.5, 0.193125)]


def test_crop_expr_single_and_switching():
    assert crop_x_expr([(0.0, 0.25)]) == "clip((0.2500)*iw-ow/2,0,iw-ow)"
    expr = crop_x_expr([(0.0, 0.25), (2.0, 0.75), (4.0, 0.5)])
    assert expr == ("clip(((0.2500*lt(t,1.999))+(0.7500*gte(t,1.999)*lt(t,3.999)+0.5000*gte(t,3.999)))"
                    "*iw-ow/2,0,iw-ow)")


def test_plan_ignores_a_lone_false_hit():
    assert plan_moves([None] * 100 + [0.9] + [None] * 200) == []


def test_plan_does_not_add_up_sightings_far_apart():
    moves = plan_moves([0.3] * 10 + [0.8] + [None] * 200 + [0.8] * 5, fps=5)
    assert [m.x for m in moves] == [0.3, 0.8]
    assert moves[1].seen_at == pytest.approx(211 / 5)    # not the lone hit at 2.0 s


def test_follow_face_caps_the_number_of_positions(monkeypatch):
    samples = ([0.2] * 6 + [0.8] * 6) * 40
    monkeypatch.setattr(facecrop, "MAX_POSITIONS", 10)
    monkeypatch.setattr(facecrop, "sample_frames", lambda *a: iter(samples))
    monkeypatch.setattr(facecrop, "track", lambda frames, detect: list(frames))
    monkeypatch.setattr(facecrop, "scene_cuts", lambda *a: [])
    positions, _ = follow_face(None, 0.0, 96.0, None)
    assert 1 <= len(positions) <= 10


def test_face_layout_without_a_face_is_the_center_crop():
    assert filter_graph("face", 1080, 1920, "c.ass") == filter_graph("crop", 1080, 1920, "c.ass")
    assert "crop=1080:1920:x='clip(" in filter_graph("face", 1080, 1920, "c.ass", positions=[(0.0, 0.2)])
    assert ":x=" not in filter_graph("crop", 1080, 1920, "c.ass", positions=[(0.0, 0.2)])


def test_read_ppm_stream():
    frame = b"P6\n2 1\n255\n" + bytes([10, 20, 30, 40, 50, 60])
    out = list(read_ppm_stream(io.BytesIO(frame * 2 + b"P6\n2 1\n255\n\x00")))   # trailing frame is cut short
    assert len(out) == 2
    assert out[0].tolist() == [[[30, 20, 10], [60, 50, 40]]]                     # RGB -> BGR
    with pytest.raises(RuntimeError):
        list(read_ppm_stream(io.BytesIO(b"JUNK\n1 1\n255\nabc")))


# ---------------------------------------------------------------- model and dependency

def test_download_rejects_a_wrong_checksum(tmp_path):
    dest = tmp_path / "model.onnx"
    with pytest.raises(FaceCropUnavailable, match="checksum"):
        facecrop.download_model(dest, opener=lambda *a, **k: io.BytesIO(b"not the model"))
    assert not dest.exists()


def test_interrupted_download_is_reported_not_raised_raw(tmp_path):
    def opener(*args, **kwargs):
        raise http.client.IncompleteRead(b"half")
    with pytest.raises(FaceCropUnavailable, match="could not download"):
        facecrop.download_model(tmp_path / "model.onnx", opener=opener)


def test_model_path_prefers_explicit_file(tmp_path, monkeypatch):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    assert facecrop.model_path(model) == model
    monkeypatch.setenv("AMAGI_CLIPPER_FACE_MODEL", str(model))
    assert facecrop.model_path() == model
    with pytest.raises(FaceCropUnavailable):
        facecrop.model_path(tmp_path / "missing.onnx")


@needs_ffmpeg
def test_missing_opencv_exits_2_before_transcribing(tmp_path, monkeypatch, capsys):
    src = make_media(tmp_path, video=True, seconds=2)
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: pytest.fail("transcribed first"))
    assert cli.main([str(src), "-o", str(tmp_path / "o"), "--layout", "face"]) == 2
    assert "amagi-clipper[face]" in capsys.readouterr().err


# ---------------------------------------------------------------- real ffmpeg

def two_shot_video(tmp_path):
    """640x360: 3 s with the square centered at x=0.2, hard cut, 3 s with it at x=0.8."""
    out = tmp_path / "shots.mp4"
    graph = ("color=c=0x102050:s=640x360:r=30:d=3,drawbox=x=98:y=120:w=60:h=60:color=white:t=fill[a];"
             "color=c=0x602010:s=640x360:r=30:d=3,drawbox=x=482:y=120:w=60:h=60:color=white:t=fill[b];"
             "[a][b]concat=n=2:v=1:a=0[v]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=6", "-filter_complex", graph,
                    "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


def gray_frames(path, width, height):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


@needs_ffmpeg
@pytest.mark.parametrize("start", [0.0, 1.0])
def test_follow_face_keeps_the_face_centered_across_a_cut(tmp_path, start):
    src = two_shot_video(tmp_path)
    duration = 6.0 - start
    cut = 3.0 - start
    assert [t for t, _ in scene_cuts(src, start, duration)] == [pytest.approx(cut, abs=0.02)]
    positions, seen = follow_face(src, start, duration, bright_square)
    assert seen == 1.0
    assert [x for _, x in positions] == [pytest.approx(0.2, abs=0.01), pytest.approx(0.8, abs=0.01)]
    assert positions[1][0] == pytest.approx(cut, abs=0.02)

    out = render_clip(src, start, duration, "face", 360, 640, tmp_path / "out", "clip_01",
                      build_ass([], 360, 640), positions=positions)
    frames = gray_frames(out, 360, 640)
    # every frame, including the ones either side of the cut, has the square in the middle
    for n, frame in enumerate(frames):
        face = bright_square(frame)
        assert face, f"frame {n}: square cropped out"
        assert face[0][0] == pytest.approx(0.5, abs=0.04), f"frame {n} off center"


@needs_ffmpeg
def test_render_accepts_many_positions(tmp_path):
    positions = [(n * 0.01, 0.2 if n % 2 else 0.8) for n in range(MAX_POSITIONS)]
    out = render_clip(two_shot_video(tmp_path), 0.0, 4.0, "face", 360, 640, tmp_path / "out", "clip_01",
                      build_ass([], 360, 640), positions=positions)
    assert out.stat().st_size > 0


@needs_ffmpeg
def test_center_crop_loses_the_off_center_face(tmp_path):
    """The control for the test above."""
    out = render_clip(two_shot_video(tmp_path), 0.0, 2.0, "crop", 360, 640, tmp_path / "out", "clip_01",
                      build_ass([], 360, 640))
    assert not bright_square(gray_frames(out, 360, 640)[15])


@needs_ffmpeg
def test_cli_face_layout_records_framing(tmp_path, monkeypatch, capsys):
    src = make_media(tmp_path, video=True)
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: fake_words())
    monkeypatch.setattr(cli, "load_detector", lambda model: lambda frame: [(0.2, 0.1)])
    rc = cli.main([str(src), "-o", str(tmp_path / "out"), "-n", "1", "--min", "15", "--max", "25",
                   "--layout", "face", "--size", "360x640"])
    run_dir = tmp_path / "out" / "talk"
    assert rc == 0
    clip = json.loads((run_dir / "clips.json").read_text(encoding="utf-8"))["clips"][0]
    assert clip["framing"] == [{"t": 0.0, "x": 0.2}]
    assert (run_dir / clip["file"]).stat().st_size > 0


def test_real_model_loads_when_available():
    cv2 = pytest.importorskip("cv2")
    cached = facecrop.cache_dir() / facecrop.MODEL_NAME
    if not cached.is_file():
        pytest.skip("face model not downloaded yet")
    assert cv2.__version__
    detect = facecrop.load_detector(cached)
    assert detect(np.zeros((360, 640, 3), np.uint8)) == []


def test_real_model_loads_from_a_non_ascii_folder(tmp_path):
    pytest.importorskip("cv2")
    cached = facecrop.cache_dir() / facecrop.MODEL_NAME
    if not cached.is_file():
        pytest.skip("face model not downloaded yet")
    folder = tmp_path / "Jos\u00e9 \u5f20"
    folder.mkdir()
    shutil.copy(cached, folder / facecrop.MODEL_NAME)
    detect = facecrop.load_detector(folder / facecrop.MODEL_NAME)
    assert detect(np.zeros((360, 640, 3), np.uint8)) == []
