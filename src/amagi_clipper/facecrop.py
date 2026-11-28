"""Face-following framing for --layout face (the biggest face, not necessarily the one talking).

A few frames per second are checked for faces. The 9:16 window holds still until
the face being followed has clearly moved for about a second, then jumps to it.
When the footage has a camera cut at that moment, the jump lands on the cut.

Needs the optional OpenCV dependency. The detector is OpenCV's YuNet model
(MIT licence, from opencv_zoo), downloaded once and checked against a pinned hash.
"""
from __future__ import annotations

import hashlib
import http.client
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Iterator, NamedTuple

import numpy as np

from .media import ToolMissing, log, require

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + MODEL_NAME
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_MAX_BYTES = 2_000_000

SAMPLE_FPS = 5.0
DETECT_WIDTH = 640
MIN_SCORE = 0.6
MIN_FACE_WIDTH = 0.03   # share of frame width; smaller hits are posters and thumbnails
DEADBAND = 0.06         # share of frame width the face may wander before the window moves
HOLD_S = 1.0            # how long the face must stay in the new spot
KEEP_RATIO = 0.75       # keep following the same face unless another is this much bigger
CUT_FLOOR = 0.08        # lowest ffmpeg scene score taken as a camera cut; only used near a face jump
MAX_POSITIONS = 300     # keeps the crop expression well inside the Windows command-line limit

Face = tuple[float, float]  # (horizontal center, width), both as a share of frame width
Detector = Callable[[np.ndarray], list[Face]]


class FaceCropUnavailable(ToolMissing):
    pass


class Move(NamedTuple):
    seen_before: float  # last sample time on the previous position
    seen_at: float      # first sample time on this position
    x: float            # face center to hold, as a share of frame width


# ---------------------------------------------------------------- model and detector

def cache_dir() -> Path:
    return Path(os.environ.get("AMAGI_CLIPPER_CACHE") or Path.home() / ".cache" / "amagi-clipper")


def download_model(dest: Path, opener=urllib.request.urlopen) -> Path:
    log(f"downloading the face model (about 230 KB, once) from {MODEL_URL}")
    try:
        with opener(MODEL_URL, timeout=60) as response:
            data = response.read(MODEL_MAX_BYTES + 1)
    except (OSError, http.client.HTTPException) as e:
        raise FaceCropUnavailable(f"could not download the face model: {e}. Download {MODEL_URL} yourself "
                                  "and pass --face-model PATH") from e
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise FaceCropUnavailable("the downloaded face model does not match its checksum, so it was not saved")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return dest


def model_path(explicit: str | Path | None = None) -> Path:
    """--face-model, then AMAGI_CLIPPER_FACE_MODEL, then the cached download."""
    chosen = explicit or os.environ.get("AMAGI_CLIPPER_FACE_MODEL")
    if chosen:
        path = Path(chosen)
        if not path.is_file():
            raise FaceCropUnavailable(f"face model not found: {path}")
        return path
    path = cache_dir() / MODEL_NAME
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
        return path
    return download_model(path)


def _create_net(cv2, path: Path):
    settings = ((320, 320), MIN_SCORE, 0.3, 50)
    try:
        return cv2.FaceDetectorYN.create(str(path), "", *settings)
    except cv2.error:
        # OpenCV on Windows cannot open some non-ASCII paths (an accented user name): hand it the bytes.
        data = np.frombuffer(path.read_bytes(), np.uint8)
        return cv2.FaceDetectorYN.create("onnx", data, np.empty(0, np.uint8), *settings)


def load_detector(model: str | Path | None = None) -> Detector:
    try:
        import cv2
    except ImportError as e:
        raise FaceCropUnavailable('--layout face needs OpenCV: install with pip install "amagi-clipper[face]" '
                                  "(pipx: pipx inject amagi-clipper opencv-python-headless)") from e
    path = model_path(model)
    try:
        net = _create_net(cv2, path)
    except (cv2.error, AttributeError, TypeError) as e:
        raise FaceCropUnavailable(f"OpenCV {cv2.__version__} could not load the face model {path}: {e}") from e

    def detect(frame: np.ndarray) -> list[Face]:
        height, width = frame.shape[:2]
        try:
            net.setInputSize((width, height))
            _, found = net.detect(frame)
        except cv2.error as e:
            raise RuntimeError(f"face detection failed: {e}") from e
        if found is None:
            return []
        return [(float(f[0] + f[2] / 2) / width, float(f[2]) / width)
                for f in found if f[2] >= MIN_FACE_WIDTH * width]

    return detect


# ---------------------------------------------------------------- reading the video

def read_ppm_stream(stream) -> Iterator[np.ndarray]:
    """Yield BGR frames from ffmpeg's back-to-back PPM images (each one carries its own size)."""
    while True:
        magic = stream.readline()
        if not magic:
            return
        size, depth = stream.readline().split(), stream.readline().strip()
        if magic.strip() != b"P6" or len(size) != 2 or depth != b"255":
            raise RuntimeError("unexpected frame data from ffmpeg")
        width, height = int(size[0]), int(size[1])
        data = stream.read(width * height * 3)
        if len(data) < width * height * 3:
            return
        yield np.frombuffer(data, np.uint8).reshape(height, width, 3)[:, :, ::-1].copy()


def _input_args(src: Path, start: float, duration: float) -> list[str]:
    return ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src), "-map", "0:v:0"]


def sample_frames(src: Path, start: float, duration: float, fps: float = SAMPLE_FPS) -> Iterator[np.ndarray]:
    """Frames at `fps`, at most DETECT_WIDTH wide, rotated the same way the render will see them."""
    require("ffmpeg")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", *_input_args(src, start, duration),
           "-vf", f"fps={fps:g},scale=w='min({DETECT_WIDTH},iw)':h=-2",
           "-f", "image2pipe", "-c:v", "ppm", "-"]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        try:
            yield from read_ppm_stream(proc.stdout)
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError("ffmpeg could not read frames for face tracking: "
                                   + errors.read().decode("utf-8", "replace").strip()[-400:])
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait()


def parse_cuts(metadata_log: str) -> list[tuple[float, float]]:
    """(time, scene score) pairs from ffmpeg's metadata=print output."""
    found = re.findall(r"pts_time:\s*(\d+(?:\.\d+)?)\s*\n[^\n]*lavfi\.scene_score=(\d+(?:\.\d+)?)", metadata_log)
    return [(float(t), float(score)) for t, score in found]


def scene_cuts(src: Path, start: float, duration: float) -> list[tuple[float, float]]:
    """(seconds from `start`, score) of frames that may begin a new shot."""
    require("ffmpeg")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", *_input_args(src, start, duration),
         "-vf", f"scale=320:-2,select='gt(scene,{CUT_FLOOR})',metadata=print", "-an", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg scene detection failed: {proc.stderr.strip()[-400:]}")
    return parse_cuts(proc.stderr)


# ---------------------------------------------------------------- planning the window

def pick_face(faces: list[Face], previous: float | None) -> Face | None:
    """The biggest face, except that the one already being followed wins over a slightly bigger one."""
    if not faces:
        return None
    biggest = max(faces, key=lambda f: f[1])
    if previous is None:
        return biggest
    nearest = min(faces, key=lambda f: abs(f[0] - previous))
    return nearest if nearest[1] >= KEEP_RATIO * biggest[1] else biggest


def track(frames: Iterable[np.ndarray], detect: Detector) -> list[float | None]:
    """One horizontal face position per frame, None where no face was found."""
    positions: list[float | None] = []
    previous = None
    for frame in frames:
        face = pick_face(detect(frame), previous)
        if face:
            previous = face[0]
        positions.append(face[0] if face else None)
    return positions


def plan_moves(samples: list[float | None], fps: float = SAMPLE_FPS,
               deadband: float = DEADBAND, hold_s: float = HOLD_S) -> list[Move]:
    """Turn jittery per-sample positions into a few held positions.

    Empty if no face was seen for at least `hold_s` worth of samples.
    """
    need = max(1, round(hold_s * fps))
    segments: list[dict] = []
    pending: list[tuple[int, float]] = []
    anchor = 0.0
    for i, x in enumerate(samples):
        if x is None:
            continue
        if not segments:
            anchor = x
            segments.append({"first": i, "last": i, "before": 0, "values": [x]})
        elif abs(x - anchor) <= deadband:
            segments[-1]["values"].append(x)
            segments[-1]["last"] = i
            pending = []
        else:
            # sightings far apart in time, or in different places, do not add up to one hold
            if pending and (i - pending[-1][0] > need or abs(x - median(v for _, v in pending)) > deadband):
                pending = []
            pending.append((i, x))
            if len(pending) >= need:
                values = [v for _, v in pending]
                segments.append({"first": pending[0][0], "last": i, "before": segments[-1]["last"],
                                 "values": values})
                anchor = median(values)
                pending = []
    # A first position seen only briefly is usually a false hit: start on the next one instead.
    if len(segments) > 1 and len(segments[0]["values"]) < need:
        segments.pop(0)
    # A stray hit or two in the whole clip (a poster, a reflection) is not a face to follow.
    if len(segments) == 1 and len(segments[0]["values"]) < need:
        return []
    return [Move(s["before"] / fps if n else 0.0, s["first"] / fps if n else 0.0, float(median(s["values"])))
            for n, s in enumerate(segments)]


def time_moves(moves: list[Move], cuts: list[tuple[float, float]],
               fps: float = SAMPLE_FPS) -> list[tuple[float, float]]:
    """(start time, x) per held position. The strongest camera cut between the two sightings sets the exact time."""
    timed: list[tuple[float, float]] = []
    slack = 0.5 / fps
    for n, move in enumerate(moves):
        if n == 0:
            timed.append((0.0, move.x))
            continue
        near = [(score, t) for t, score in cuts if move.seen_before - slack <= t <= move.seen_at + slack]
        when = max(near)[1] if near else move.seen_at - slack
        timed.append((max(when, timed[-1][0]), move.x))
    return timed


def _balanced_sum(terms: list[str]) -> str:
    """a+b+c... nested as a tree: ffmpeg rejects a flat chain of about 100 terms."""
    if len(terms) <= 2:
        return "+".join(terms)
    half = len(terms) // 2
    return f"({_balanced_sum(terms[:half])})+({_balanced_sum(terms[half:])})"


def crop_x_expr(positions: list[tuple[float, float]]) -> str:
    """ffmpeg crop `x` expression that keeps each held face position centered, clamped to the frame."""
    terms = []
    for n, (start, x) in enumerate(positions):
        term = f"{x:.4f}"
        if n:
            term += f"*gte(t,{start - 0.001:.3f})"
        if n + 1 < len(positions):
            term += f"*lt(t,{positions[n + 1][0] - 0.001:.3f})"
        terms.append(term)
    return f"clip(({_balanced_sum(terms)})*iw-ow/2,0,iw-ow)"


def follow_face(src: Path, start: float, duration: float, detect: Detector) -> tuple[list[tuple[float, float]], float]:
    """Return (held positions over the clip, share of samples with a face)."""
    samples = track(sample_frames(src, start, duration), detect)
    hold = HOLD_S
    moves = plan_moves(samples, hold_s=hold)
    while len(moves) > MAX_POSITIONS:  # a very long clip with a restless face: ask for longer holds
        hold *= 2
        moves = plan_moves(samples, hold_s=hold)
    cuts = scene_cuts(src, start, duration) if len(moves) > 1 else []
    seen = sum(x is not None for x in samples) / len(samples) if samples else 0.0
    return time_moves(moves, cuts), seen
