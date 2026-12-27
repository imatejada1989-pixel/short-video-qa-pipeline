"""Detect text already burned into a source edit (hooks, captions, CTAs, credits).

Stylized captions use a bright fill with a dark stroke, which gives many sharp dark<->bright
jumps along a row. Natural game scenes rarely do. Used by v3 to keep our overlays from
colliding with (or doubling) burned text.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TextBox:
    x: int
    y: int
    w: int
    h: int

    def intersects(self, other: "TextBox", pad: int = 0) -> bool:
        return not (
            self.x + self.w + pad <= other.x
            or other.x + other.w + pad <= self.x
            or self.y + self.h + pad <= other.y
            or other.y + other.h + pad <= self.y
        )


@dataclass(frozen=True)
class BurnedSample:
    t: float
    boxes: tuple[TextBox, ...]


def detect_text_bands(
    rgb: np.ndarray,
    jump: float = 95.0,
    min_transitions: int = 8,
    min_h: int = 10,
    dark_max: float = 60.0,
) -> list[TextBox]:
    """Return row-bands that look like stroked burned text in an RGB array."""
    a = rgb.astype(np.float32)
    if a.shape[0] < 2 or a.shape[1] < 2:
        return []
    d = np.abs(np.diff(a, axis=1)).max(axis=2)
    dark = a.max(axis=2) < dark_max
    edge = (d > jump) & (dark[:, 1:] | dark[:, :-1])
    rows = edge.sum(axis=1) >= min_transitions
    out: list[TextBox] = []
    start = None
    for y, v in enumerate(list(rows) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= min_h:
                xs = np.where(edge[start:y].any(axis=0))[0]
                if len(xs):
                    out.append(TextBox(int(xs.min()), start, int(xs.max() - xs.min() + 1), y - start))
            start = None
    return out


def detect_burned_text(
    video_path: Path,
    region: tuple[int, int, int, int],
    duration_s: float,
    fps: float = 4.0,
) -> list[BurnedSample]:
    """Sample `region` (x, y, w, h in source pixels) at `fps`; boxes are region-relative."""
    x, y, w, h = region
    samples: list[BurnedSample] = []
    with tempfile.TemporaryDirectory(prefix="burned_") as tmp:
        pat = Path(tmp) / "f_%05d.png"
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
             "-vf", f"fps={fps},crop={w}:{h}:{x}:{y}", str(pat)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"burned-text sampling failed: {r.stderr[-400:]}")
        for i, f in enumerate(sorted(Path(tmp).glob("f_*.png"))):
            t = i / fps
            if t > duration_s + 0.01:
                break
            arr = np.asarray(Image.open(f).convert("RGB"))
            samples.append(BurnedSample(t=round(t, 3), boxes=tuple(detect_text_bands(arr))))
    return samples


def boxes_active(samples: list[BurnedSample], t0: float, t1: float, step: float) -> list[TextBox]:
    """All boxes seen in samples overlapping [t0, t1] (each sample covers +-step/2)."""
    out: list[TextBox] = []
    for s in samples:
        if s.t + step / 2 >= t0 and s.t - step / 2 <= t1:
            out.extend(s.boxes)
    return out


def intervals_where(samples: list[BurnedSample], pred, step: float) -> list[tuple[float, float]]:
    """Merge sample times where pred(sample) is true into [start, end] intervals."""
    out: list[tuple[float, float]] = []
    for s in samples:
        if not pred(s):
            continue
        a, b = max(0.0, s.t - step / 2), s.t + step / 2
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out
