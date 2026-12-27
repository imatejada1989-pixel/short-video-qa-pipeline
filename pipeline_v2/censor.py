"""Automatic nudity censor for template v3 (example look: tan feathered box, ~70% opacity).

Detection on the gameplay plate (cam PIP excluded):
  * censor: NudeNet 640m finds an explicit exposed part (breast/buttocks/genitals/anus) >= 0.45
  * flag:   explicit part 0.20-0.45, or a large skin blob (>= 12% of plate) together with an exposed
            body cue (armpits/belly/male chest >= 0.35) -> listed for Ymairis's review, never auto-posted
Skin color alone never censors: warm GTA roads/walls look like skin.
Boxes are shot-stable: one box per (shot, contiguous detection run), union of per-frame boxes,
grown generously, held for the whole run plus a time pad, never across a hard cut.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .template_v3 import CensorStyle


@dataclass(frozen=True)
class SkinDetection:
    score: float                               # largest blob area / frame area
    box: tuple[int, int, int, int] | None      # x, y, w, h in frame pixels
    skin_frac: float


@dataclass(frozen=True)
class BodyDetection:
    cls: str
    score: float
    box: tuple[int, int, int, int]             # x, y, w, h


EXPLICIT_CLASSES = frozenset({
    "FEMALE_BREAST_EXPOSED", "BUTTOCKS_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED",
})
BODY_CUE_CLASSES = frozenset({"ARMPITS_EXPOSED", "BELLY_EXPOSED", "MALE_BREAST_EXPOSED"})
NUDENET_MODEL = Path(os.environ.get("NUDENET_MODEL_PATH") or (Path(__file__).resolve().parent.parent / "models" / "640m.onnx"))


@dataclass(frozen=True)
class FrameVerdict:
    t: float
    detection: SkinDetection                   # region to cover (censor) or review (flag)
    level: str                                 # "censor" | "flag" | "clear"
    shot: int
    reason: str = ""


@dataclass(frozen=True)
class CensorSegment:
    start: float
    end: float
    box: tuple[int, int, int, int]
    shot: int
    peak_score: float


@dataclass(frozen=True)
class CensorPlan:
    segments: tuple[CensorSegment, ...]
    flagged: tuple[FrameVerdict, ...]
    verdicts: tuple[FrameVerdict, ...]

    @property
    def needs_review(self) -> bool:
        return bool(self.flagged)


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """YCbCr skin range (Chai & Ngan) plus an RGB guard; tuned to reject GTA courts/sky/foliage."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    ycc = (cr >= 135) & (cr <= 172) & (cb >= 85) & (cb <= 127) & (y >= 55) & (y <= 235)
    rgbg = (r > 90) & (g > 40) & (b > 20) & (r > g) & (r > b) & ((r - g) > 12) & ((r - b) > 25)
    return ycc & rgbg


def _components(grid: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4-connected components on a small boolean grid -> (area, x0, y0, x1, y1)."""
    h, w = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    comps = []
    for sy in range(h):
        for sx in range(w):
            if not grid[sy, sx] or seen[sy, sx]:
                continue
            q = deque([(sy, sx)])
            seen[sy, sx] = True
            area, x0, y0, x1, y1 = 0, sx, sy, sx, sy
            while q:
                cy, cx = q.popleft()
                area += 1
                x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comps.append((area, x0, y0, x1, y1))
    return comps


def detect_skin_region(
    rgb: np.ndarray,
    exclude: list[tuple[int, int, int, int]] | None = None,
    cell: int = 12,
    density: float = 0.55,
) -> SkinDetection:
    """Largest dense skin blob. `exclude` boxes (e.g. the cam PIP) are ignored."""
    H, W = rgb.shape[:2]
    m = skin_mask(rgb)
    for (x, y, w, h) in exclude or []:
        m[max(0, y): y + h, max(0, x): x + w] = False
    gh, gw = H // cell, W // cell
    if gh == 0 or gw == 0:
        return SkinDetection(0.0, None, float(m.mean()))
    dens = m[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    comps = _components(dens >= density)
    if not comps:
        return SkinDetection(0.0, None, float(m.mean()))
    area, x0, y0, x1, y1 = max(comps)
    score = area / float(gh * gw)
    box = (x0 * cell, y0 * cell, (x1 - x0 + 1) * cell, (y1 - y0 + 1) * cell)
    return SkinDetection(round(score, 4), box, round(float(m.mean()), 4))


def classify(det: SkinDetection, style: CensorStyle) -> str:
    """Skin-only level (kept for diagnostics). Skin alone never censors in v3."""
    if det.box is None:
        return "clear"
    if det.score >= style.censor_score:
        return "flag"
    return "clear"


def _union(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def judge_frame(
    rgb: np.ndarray,
    body: list[BodyDetection],
    style: CensorStyle,
    exclude: list[tuple[int, int, int, int]] | None = None,
) -> tuple[str, SkinDetection, str]:
    """Combine body-part detections with the skin blob. Returns (level, region, reason)."""
    skin = detect_skin_region(rgb, exclude=exclude)
    explicit = [d for d in body if d.cls in EXPLICIT_CLASSES]
    hard = [d for d in explicit if d.score >= style.explicit_censor]
    if hard:
        boxes = [d.box for d in hard]
        reason = ", ".join(f"{d.cls}:{d.score:.2f}" for d in hard)
        return "censor", SkinDetection(max(d.score for d in hard), _union(boxes), skin.skin_frac), reason
    soft = [d for d in explicit if d.score >= style.explicit_flag]
    cues = [d for d in body if d.cls in BODY_CUE_CLASSES and d.score >= style.body_cue]
    if soft:
        return "flag", SkinDetection(max(d.score for d in soft), _union([d.box for d in soft]), skin.skin_frac), (
            "low-confidence " + ", ".join(f"{d.cls}:{d.score:.2f}" for d in soft))
    if cues and skin.box is not None and skin.score >= style.censor_score:
        return "flag", skin, (
            f"large skin blob {skin.score:.2f} + " + ", ".join(f"{d.cls}:{d.score:.2f}" for d in cues))
    return "clear", skin, ""


_DETECTOR = None


def nudenet_detect(rgb: np.ndarray) -> list[BodyDetection]:
    """NudeNet 640m on one RGB frame (lazy-loaded). Raises if the model is missing."""
    global _DETECTOR
    if _DETECTOR is None:
        from nudenet import NudeDetector  # type: ignore[import-not-found]
        if not NUDENET_MODEL.exists():
            raise FileNotFoundError(f"NudeNet model missing: {NUDENET_MODEL}")
        _DETECTOR = NudeDetector(model_path=str(NUDENET_MODEL), inference_resolution=640)
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    out = []
    for d in _DETECTOR.detect(bgr):
        x, y, w, h = (int(v) for v in d["box"])
        out.append(BodyDetection(str(d["class"]), float(d["score"]), (x, y, w, h)))
    return out


def shot_ids(frames: list[np.ndarray], threshold: float) -> list[int]:
    """Hard-cut detection on 64x36 grey thumbnails (mean abs diff)."""
    ids, cur, prev = [], 0, None
    for f in frames:
        g = np.asarray(Image.fromarray(f).convert("L").resize((64, 36)), dtype=np.float32)
        if prev is not None and float(np.abs(g - prev).mean()) > threshold:
            cur += 1
        ids.append(cur)
        prev = g
    return ids


def _overlap_frac(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    return (ix * iy) / float(max(1, aw * ah))


def grow_box(box: tuple[int, int, int, int], W: int, H: int, style: CensorStyle) -> tuple[int, int, int, int]:
    x, y, w, h = box
    px, py = int(w * style.pad_frac), int(h * style.pad_frac)
    x0, y0, x1, y1 = x - px, y - py, x + w + px, y + h + py
    min_w = int(W * style.min_w_frac)
    if x1 - x0 < min_w:
        c = (x0 + x1) // 2
        x0, x1 = c - min_w // 2, c + min_w // 2
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    return (x0 // 2 * 2, y0 // 2 * 2, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)


def plan_censor(
    frames: list[np.ndarray],
    times: list[float],
    style: CensorStyle,
    exclude: list[tuple[int, int, int, int]] | None = None,
    duration_s: float | None = None,
    detector=None,
) -> CensorPlan:
    if not frames:
        return CensorPlan((), (), ())
    H, W = frames[0].shape[:2]
    shots = shot_ids(frames, style.cut_threshold)
    detector = detector or nudenet_detect
    verdicts = []
    for f, t, s in zip(frames, times, shots):
        body = detector(f)
        if exclude:
            body = [d for d in body if not any(_overlap_frac(d.box, e) > 0.5 for e in exclude)]
        level, region, reason = judge_frame(f, body, style, exclude=exclude)
        verdicts.append(FrameVerdict(round(t, 3), region, level, s, reason))
    step = (times[1] - times[0]) if len(times) > 1 else 0.25
    end_limit = duration_s if duration_s is not None else times[-1] + step

    segments: list[CensorSegment] = []
    run: list[FrameVerdict] = []

    def close_run() -> None:
        if not run:
            return
        xs0 = min(v.detection.box[0] for v in run)
        ys0 = min(v.detection.box[1] for v in run)
        xs1 = max(v.detection.box[0] + v.detection.box[2] for v in run)
        ys1 = max(v.detection.box[1] + v.detection.box[3] for v in run)
        box = grow_box((xs0, ys0, xs1 - xs0, ys1 - ys0), W, H, style)
        # Hold within the shot: from first to last hit, padded, but never across a cut.
        shot = run[0].shot
        shot_times = [v.t for v in verdicts if v.shot == shot]
        s0 = max(min(shot_times), run[0].t - style.time_pad_s)
        s1 = min(max(shot_times) + step, run[-1].t + step + style.time_pad_s, end_limit)
        segments.append(CensorSegment(round(s0, 3), round(s1, 3), box, shot, max(v.detection.score for v in run)))
        run.clear()

    for v in verdicts:
        if v.level == "censor" and (not run or (v.shot == run[-1].shot and v.t - run[-1].t <= 2.5 * step)):
            run.append(v)
        elif v.level == "censor":
            close_run()
            run.append(v)
        elif run and v.shot != run[-1].shot:
            close_run()
    close_run()
    flagged = tuple(v for v in verdicts if v.level == "flag")
    return CensorPlan(tuple(segments), flagged, tuple(verdicts))


def censor_overlay_png(path: Path, W: int, H: int, box: tuple[int, int, int, int], style: CensorStyle) -> Path:
    """Full-frame RGBA: tan rectangle at `opacity` with a soft ~feather_px edge."""
    x, y, w, h = box
    hexv = style.fill_hex.lstrip("#")
    rgb = tuple(int(hexv[i: i + 2], 16) for i in (0, 2, 4))
    alpha = Image.new("L", (W, H), 0)
    ImageDraw.Draw(alpha).rectangle([x, y, x + w - 1, y + h - 1], fill=int(round(255 * style.opacity)))
    if style.feather_px > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=style.feather_px / 2.0))
    img = Image.new("RGBA", (W, H), rgb + (0,))
    img.putalpha(alpha)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def sample_frames(video_path: Path, vf: str, fps: float) -> tuple[list[np.ndarray], list[float]]:
    """Sample frames after an ffmpeg filter chain (e.g. the v3 gameplay plate)."""
    with tempfile.TemporaryDirectory(prefix="censor_") as tmp:
        pat = Path(tmp) / "f_%05d.png"
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
             "-vf", f"fps={fps},{vf}", str(pat)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"censor sampling failed: {r.stderr[-400:]}")
        files = sorted(Path(tmp).glob("f_*.png"))
        frames = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    return frames, [i / fps for i in range(len(frames))]
