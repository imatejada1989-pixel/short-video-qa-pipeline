"""Source-layout detection and 4K hook-top / cam / gameplay composition helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


def even(n: int) -> int:
    return int(n) // 2 * 2


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def clamp(self, frame_w: int, frame_h: int) -> "Rect":
        x = max(0, even(self.x))
        y = max(0, even(self.y))
        w = even(min(self.w, frame_w - x))
        h = even(min(self.h, frame_h - y))
        w = max(64, w)
        h = max(64, h)
        if x + w > frame_w:
            x = even(max(0, frame_w - w))
        if y + h > frame_h:
            y = even(max(0, frame_h - h))
        return Rect(x, y, w, h)


@dataclass(frozen=True)
class SourceLayout:
    mode: str
    cam: Rect | None
    gameplay: Rect | None
    frame_w: int
    frame_h: int
    confidence: float
    notes: str

    @property
    def has_cam(self) -> bool:
        return self.cam is not None and self.mode not in {"no_cam", "letterboxed_no_cam"}


def _skin_frac(rgb: np.ndarray) -> float:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    m = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & ((r - g) > 15)
    return float(m.mean()) if rgb.size else 0.0


def _hf(gray: np.ndarray) -> float:
    if gray.size < 16:
        return 0.0
    return float(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean())


def _white_border_pips(arr: np.ndarray) -> list[tuple[float, Rect]]:
    """Find boxed facecams with a bright (near-white) rectangular border."""
    h, w, _ = arr.shape
    mn = arr.min(axis=2)
    mx = arr.max(axis=2)
    white = (mn > 200) & ((mx - mn) < 40)
    rs = white.mean(axis=1)
    # rows that look like a horizontal border (a long contiguous white run)
    border_rows: list[tuple[int, int, int, float]] = []
    min_run = max(24, int(w * 0.22))
    for y in range(h):
        if rs[y] < 0.18:
            continue
        xs = np.where(white[y])[0]
        if len(xs) < min_run:
            continue
        # longest run
        best_s, best_e, s = int(xs[0]), int(xs[0]), int(xs[0])
        prev = int(xs[0])
        for v in xs[1:]:
            v = int(v)
            if v == prev + 1:
                prev = v
                continue
            if prev - s > best_e - best_s:
                best_s, best_e = s, prev
            s, prev = v, v
        if prev - s > best_e - best_s:
            best_s, best_e = s, prev
        run = best_e - best_s + 1
        if run >= min_run:
            border_rows.append((y, best_s, best_e, run / w))
    if len(border_rows) < 2:
        return []
    found: list[tuple[float, Rect]] = []
    for i, (y0, x0a, x0b, f0) in enumerate(border_rows):
        for y1, x1a, x1b, f1 in border_rows[i + 1 :]:
            hh = y1 - y0
            if hh < int(h * 0.10) or hh > int(h * 0.48):
                continue
            xa = max(min(x0a, x1a) - 2, 0)
            xb = min(max(x0b, x1b) + 2, w - 1)
            ww = xb - xa
            if ww < int(w * 0.25) or ww > int(w * 0.90):
                continue
            aspect = ww / max(hh, 1)
            if aspect < 1.05 or aspect > 2.5:
                continue
            # vertical borders should also be bright
            left = white[y0:y1, xa : min(xa + 4, w)].mean()
            right = white[y0:y1, max(xb - 3, 0) : xb + 1].mean()
            if left < 0.15 or right < 0.15:
                continue
            area = (ww * hh) / (w * h)
            if area < 0.035 or area > 0.40:
                continue
            score = (f0 + f1) / 2 + 0.3 * (left + right) + 0.2 * area
            found.append((score, Rect(xa, y0, ww, hh)))
    found.sort(key=lambda t: t[0], reverse=True)
    return found


def detect_layout_from_image(im: Image.Image) -> SourceLayout:
    """Classify one RGB frame: boxed cam, full-width top cam, letterbox, or no cam."""
    rgb_full = np.asarray(im.convert("RGB"))
    H, W = rgb_full.shape[0], rgb_full.shape[1]
    # Work on a modest preview for speed; map rects back to source pixels.
    tw = 360
    th = max(64, int(round(H * tw / W)))
    small_im = im.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
    small = np.asarray(small_im, dtype=np.uint8)
    gray = small.astype(np.float32).mean(axis=2)
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))

    top_hf = _hf(gray[: int(th * 0.18)])
    mid_hf = _hf(gray[int(th * 0.28) : int(th * 0.72)])
    bot_hf = _hf(gray[int(th * 0.82) :])
    letterbox = mid_hf > 1.6 * max(top_hf, 1e-6) and mid_hf > 1.6 * max(bot_hf, 1e-6)

    pips = [] if letterbox else _white_border_pips(small)
    mode = "no_cam"
    cam: Rect | None = None
    confidence = 0.0
    notes: list[str] = []

    if letterbox:
        mode = "letterboxed_no_cam"
        confidence = 0.8
        notes.append(
            f"letterboxed gameplay (hf top/mid/bot {top_hf:.2f}/{mid_hf:.2f}/{bot_hf:.2f}); no streamer cam"
        )

    if pips and not letterbox:
        score, rect = pips[0]
        sx = int(rect.x * W / tw)
        sy = int(rect.y * H / th)
        sw = int(rect.w * W / tw)
        sh = int(rect.h * H / th)
        cam = Rect(sx, sy, sw, sh).clamp(W, H)
        loc = "top" if (cam.y + cam.h / 2) < H * 0.5 else "bottom"
        mode = "top_pip" if loc == "top" else "bottom_pip"
        confidence = min(1.0, 0.5 + score)
        notes.append(f"white-border {loc} pip {cam.w}x{cam.h} at ({cam.x},{cam.y}) score={score:.2f}")

    # Full-width top cam (e.g. already-stacked stream layout) — only if no strong pip
    # and the top region actually looks like a face cam, not a title card.
    if mode in {"no_cam"} and not letterbox:
        row = gy.mean(axis=1)
        k = np.ones(5) / 5
        sm = np.convolve(row, k, mode="same")
        band = sm.copy()
        band[: int(th * 0.16)] = 0
        band[int(th * 0.62) :] = 0
        ydiv = int(band.argmax())
        med = float(np.median(sm[int(th * 0.16) : int(th * 0.62)]) + 1e-6)
        split_r = float(sm[ydiv] / med)
        if 0.18 * th < ydiv < 0.55 * th and split_r >= 2.4:
            top = small[:ydiv]
            skin = _skin_frac(top)
            if skin >= 0.03:
                y = int(ydiv * H / th)
                cam = Rect(0, 0, even(W), even(y)).clamp(W, H)
                mode = "top_cam_split"
                confidence = min(1.0, 0.35 + 0.08 * split_r + 0.5 * min(skin, 0.2) / 0.2)
                notes.append(f"top-cam split y={y} ratio={split_r:.1f} skin={skin:.3f}")
            else:
                notes.append(
                    f"ignored split y={int(ydiv * H / th)} ratio={split_r:.1f} (top skin {skin:.3f} looks like a title card, not a cam)"
                )

    if cam is not None:
        if mode == "bottom_pip":
            gh = even(max(64, cam.y - 4))
            gameplay = Rect(0, 0, even(W), gh).clamp(W, H)
        elif mode in {"top_pip", "top_cam_split"}:
            gy0 = even(cam.y + cam.h + 4)
            gameplay = Rect(0, gy0, even(W), even(max(64, H - gy0))).clamp(W, H)
        else:
            gameplay = Rect(0, 0, even(W), even(H)).clamp(W, H)
    elif mode == "letterboxed_no_cam":
        # 16:9 landscape window, typically centered in a 9:16 frame.
        gh = even(int(W * 9 / 16))
        gy0 = even(max(0, (H - gh) // 2))
        gameplay = Rect(0, gy0, even(W), gh).clamp(W, H)
        notes.append("gameplay is the sharp center window; blurred letterbox bars are not used as a cam")
    else:
        gameplay = Rect(0, 0, even(W), even(H)).clamp(W, H)
        notes.append("no separate streamer-cam region detected; gameplay fills the frame under the hook")

    return SourceLayout(
        mode=mode,
        cam=cam,
        gameplay=gameplay,
        frame_w=W,
        frame_h=H,
        confidence=confidence,
        notes="; ".join(notes) if notes else mode,
    )


def detect_source_layout(video_path: Path, sample_times: list[float] | None = None, source_crop: tuple[int, int, int, int] | None = None) -> SourceLayout:
    """Sample a few frames and vote on the source layout. Never invents a cam."""
    from .render import probe_video, RenderError
    import subprocess
    import tempfile

    probe = probe_video(video_path)
    crop_w, crop_h = (source_crop[2], source_crop[3]) if source_crop else (probe.width, probe.height)
    dur = max(0.5, probe.duration_s)
    if sample_times is None:
        sample_times = [
            min(1.0, dur * 0.15),
            min(max(1.5, dur * 0.4), max(0.4, dur - 0.2)),
            min(max(2.0, dur * 0.7), max(0.5, dur - 0.15)),
        ]
    layouts: list[SourceLayout] = []
    with tempfile.TemporaryDirectory(prefix="layout_") as tmp:
        tmp_p = Path(tmp)
        for i, ts in enumerate(sample_times):
            dest = tmp_p / f"f{i}.png"
            r = subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{max(0.0, ts):.3f}", "-i", str(video_path),
                    "-frames:v", "1", str(dest),
                ],
                capture_output=True, text=True,
            )
            if r.returncode != 0 or not dest.exists():
                continue
            im = Image.open(dest)
            if source_crop:
                x, y, w, h = source_crop
                im = im.crop((x, y, x + w, y + h))
            layouts.append(detect_layout_from_image(im))
    if not layouts:
        raise RenderError(f"Could not sample frames for layout detection: {video_path}")
    # Majority vote, prefer pip/split over no_cam if any confident cam exists.
    cam_layouts = [L for L in layouts if L.has_cam]
    if cam_layouts:
        modes = [L.mode for L in cam_layouts]
        mode = max(set(modes), key=modes.count)
        chosen = [L for L in cam_layouts if L.mode == mode]
        # median rect
        xs = sorted(L.cam.x for L in chosen)  # type: ignore[union-attr]
        ys = sorted(L.cam.y for L in chosen)  # type: ignore[union-attr]
        ws = sorted(L.cam.w for L in chosen)  # type: ignore[union-attr]
        hs = sorted(L.cam.h for L in chosen)  # type: ignore[union-attr]
        mid = len(chosen) // 2
        cam = Rect(xs[mid], ys[mid], ws[mid], hs[mid]).clamp(crop_w, crop_h)
        if mode == "bottom_pip":
            gameplay = Rect(0, 0, even(crop_w), even(max(64, cam.y - 4))).clamp(crop_w, crop_h)
        else:
            gy0 = even(cam.y + cam.h + 4)
            gameplay = Rect(0, gy0, even(crop_w), even(max(64, crop_h - gy0))).clamp(crop_w, crop_h)
        notes = chosen[0].notes
        conf = float(np.mean([L.confidence for L in chosen]))
        return SourceLayout(mode, cam, gameplay, probe.width, probe.height, conf, notes)
    # no cam
    base = layouts[0]
    return SourceLayout(
        mode=base.mode,
        cam=None,
        gameplay=base.gameplay,
        frame_w=crop_w,
        frame_h=crop_h,
        confidence=float(np.mean([L.confidence for L in layouts])),
        notes=base.notes,
    )


