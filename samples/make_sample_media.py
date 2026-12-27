#!/usr/bin/env python3
"""Generate the fictional sample media used by the tests and the demo.

Everything here is drawn with numpy and ffmpeg test sources. No real footage,
no real people, no client media. Output files are labeled sample data.

  samples/media/layout_*.png          layout-detection frames (1080x1920)
  samples/media/sample_source_*.mp4   synthetic source clips for rendering
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
W, H = 1080, 1920


def _texture(rng: np.random.Generator, h: int, w: int, base: tuple[int, int, int], amp: int, block: int) -> np.ndarray:
    small = rng.integers(-amp, amp + 1, size=(h // block + 2, w // block + 2, 3))
    img = np.kron(small, np.ones((block, block, 1)))[:h, :w]
    out = np.clip(np.array(base)[None, None, :] + img, 0, 255)
    return out.astype(np.uint8)


def _gameplay(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Drawn blue-violet gradient with outlined shapes. Smooth, so the clip stays small,
    and free of the fine noise that the nudity detector mistook for skin."""
    y = np.linspace(0.0, 1.0, h)[:, None, None]
    x = np.linspace(0.0, 1.0, w)[None, :, None]
    base = np.array([70, 70, 130]) * (1 - y) + np.array([120, 110, 120]) * y + 20 * np.sin(x * 12)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(18):
        sx = int(rng.integers(0, w - 80)); sy = int(rng.integers(0, max(1, h - 80)))
        col = tuple(int(c) for c in rng.integers(70, 220, size=3))
        d.rectangle((sx, sy, sx + int(rng.integers(40, 160)), sy + int(rng.integers(30, 120))), outline=col, width=6)
    return np.asarray(im)


def _facecam(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """A drawn cartoon face on a warm background. Not a real person."""
    arr = _texture(rng, h, w, (70, 60, 90), 18, 24)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    cx, cy = w // 2, h // 2
    rw, rh = int(w * 0.20), int(h * 0.34)
    d.ellipse((cx - rw, cy - rh, cx + rw, cy + rh), fill=(222, 170, 130))
    d.ellipse((cx - rw // 2 - 14, cy - rh // 3 - 12, cx - rw // 2 + 14, cy - rh // 3 + 12), fill=(40, 30, 30))
    d.ellipse((cx + rw // 2 - 14, cy - rh // 3 - 12, cx + rw // 2 + 14, cy - rh // 3 + 12), fill=(40, 30, 30))
    d.arc((cx - rw // 2, cy, cx + rw // 2, cy + rh // 2), 20, 160, fill=(120, 50, 50), width=8)
    d.pieslice((cx - rw - 10, cy - rh - 30, cx + rw + 10, cy), 180, 360, fill=(60, 40, 30))
    return np.asarray(im)


def layout_top_cam_split(seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    frame = np.zeros((H, W, 3), np.uint8)
    split = 700
    frame[:split] = _facecam(rng, split, W)
    frame[split:] = _gameplay(rng, H - split, W)
    frame[split:split + 6] = 8  # hard edge between the cam band and the gameplay
    return Image.fromarray(frame)


def _pip(frame: np.ndarray, rng: np.random.Generator, x: int, y: int, w: int, h: int, border: int = 8) -> None:
    frame[y:y + h, x:x + w] = 250
    frame[y + border:y + h - border, x + border:x + w - border] = _facecam(rng, h - 2 * border, w - 2 * border)


def layout_top_pip(seed: int = 2) -> Image.Image:
    rng = np.random.default_rng(seed)
    frame = _gameplay(rng, H, W).copy()
    _pip(frame, rng, 250, 60, 580, 420)
    return Image.fromarray(frame)


def layout_bottom_pip(seed: int = 3) -> Image.Image:
    rng = np.random.default_rng(seed)
    frame = _gameplay(rng, H, W).copy()
    _pip(frame, rng, 250, 1380, 580, 420)
    return Image.fromarray(frame)


def layout_letterbox(seed: int = 4) -> Image.Image:
    rng = np.random.default_rng(seed)
    frame = np.full((H, W, 3), 10, np.uint8)
    gh = W * 9 // 16
    y0 = (H - gh) // 2
    frame[y0:y0 + gh] = _gameplay(rng, gh, W)
    return Image.fromarray(frame)


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


SPLIT_Y = 706  # just below the hard edge between the cam band and the gameplay
FPS = 30
SCROLL_PX_PER_FRAME = 9


def _moving_frame(base: np.ndarray, i: int) -> np.ndarray:
    """Frame i of the sample clip: the gameplay band scrolls sideways and two drawn
    blue / teal shapes travel across it, so every frame differs from the last.
    The cam band stays still so layout detection keeps seeing a top-cam split.
    All moving colours are blue or teal, never skin tones."""
    frame = base.copy()
    game = np.roll(base[SPLIT_Y:], (i * SCROLL_PX_PER_FRAME) % W, axis=1)
    im = Image.fromarray(game)
    d = ImageDraw.Draw(im)
    gh = game.shape[0]
    x1 = (60 + i * 11) % (W + 240) - 200
    y1 = int(gh * 0.30 + 90 * np.sin(i / 9.0))
    d.rounded_rectangle((x1, y1, x1 + 200, y1 + 130), radius=24, fill=(30, 90, 210), outline=(150, 200, 255), width=8)
    x2 = W - ((i * 8) % (W + 260)) - 40
    y2 = int(gh * 0.68 + 70 * np.cos(i / 11.0))
    d.ellipse((x2, y2, x2 + 170, y2 + 170), fill=(20, 170, 180), outline=(190, 240, 245), width=8)
    frame[SPLIT_Y:] = np.asarray(im)
    return frame


def source_clip(png: Path, dest: Path, seconds: float = 6.0) -> None:
    """Turn a layout frame into a clip with real frame-to-frame motion and a tone track (sample data)."""
    base = np.asarray(Image.open(png).convert("RGB"))
    n_frames = int(round(seconds * FPS))
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=495:sample_rate=48000:duration={seconds}",
        "-filter_complex", "[0:v]noise=alls=6:allf=t,format=yuv420p[v];[1:a][2:a]amix=inputs=2,volume=0.6[a]",
        "-map", "[v]", "-map", "[a]", "-t", str(seconds), "-r", str(FPS),
        "-c:v", "libx264", "-crf", "20", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k", str(dest),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n_frames):
        proc.stdin.write(_moving_frame(base, i).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed to write {dest.name}")


def ensure_source_clip(dest: Path | None = None, seconds: float = 6.0) -> Path:
    """Generate the synthetic top-cam source clip if it is not already on disk."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    png = MEDIA / "layout_top_cam_split_sample.png"
    if not png.exists():
        layout_top_cam_split().save(png)
    dest = dest or MEDIA / "sample_source_novaplays_top_cam.mp4"
    if not dest.exists():
        source_clip(png, dest, seconds)
    return dest


def main() -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    frames = {
        "layout_top_cam_split_sample.png": layout_top_cam_split(),
        "layout_top_pip_sample.png": layout_top_pip(),
        "layout_bottom_pip_sample.png": layout_bottom_pip(),
        "layout_letterbox_sample.png": layout_letterbox(),
    }
    for name, im in frames.items():
        im.save(MEDIA / name)
    print(f"wrote sample media to {MEDIA.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
