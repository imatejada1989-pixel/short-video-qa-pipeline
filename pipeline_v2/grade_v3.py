"""Template v3 grade: natural, punchy, clear (example look) with auto-calibration.

Chain (gameplay): eq saturation -> colortemperature (warm, lightness preserved) ->
huesaturation on reds (skin protection) -> mild S-curve. CAS sharpening is applied after scaling.
Calibration searches saturation/temperature on sampled plate frames so measured ffmpeg
signalstats SATAVG / VAVG land in the template bands (example: SATAVG 11.6-16.4, VAVG 133.6).
"""
from __future__ import annotations

import re
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .template_v3 import GradeV3


@dataclass(frozen=True)
class GradeParams:
    saturation: float
    temperature_k: int
    satavg: float | None = None
    vavg: float | None = None
    in_band: bool = False


def grade_chain(p: GradeParams, g: GradeV3) -> str:
    return (
        f"eq=saturation={p.saturation:.3f},"
        f"colortemperature=temperature={p.temperature_k}:mix=1:pl=1,"
        f"huesaturation=saturation={g.skin_red_desat:.2f}:colors=r:strength=1,"
        f"{g.s_curve}"
    )


def cam_chain(g: GradeV3) -> str:
    """Streamer cam: keep skin natural; only the curve and sharpening."""
    return f"{g.s_curve},cas=strength={g.cam_sharpen_strength:.2f}"


def parse_signalstats(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ("YAVG", "SATAVG", "VAVG", "UAVG", "YMIN", "YMAX"):
        vals = [float(v) for v in re.findall(rf"signalstats\.{k}=([0-9.]+)", text)]
        if vals:
            out[k] = round(statistics.fmean(vals), 3)
    return out


def measure_signalstats(inputs: list[str], vf_pre: str = "") -> dict[str, float]:
    """signalstats means over a video/image-sequence input (ffmpeg args list)."""
    with tempfile.TemporaryDirectory(prefix="sig_") as tmp:
        meta = Path(tmp) / "m.txt"
        vf = (vf_pre + "," if vf_pre else "") + f"signalstats,metadata=print:file={meta}"
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", *inputs, "-vf", vf, "-an", "-f", "null", "-"],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not meta.exists():
            raise RuntimeError(f"signalstats failed: {r.stderr[-400:]}")
        return parse_signalstats(meta.read_text(errors="replace"))


def score(sat: float, vav: float, g: GradeV3) -> float:
    return abs(sat - g.target_satavg) / 2.0 + abs(vav - g.target_vavg) / 2.5


def calibrate(video_path: Path, plate_vf: str, g: GradeV3, n_frames: int = 8, duration_s: float = 20.0) -> tuple[GradeParams, list[GradeParams]]:
    """Sample plate frames (after crop/scale/denoise), grid-search saturation x temperature."""
    tried: list[GradeParams] = []
    with tempfile.TemporaryDirectory(prefix="cal_") as tmp:
        tdir = Path(tmp)
        step = max(0.5, duration_s / (n_frames + 1))
        for i in range(n_frames):
            t = step * (i + 1)
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video_path),
                 "-frames:v", "1", "-vf", f"{plate_vf},scale=iw/2:ih/2", str(tdir / f"c_{i:02d}.png")],
                capture_output=True, text=True,
            )
        seq = ["-framerate", "1", "-i", str(tdir / "c_%02d.png")]
        sats = [round(0.56 + 0.04 * i, 2) for i in range(12)]          # 0.56 .. 1.00
        temps = [6500 - d for d in (0, 500, 1000, 1400, 1700, 1900, 2000, 2100, 2300) if d <= g.max_warm_k_drop]
        for t_k in temps:
            for s in sats:
                p = GradeParams(s, t_k)
                st = measure_signalstats(seq, grade_chain(p, g) + ",format=yuv420p")
                sat, vav = st.get("SATAVG", 0.0), st.get("VAVG", 128.0)
                inb = g.satavg_band[0] <= sat <= g.satavg_band[1] and g.vavg_band[0] <= vav <= g.vavg_band[1]
                tried.append(GradeParams(s, t_k, sat, vav, inb))
    inband = [p for p in tried if p.in_band]
    if inband:
        # In band: keep as much colour as possible, then the smallest warm shift (blues stay blue).
        best = max(inband, key=lambda p: (p.saturation, p.temperature_k))
    else:
        best = min(tried, key=lambda p: (score(p.satavg or 0, p.vavg or 0, g), 6500 - p.temperature_k))
    return best, tried
