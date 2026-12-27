"""Cinematic-clean quality gate for every GTA 6 clip before schedule or upload.

Thresholds were set from the approved Harbor Plays reference renders in
clips_batch_topcamstyle_20261128/ready/ (helicopter-explosion-short and
zombie-range). Those two files must pass. A deliberately degraded copy must fail.

This is the delivery chokepoint that sits beside assert_matches_quality_preset:
render writes a sidecar after a passing probe, and assert_upload_allowed refuses
any file that does not pass. Caption-only edits of already-scheduled posts are
not covered here and must not be sent through this gate.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .quality_preset import QUALITY_PRESET, QualityPresetError

GATE_SCHEMA = "cinematic_clean_v1"
SIDECAR_SUFFIX = ".quality.json"

# Filename / stem patterns from standing content exclusions and originality-and-ip-gate.
_BLOCKED_STEM = (
    r"flower[\s_\-]*in[\s_\-]*a[\s_\-]*hurricane",
    r"(jason.{0,40}lucia|lucia.{0,40}jason).{0,40}son",
    r"son.{0,20}(of.{0,10})?(jason|lucia)",
    r"pirated",
    r"(pc|ios)[\s_\-]*port",
    r"nocredit",
)
BLOCKED_STEM_RE = re.compile("|".join(f"(?:{p})" for p in _BLOCKED_STEM), re.I)


class QualityGateError(ValueError):
    """Raised when a clip fails the cinematic-clean gate or the IP filename check."""


@dataclass(frozen=True)
class CinematicCleanThresholds:
    """Measurable floors and ceilings. Comments record the Harbor Plays reference values."""

    name: str = GATE_SCHEMA
    width: int = 1080
    height: int = 1920
    fps: float = 30.0
    fps_tolerance: float = 0.51
    # Harbor Plays video bitrates are ~6.07 and ~6.30 Mbps at CRF 18. Floor leaves
    # headroom for quieter scenes but rejects a soft or heavily compressed encode.
    min_video_bitrate_production: int = 2_500_000
    min_audio_bitrate: int = 128_000  # refs ~190–192 kbps
    min_duration_s: float = 3.0
    max_duration_s: float = 90.0
    min_lufs: float = -16.5  # ebur I is -14.0 / -14.1 on the refs
    max_lufs: float = -11.5
    max_true_peak_db: float = 0.0  # refs -0.9 / -1.3 dBTP; catch clipping only
    max_silence_s: float = 1.5  # zombie has a 0.405 s intentional mute
    silence_noise_db: int = -35
    max_black_s: float = 0.15
    max_freeze_s: float = 0.50
    min_cam_laplacian: float = 250.0  # refs min ~468–718 at CRF 18
    # CRF 23 / veryfast test encodes of the same layout measured ~142. Still
    # catches a gblur=8 degrade. Production always uses the 250 floor.
    min_cam_laplacian_nonproduction: float = 80.0
    min_game_laplacian_mean: float = 8.0  # refs mean ~19.7 / 35.5 (one fire frame was 6.3)
    min_hook_laplacian: float = 80.0  # refs ~996–1028
    min_saturation: float = 0.12  # refs mean 0.26 / 0.72
    max_saturation: float = 0.90
    min_contrast: float = 15.0  # gameplay luma std; refs min 27.5 / 36.8
    max_contrast: float = 90.0
    min_colorfulness: float = 10.0  # refs min ~14.8 / 27.2 (Hasler)
    max_colorfulness: float = 80.0
    letterbox_luma: float = 16.0
    letterbox_std: float = 4.0
    letterbox_min_px: int = 40
    cam_top_white_y: tuple[int, int] = (170, 220)  # white cam pad at y=185–189
    cam_bot_white_y: tuple[int, int] = (390, 780)  # white pad at y=750–754 when cam is max height
    cam_white_frac: float = 0.15
    hook_x0: int = 40
    hook_y0: int = 8
    hook_x1: int = 1040
    hook_y1: int = 180
    cam_x0: int = 200
    cam_y0: int = 185
    cam_x1: int = 880
    cam_y1: int = 760
    game_x0: int = 40
    game_y0: int = 780
    game_x1: int = 1040
    game_y1: int = 1880
    # Sample a handful of frames so the gate stays fast on 22 s test renders.
    sample_count: int = 6


THRESHOLDS = CinematicCleanThresholds()


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, **self.detail}


def sidecar_path(video: Path) -> Path:
    return Path(str(video) + SIDECAR_SUFFIX)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)


def _probe(path: Path) -> dict[str, Any]:
    r = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,bit_rate,size",
        "-show_entries", "stream=codec_type,codec_name,profile,level,width,height,"
        "r_frame_rate,avg_frame_rate,bit_rate,pix_fmt,nb_frames,sample_rate,channels",
        "-of", "json", str(path),
    ])
    if r.returncode != 0:
        raise QualityGateError(f"ffprobe failed for {path}: {r.stderr[-400:]}")
    return json.loads(r.stdout)


def _fps(stream: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = stream.get(key) or ""
        if raw and raw not in {"0/0", "N/A"}:
            a, _, b = raw.partition("/")
            try:
                den = float(b or 1)
                if den:
                    return float(a) / den
            except ValueError:
                continue
    return 0.0


def _intish(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_db(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip().lower().replace("db", "").replace("fs", "").strip()
    if s in {"", "-", "-inf", "-infinity"} or s.endswith("inf") and s.startswith("-"):
        return float("-inf")
    if s in {"inf", "+inf", "infinity"}:
        return float("inf")
    try:
        return float(s)
    except ValueError:
        return None




def _luma(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def _laplacian_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    p = np.pad(g, 1, mode="edge")
    out = (
        p[:-2, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + p[2:, 1:-1] - 4.0 * p[1:-1, 1:-1]
    )
    return float(out.var())


def _saturation_mean(arr: np.ndarray) -> float:
    a = arr.astype(np.float32)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    sat = np.where(mx > 1.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    return float(sat.mean())


def _colorfulness(arr: np.ndarray) -> float:
    r, g, b = (arr[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _letterbox_run(rows: np.ndarray, t: CinematicCleanThresholds) -> int:
    n = 0
    for row in rows:
        if float(row.mean()) < t.letterbox_luma and float(row.std()) < t.letterbox_std:
            n += 1
        else:
            break
    return n


def _white_row_ys(arr: np.ndarray, y0: int, y1: int, frac: float) -> list[int]:
    band = arr[y0:y1]
    if band.size == 0:
        return []
    white = (band.min(axis=2) > 220) & (band.max(axis=2) > 240)
    row_frac = white.mean(axis=1)
    return [y0 + int(i) for i, v in enumerate(row_frac) if float(v) >= frac]


def _extract_sample_frames(path: Path, dest: Path, duration_s: float, count: int) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    # Evenly spaced timestamps, skipping the very first and last 0.12 s.
    lo, hi = 0.15, max(0.16, duration_s - 0.12)
    if count <= 1:
        times = [min(hi, max(lo, duration_s / 2.0))]
    else:
        times = [lo + i * (hi - lo) / (count - 1) for i in range(count)]
    frames: list[Path] = []
    for i, ts in enumerate(times):
        out = dest / f"s_{i:02d}.png"
        r = _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{ts:.3f}", "-i", str(path), "-frames:v", "1", str(out),
        ])
        if r.returncode == 0 and out.exists():
            frames.append(out)
    return frames


def _filter_times(stderr: str, label_start: str, label_end: str, duration_key: str) -> list[float]:
    durs: list[float] = []
    for line in stderr.splitlines():
        if duration_key in line:
            try:
                durs.append(float(line.rsplit(duration_key, 1)[1].split()[0].replace(":", "")))
            except (IndexError, ValueError):
                # silencedetect: silence_duration: 0.405271
                m = re.search(rf"{re.escape(duration_key)}\s*:?\s*([0-9.]+)", line)
                if m:
                    durs.append(float(m.group(1)))
    return durs


def inspect_clip(
    path: Path,
    *,
    production: bool = True,
    thresholds: CinematicCleanThresholds | None = None,
    clip_stem: str | None = None,
) -> dict[str, Any]:
    """Run every cinematic-clean check and return a structured report. Does not raise."""
    t = thresholds or THRESHOLDS
    path = Path(path)
    stem = clip_stem if clip_stem is not None else path.stem
    checks: list[CheckResult] = []

    def add(name: str, ok: bool, **detail: Any) -> CheckResult:
        c = CheckResult(name, ok, detail)
        checks.append(c)
        return c

    ip_ok = not bool(BLOCKED_STEM_RE.search(stem))
    add("ip_filename", ip_ok, stem=stem, blocked=BLOCKED_STEM_RE.pattern if not ip_ok else "")

    if not path.exists():
        add("file_exists", False, path=str(path))
        return _report(path, checks, production, t, sha="")

    add("file_exists", True, path=str(path), size_bytes=path.stat().st_size)
    digest = sha256_file(path)
    info = _probe(path)
    streams = info.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = info.get("format") or {}
    width, height = _intish(video.get("width")), _intish(video.get("height"))
    fps = _fps(video)
    duration = float(fmt.get("duration") or video.get("duration") or 0.0)
    v_br = _intish(video.get("bit_rate")) or _intish(fmt.get("bit_rate"))
    a_br = _intish((audio or {}).get("bit_rate")) if audio else 0

    add("resolution", width == t.width and height == t.height, got=[width, height], expected=[t.width, t.height])
    add("fps", abs(fps - t.fps) <= t.fps_tolerance, got=fps, expected=t.fps)
    add(
        "duration",
        t.min_duration_s <= duration <= t.max_duration_s,
        got=duration,
        min_s=t.min_duration_s,
        max_s=t.max_duration_s,
    )
    if production:
        add(
            "video_bitrate",
            v_br >= t.min_video_bitrate_production,
            got=v_br,
            min_bps=t.min_video_bitrate_production,
        )
    else:
        add("video_bitrate", True, got=v_br, skipped="non-production encode (CRF/preset override)")
    add("audio_present", audio is not None, channels=(audio or {}).get("channels"))
    if audio is not None:
        add("audio_bitrate", a_br >= t.min_audio_bitrate, got=a_br, min_bps=t.min_audio_bitrate)

    # Loudness + true peak
    if audio is not None:
        ebur = _run([
            "ffmpeg", "-hide_banner", "-i", str(path),
            "-af", "ebur128=peak=true", "-f", "null", "-",
        ])
        integrated = None
        true_peak = None
        for line in ebur.stderr.splitlines():
            if re.search(r"\bI:\s+", line) and "LUFS" in line:
                m = re.search(r"I:\s*([-\d.]+)", line)
                if m:
                    integrated = float(m.group(1))
            if "True peak" in line or "Peak:" in line:
                m = re.search(r"Peak:\s*(\S+)", line)
                if m:
                    parsed = _parse_db(m.group(1))
                    if parsed is not None:
                        true_peak = parsed
        # Fallback: last "I:" in the Summary block is the integrated value.
        if integrated is None:
            matches = re.findall(r"I:\s*([-\d.]+)\s*LUFS", ebur.stderr)
            if matches:
                integrated = float(matches[-1])
        peaks = re.findall(r"Peak:\s*(\S+)", ebur.stderr)
        if peaks:
            parsed = _parse_db(peaks[-1])
            if parsed is not None:
                true_peak = parsed
        lufs_ok = integrated is not None and t.min_lufs <= integrated <= t.max_lufs
        add("loudness", lufs_ok, integrated_lufs=integrated, min_lufs=t.min_lufs, max_lufs=t.max_lufs)
        peak_ok = true_peak is not None and true_peak <= t.max_true_peak_db
        add("clipping", peak_ok, true_peak_db=true_peak, max_true_peak_db=t.max_true_peak_db)

        sil = _run([
            "ffmpeg", "-hide_banner", "-i", str(path),
            "-af", f"silencedetect=noise={t.silence_noise_db}dB:d=0.25",
            "-f", "null", "-",
        ])
        sil_durs = []
        for m in re.finditer(r"silence_duration:\s*([0-9.]+)", sil.stderr):
            sil_durs.append(float(m.group(1)))
        # Whole-file silence (no speech at all): silencedetect may emit only silence_start.
        if re.search(r"silence_start:", sil.stderr) and not sil_durs and "silence_end" not in sil.stderr:
            sil_durs.append(duration)
        add("silence", (max(sil_durs) if sil_durs else 0.0) <= t.max_silence_s, longest_s=max(sil_durs) if sil_durs else 0.0, max_s=t.max_silence_s)
    else:
        add("loudness", False, reason="no audio")
        add("clipping", False, reason="no audio")
        add("silence", False, reason="no audio")

    black = _run([
        "ffmpeg", "-hide_banner", "-i", str(path),
        "-vf", f"blackdetect=d={t.max_black_s}:pix_th=0.10",
        "-an", "-f", "null", "-",
    ])
    black_durs = [float(m.group(1)) for m in re.finditer(r"black_duration:([0-9.]+)", black.stderr)]
    add("black_frames", (max(black_durs) if black_durs else 0.0) < t.max_black_s or not black_durs,
        longest_s=max(black_durs) if black_durs else 0.0, max_s=t.max_black_s)

    freeze = _run([
        "ffmpeg", "-hide_banner", "-i", str(path),
        "-vf", f"freezedetect=n=0.003:d={t.max_freeze_s}",
        "-an", "-f", "null", "-",
    ])
    freeze_durs = [float(m.group(1)) for m in re.finditer(r"freeze_duration:\s*([0-9.]+)", freeze.stderr)]
    starts = [float(m.group(1)) for m in re.finditer(r"freeze_start:\s*([0-9.]+)", freeze.stderr)]
    ends = [float(m.group(1)) for m in re.finditer(r"freeze_end:\s*([0-9.]+)", freeze.stderr)]
    # A freeze that runs to EOF has no freeze_end / freeze_duration.
    if len(starts) > len(ends):
        freeze_durs.append(max(0.0, duration - starts[-1]))
    add("frozen_frames", (max(freeze_durs) if freeze_durs else 0.0) < t.max_freeze_s or not freeze_durs,
        longest_s=max(freeze_durs) if freeze_durs else 0.0, max_s=t.max_freeze_s)

    # Frame-based layout / sharpness / grade / hook / letterbox / watermark.
    if width == t.width and height == t.height:
        with tempfile.TemporaryDirectory(prefix="qg_frames_") as tmp:
            frames = _extract_sample_frames(path, Path(tmp), duration, t.sample_count)
            add("frame_samples", bool(frames), count=len(frames))
            if frames:
                arrays = [np.asarray(Image.open(fp).convert("RGB")) for fp in frames]
                cam_laps, game_laps, hook_laps = [], [], []
                sats, contrasts, colors = [], [], []
                top_bars, bot_bars, left_bars, right_bars = [], [], [], []
                top_white, bot_white = [], []
                corner_ok = True
                for i, arr in enumerate(arrays):
                    cam = arr[t.cam_y0:t.cam_y1, t.cam_x0:t.cam_x1]
                    game = arr[t.game_y0:t.game_y1, t.game_x0:t.game_x1]
                    hook = arr[t.hook_y0:t.hook_y1, t.hook_x0:t.hook_x1]
                    cam_laps.append(_laplacian_var(_luma(cam)))
                    game_laps.append(_laplacian_var(_luma(game)))
                    hook_laps.append(_laplacian_var(_luma(hook)))
                    sats.append(_saturation_mean(game))
                    contrasts.append(float(_luma(game).std()))
                    colors.append(_colorfulness(game))
                    lu = _luma(arr)
                    top_bars.append(_letterbox_run(lu[:120], t))
                    bot_bars.append(_letterbox_run(lu[-120:][::-1], t))
                    left_bars.append(_letterbox_run(lu[:, :80].T, t))
                    right_bars.append(_letterbox_run(lu[:, -80:].T, t))
                    top_white.extend(_white_row_ys(arr, t.cam_top_white_y[0], t.cam_top_white_y[1] + 1, t.cam_white_frac))
                    bot_white.extend(_white_row_ys(arr, t.cam_bot_white_y[0], t.cam_bot_white_y[1] + 1, t.cam_white_frac))

                # Watermark: a bright, sharp, nearly static blob in a bottom corner.
                for (x0, x1) in ((0, 160), (width - 160, width)):
                    corners = [a[height - 160:height, x0:x1] for a in arrays]
                    if len(corners) >= 2:
                        mad = float(np.mean([
                            np.mean(np.abs(corners[i].astype(np.int16) - corners[i - 1].astype(np.int16)))
                            for i in range(1, len(corners))
                        ]))
                        lap = _laplacian_var(_luma(corners[0]))
                        mean_l = float(_luma(corners[0]).mean())
                        if mad < 1.2 and lap > 80 and mean_l > 90:
                            corner_ok = False

                cam_floor = t.min_cam_laplacian if production else t.min_cam_laplacian_nonproduction
                add("sharpness_cam", min(cam_laps) >= cam_floor, min=min(cam_laps), floor=cam_floor, production=production)
                add("sharpness_gameplay", float(np.mean(game_laps)) >= t.min_game_laplacian_mean,
                    mean=float(np.mean(game_laps)), floor=t.min_game_laplacian_mean)
                add("hook_legible", min(hook_laps) >= t.min_hook_laplacian, min=min(hook_laps),
                    floor=t.min_hook_laplacian, zone=[t.hook_x0, t.hook_y0, t.hook_x1, t.hook_y1])
                # A real letterbox is on every frame. A dark gameplay frame may look
                # bar-like once, so we use the minimum run across samples.
                letter_ok = (
                    min(top_bars) < t.letterbox_min_px
                    and min(bot_bars) < t.letterbox_min_px
                    and min(left_bars) < t.letterbox_min_px
                    and min(right_bars) < t.letterbox_min_px
                )
                add("letterbox", letter_ok,
                    top_px_min=min(top_bars), bot_px_min=min(bot_bars),
                    left_px_min=min(left_bars), right_px_min=min(right_bars),
                    top_px_max=max(top_bars), bot_px_max=max(bot_bars),
                    min_px=t.letterbox_min_px)
                cam_ok = bool(top_white) and bool(bot_white) and min(top_white) < max(bot_white)
                add("cam_on_top", cam_ok, top_white_rows=sorted(set(top_white))[:8],
                    bot_white_rows=sorted(set(bot_white))[:8])
                sat_m, con_m, col_m = float(np.mean(sats)), float(np.mean(contrasts)), float(np.mean(colors))
                grade_ok = (
                    t.min_saturation <= sat_m <= t.max_saturation
                    and t.min_contrast <= con_m <= t.max_contrast
                    and t.min_colorfulness <= col_m <= t.max_colorfulness
                )
                add(
                    "color_grade",
                    grade_ok,
                    saturation=sat_m,
                    contrast=con_m,
                    colorfulness=col_m,
                    sat_range=[t.min_saturation, t.max_saturation],
                    contrast_range=[t.min_contrast, t.max_contrast],
                    colorfulness_range=[t.min_colorfulness, t.max_colorfulness],
                    reference="Harbor Plays topcam_v1 envelope (not a single-frame match)",
                )
                add("watermark_corners", corner_ok)
    else:
        add("frame_samples", False, reason="resolution mismatch; skipped layout probes")
        for name in (
            "sharpness_cam", "sharpness_gameplay", "hook_legible", "letterbox",
            "cam_on_top", "color_grade", "watermark_corners",
        ):
            add(name, False, reason="resolution mismatch")

    return _report(path, checks, production, t, digest)


def _report(path: Path, checks: list[CheckResult], production: bool, t: CinematicCleanThresholds, sha: str) -> dict[str, Any]:
    failed = [c.name for c in checks if not c.ok]
    return {
        "schema": GATE_SCHEMA,
        "preset": QUALITY_PRESET.name,
        "preset_fingerprint": QUALITY_PRESET.fingerprint(),
        "thresholds": t.name,
        "path": str(path),
        "sha256": sha,
        "production": production,
        "passed": not failed,
        "failed": failed,
        "checks": [c.as_dict() for c in checks],
    }


def write_quality_sidecar(path: Path, report: dict[str, Any]) -> Path:
    dest = sidecar_path(path)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return dest


def load_quality_sidecar(path: Path) -> dict[str, Any] | None:
    dest = sidecar_path(path)
    if not dest.exists():
        return None
    try:
        return json.loads(dest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def assert_cinematic_clean(
    path: Path,
    *,
    production: bool = True,
    clip_stem: str | None = None,
    write_sidecar: bool = True,
) -> dict[str, Any]:
    """Probe the file and raise QualityGateError unless every check passes."""
    report = inspect_clip(path, production=production, clip_stem=clip_stem)
    if write_sidecar and path.exists() and report["passed"]:
        write_quality_sidecar(path, report)
    if not report["passed"]:
        raise QualityGateError(
            f"{path} failed cinematic-clean gate ({GATE_SCHEMA}, preset {QUALITY_PRESET.name}): "
            + ", ".join(report["failed"])
        )
    return report


def assert_upload_allowed(path: Path, *, clip_stem: str | None = None) -> dict[str, Any]:
    """Delivery chokepoint: refuse a file that is not a passing cinematic-clean render.

    A matching sidecar (same sha256, schema, preset, passed=true) is accepted so
    upload and schedule steps do not have to re-probe. Otherwise the file is probed
    as a production encode. Always production=True — test CRF overrides must not
    be scheduled or uploaded.
    """
    path = Path(path)
    if not path.exists():
        raise QualityGateError(f"Refusing upload/schedule: file does not exist: {path}")
    digest = sha256_file(path)
    existing = load_quality_sidecar(path)
    if (
        existing
        and existing.get("passed") is True
        and existing.get("schema") == GATE_SCHEMA
        and existing.get("preset") == QUALITY_PRESET.name
        and existing.get("sha256") == digest
        and existing.get("production") is True
    ):
        report = existing
    else:
        report = assert_cinematic_clean(path, production=True, clip_stem=clip_stem or path.stem, write_sidecar=True)
    from .bleep import BleepError, assert_no_unbleeped_profanity
    try:
        bleep_check = assert_no_unbleeped_profanity(path)
    except BleepError as exc:
        raise QualityGateError(str(exc)) from exc
    report = dict(report)
    report["bleep_check"] = bleep_check
    # Nudity / suggestive-content gate (Dec 3 2026): same file, same chokepoint. PASS required.
    # Fails closed: a scan error also refuses the upload. Results are cached by sha256 in gates/nudity_registry.json.
    import sys as _sys
    _gates = str(Path(__file__).resolve().parents[1] / "gates")
    if _gates not in _sys.path:
        _sys.path.insert(0, _gates)
    import nudity_gate
    try:
        report["nudity_check"] = nudity_gate.assert_media_allowed(path)
    except nudity_gate.NudityBlocked as exc:
        raise QualityGateError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise QualityGateError(f"nudity gate could not scan {path.name}: {exc}") from exc
    return report


def assert_plan_renders_ready(plan: dict[str, Any]) -> None:
    """If a plan names an existing rendered file, that file must pass the gate.

    Missing paths are ignored so dry-run planner tests can keep using placeholders.
    source_file (raw inputs) is never probed.
    """
    errors: list[str] = []
    for idx, post in enumerate(plan.get("posts") or []):
        media = post.get("rendered_file") or post.get("media_path") or post.get("output_path")
        if not media:
            continue
        p = Path(media)
        if not p.exists():
            continue
        try:
            assert_upload_allowed(p, clip_stem=post.get("clip_stem") or p.stem)
        except QualityGateError as exc:
            errors.append(f"Post {idx} ({post.get('account')} {p.name}): {exc}")
    if errors:
        raise QualityGateError("Plan has renders that failed the cinematic-clean gate: " + " | ".join(errors))
