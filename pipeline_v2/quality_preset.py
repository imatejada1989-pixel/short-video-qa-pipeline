"""Single source of truth for the approved GTA clip quality style.

The look Ymairis approved on 28 Nov 2026 (voice, 10:28 PM ET) is the Harbor Plays
renders in clips_batch_topcamstyle_20261128/ready/: sharp top-cam, Miami Vice
grade, streamer cam under the hook, 1080x1920 delivery.

Exact filter/encode values are copied from
clips_batch_topcamstyle_20261128/_work/render.py, which produced those files.

Sharpness-test recommendations (sharpness_tests_20261127) were folded in only
where they do not change that look: lanczos was already used. Native-1080
(no 4K bounce), stronger CAS, CRF 16, -tune film, cam-skip denoise, and
Real-ESRGAN were not applied, because those would change the approved picture.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QualityPreset:
    """Shared layout, filter, and encode settings for every gaming channel."""

    name: str = "topcam_v1"

    # Work at 4K (same as the approved Harbor Plays script), then lanczos-down to 1080.
    work_width: int = 2160
    work_height: int = 3840
    delivery_width: int = 1080
    delivery_height: int = 1920
    work_scale: int = 2

    # Game window inside the standard 1080x1920 title-band raws (Dropbox /6 - Raw/).
    win_x: int = 0
    win_y: int = 655
    win_w: int = 1080
    win_h: int = 608
    win_inner_trim: int = 6  # crop y = win_y+6, h = win_h-12

    cam_y_base: int = 190          # * work_scale in work pixels
    cam_max_h_base: int = 560      # aspect-preserving; not the older 600+860 stretch
    cam_ref_w_base: int = 860
    gap_base: int = 34
    game_h_base: int = 900
    pad_work: int = 10             # white cam border in work pixels (5px after /2)

    scale_flags: str = "lanczos"
    denoise: str = "hqdn3d=1.2:1.2:2.5:2.5"
    cam_sharpen: str = "cas=strength=0.45"
    gameplay_sharpen: str = "cas=strength=0.28"
    bg_blur: str = "boxblur=60:6"
    bg_eq: str = "eq=brightness=-0.04:saturation=1.25"

    vcodec: str = "libx264"
    profile: str = "high"
    level: str = "4.2"
    crf: int = 18
    maxrate: str = "16M"
    bufsize: str = "32M"
    pix_fmt: str = "yuv420p"
    preset: str = "medium"
    movflags: str = "+faststart"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    audio_rate: int = 48000
    fps: float = 30.0
    target_lufs: float = -14.0
    target_tp: float = -1.5
    target_lra: float = 11.0

    # Miami Vice grade from the approved Harbor Plays / sample_clips_ig render. Every
    # account uses this cube and neon strength; hook typography may still differ.
    lut_filename: str = "miami_vice_s35.cube"
    lut_strength: float = 0.35
    neon_boost: float = 1.05

    def fingerprint(self) -> dict[str, str | int | float]:
        """Fields every channel must share. Hook typography is not included."""
        keys = (
            "name", "work_width", "work_height", "delivery_width", "delivery_height",
            "work_scale", "win_x", "win_y", "win_w", "win_h", "win_inner_trim",
            "cam_y_base", "cam_max_h_base", "cam_ref_w_base", "gap_base", "game_h_base",
            "pad_work", "scale_flags", "denoise", "cam_sharpen", "gameplay_sharpen",
            "bg_blur", "bg_eq", "vcodec", "profile", "level", "crf", "maxrate",
            "bufsize", "pix_fmt", "preset", "movflags", "audio_codec", "audio_bitrate",
            "fps", "target_lufs", "target_tp", "target_lra",
            "lut_filename", "lut_strength", "neon_boost",
        )
        data = asdict(self)
        return {k: data[k] for k in keys}


QUALITY_PRESET = QualityPreset()


class QualityPresetError(ValueError):
    """Raised when a render would use settings that differ from QUALITY_PRESET."""


def assert_matches_quality_preset(*, scale_flags: str, denoise: str, cam_sharpen: str,
                                  gameplay_sharpen: str, work_width: int, work_height: int,
                                  delivery_width: int, delivery_height: int,
                                  vcodec: str, profile: str, level: str,
                                  maxrate: str, bufsize: str, pix_fmt: str,
                                  preset_name: str | None = None) -> None:
    """Fail if the resolved settings are not the approved quality preset.

    CRF and ffmpeg preset may be overridden in tests (e.g. crf 23 / veryfast)
    without changing the look of production defaults.
    """
    p = QUALITY_PRESET
    got = {
        "scale_flags": scale_flags,
        "denoise": denoise,
        "cam_sharpen": cam_sharpen,
        "gameplay_sharpen": gameplay_sharpen,
        "work_width": work_width,
        "work_height": work_height,
        "delivery_width": delivery_width,
        "delivery_height": delivery_height,
        "vcodec": vcodec,
        "profile": profile,
        "level": level,
        "maxrate": maxrate,
        "bufsize": bufsize,
        "pix_fmt": pix_fmt,
    }
    expected = {
        "scale_flags": p.scale_flags,
        "denoise": p.denoise,
        "cam_sharpen": p.cam_sharpen,
        "gameplay_sharpen": p.gameplay_sharpen,
        "work_width": p.work_width,
        "work_height": p.work_height,
        "delivery_width": p.delivery_width,
        "delivery_height": p.delivery_height,
        "vcodec": p.vcodec,
        "profile": p.profile,
        "level": p.level,
        "maxrate": p.maxrate,
        "bufsize": p.bufsize,
        "pix_fmt": p.pix_fmt,
    }
    if got != expected:
        diff = {k: (got[k], expected[k]) for k in expected if got[k] != expected[k]}
        raise QualityPresetError(
            f"Render settings are not quality preset {p.name!r}: {diff}"
        )


def cam_slot(cam_src_w: int, cam_src_h: int, p: QualityPreset | None = None) -> tuple[int, int, int, int]:
    """Work-pixel (cam_w, cam_h, cam_x, cam_y) preserving the source aspect ratio."""
    p = p or QUALITY_PRESET
    S = p.work_scale
    cam_h = min(int(p.cam_max_h_base * S), int(p.cam_ref_w_base * S * cam_src_h / max(cam_src_w, 1)))
    cam_w = int(cam_h * cam_src_w / max(cam_src_h, 1)) // 2 * 2
    cam_h = cam_h // 2 * 2
    cam_x = (p.work_width - cam_w) // 2
    cam_y = p.cam_y_base * S
    return cam_w, cam_h, cam_x, cam_y


def gameplay_x_range(cam_abs_x: int, cam_abs_w: int, frame_w: int = 1080, gap: int = 5) -> tuple[int, int]:
    """Gameplay x0,x1 in source pixels, excluding the cam column.

    A full-width cam (top-cam split) sits above the gameplay, not beside it,
    so the gameplay keeps the full frame width.
    """
    if cam_abs_w >= frame_w * 0.9:
        return (0, frame_w)
    if cam_abs_x < frame_w / 2:
        return (min(frame_w, cam_abs_x + cam_abs_w + gap), frame_w)
    return (0, max(0, cam_abs_x - gap))
