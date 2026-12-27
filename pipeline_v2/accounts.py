"""Domain model and registry for the six GTA gaming clip accounts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .chrome import CONTENT_POLICY, ContentPolicy
from .quality_preset import QUALITY_PRESET


class Platform(str, Enum):
    INSTAGRAM = "instagram"
    TIKTOK = "tiktok"
    YOUTUBE = "youtube"


@dataclass(frozen=True)
class SubtitleStyle:
    font_name: str
    font_size: int
    primary_ass: str      # &HAABBGGRR
    highlight_ass: str    # &HAABBGGRR active-word pop color
    outline_ass: str      # &HAABBGGRR
    back_ass: str         # &HAABBGGRR
    outline: int
    shadow: int
    margin_v: int         # distance from bottom in 1080x1920 safe zone


@dataclass(frozen=True)
class HookStyle:
    """Per-account on-screen hook styling. Wording is always HOOK_TEXT_TEMPLATE."""
    font_name: str
    font_size: int          # at 4K PlayRes 2160x3840
    name_font_size: int     # streamer name line, slightly larger
    primary_ass: str
    outline_ass: str
    back_ass: str
    outline: int
    shadow: int
    alignment: int          # 7 top-left, 8 top-center, 9 top-right
    margin_l: int
    margin_r: int
    margin_v: int           # from the top of the 4K frame, sits in the hook band


@dataclass(frozen=True)
class LayoutTemplate:
    """Shared default frame layout: hook at the very top, cam under it, gameplay below.

    Values come from QUALITY_PRESET (topcam_v1), the single source of
    truth approved from the Harbor Plays reference renders.
    """
    name: str = QUALITY_PRESET.name
    output_width: int = QUALITY_PRESET.work_width
    output_height: int = QUALITY_PRESET.work_height
    delivery_width: int = QUALITY_PRESET.delivery_width
    delivery_height: int = QUALITY_PRESET.delivery_height
    hook_band_px: int = 320  # ASS/hook reserve; composition uses QUALITY_PRESET cam_y_base
    cam_band_px: int = QUALITY_PRESET.cam_max_h_base * QUALITY_PRESET.work_scale
    scale_flags: str = QUALITY_PRESET.scale_flags
    denoise: str = QUALITY_PRESET.denoise
    cam_sharpen: str = QUALITY_PRESET.cam_sharpen
    gameplay_sharpen: str = QUALITY_PRESET.gameplay_sharpen
    hook_band_color: str = "0x0B0A14"
    burn_word_subtitles: bool = False  # never add a second subtitle layer by default
    upscale_method: str = QUALITY_PRESET.scale_flags


@dataclass(frozen=True)
class EncodeTemplate:
    vcodec: str = QUALITY_PRESET.vcodec
    profile: str = QUALITY_PRESET.profile
    level: str = QUALITY_PRESET.level
    crf: int = QUALITY_PRESET.crf
    maxrate: str = QUALITY_PRESET.maxrate
    bufsize: str = QUALITY_PRESET.bufsize
    pix_fmt: str = QUALITY_PRESET.pix_fmt
    preset: str = QUALITY_PRESET.preset
    movflags: str = QUALITY_PRESET.movflags
    audio_codec: str = QUALITY_PRESET.audio_codec
    audio_bitrate: str = QUALITY_PRESET.audio_bitrate
    target_lufs: float = QUALITY_PRESET.target_lufs
    target_tp: float = QUALITY_PRESET.target_tp
    target_lra: float = QUALITY_PRESET.target_lra


LAYOUT_TEMPLATE = LayoutTemplate()
ENCODE_TEMPLATE = EncodeTemplate()


@dataclass(frozen=True)
class RenderProfile:
    profile_id: str
    zoom: float           # >= 1.0 crop zoom factor on the gameplay plate
    pan_x: float          # normalized horizontal pan (-0.1 .. +0.1)
    pan_y: float          # normalized vertical pan (-0.1 .. +0.1)
    lut_strength: float   # Miami Vice grade; must match QUALITY_PRESET (no per-account override)
    lut_filename: str     # filename under luts/; must match QUALITY_PRESET.lut_filename
    opening_eq: str       # unused in the 4K template (kept for compatibility)
    hook_badge: str       # unused for wording (kept for compatibility); hook text is HOOK_TEXT_TEMPLATE
    hook_ass_color: str   # ASS BGR color for the hook name line
    hook_style: HookStyle
    subtitle: SubtitleStyle
    neon_boost: float = QUALITY_PRESET.neon_boost  # relative neon vibrance; skin-protected
    target_lufs: float = -14.0
    target_tp: float = -1.5
    target_lra: float = 11.0


@dataclass(frozen=True)
class AccountConfig:
    name: str
    slug: str
    platform: Platform
    group: str
    cap_rolling_24h: int
    cap_calendar_day: int
    step_min: int
    daily_hours_et: tuple[int, int]
    max_caption_chars: int
    max_hashtags: int  # per-platform cap: YouTube 8, Instagram 10, TikTok 6 (min 3 / 5 / 3, see caption_guard)
    max_title_chars: int | None
    render_profile: RenderProfile


ACCOUNT_REGISTRY: dict[str, AccountConfig] = {
    "sample_clips_ig": AccountConfig(
        name="sample_clips_ig",
        slug="sample_clips_ig",
        platform=Platform.INSTAGRAM,
        group="Sample Clips",
        cap_rolling_24h=45,
        cap_calendar_day=45,
        step_min=20,
        daily_hours_et=(7, 23),
        max_caption_chars=2200,
        max_hashtags=10,
        max_title_chars=None,
        render_profile=RenderProfile(
            profile_id="clips_ig_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.06:saturation=1.12",
            hook_badge="PURE CHAOS",
            hook_ass_color="&H0000FFFF",  # yellow
            hook_style=HookStyle(
                font_name="Anton", font_size=92, name_font_size=128,
                primary_ass="&H00FFFFFF", outline_ass="&H00000000", back_ass="&H80000000",
                outline=6, shadow=2, alignment=8, margin_l=80, margin_r=80, margin_v=36,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="Anton",
                font_size=72,
                primary_ass="&H00FFFFFF",
                highlight_ass="&H0000FFFF",
                outline_ass="&H00000000",
                back_ass="&H80000000",
                outline=4,
                shadow=2,
                margin_v=510,
            ),
        ),
    ),
    "@sample_clips_tt": AccountConfig(
        name="@sample_clips_tt",
        slug="sample_clips_tt",
        platform=Platform.TIKTOK,
        group="Sample Clips",
        cap_rolling_24h=15,
        cap_calendar_day=15,
        step_min=45,
        daily_hours_et=(7, 23),
        max_caption_chars=2200,
        max_hashtags=6,
        max_title_chars=None,
        render_profile=RenderProfile(
            profile_id="clips_tt_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.04:brightness=0.02:saturation=1.15",
            hook_badge="NO WAY",
            hook_ass_color="&H00FFFF00",  # cyan
            hook_style=HookStyle(
                font_name="Bebas Neue", font_size=96, name_font_size=132,
                primary_ass="&H00FFFFFF", outline_ass="&H00140A1E", back_ass="&H80000000",
                outline=6, shadow=1, alignment=8, margin_l=64, margin_r=64, margin_v=28,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="Bebas Neue",
                font_size=78,
                primary_ass="&H00FFFFFF",
                highlight_ass="&H00FFFF00",
                outline_ass="&H00140A1E",
                back_ass="&H80000000",
                outline=4,
                shadow=1,
                margin_v=580,
            ),
        ),
    ),
    "@sample_shorts_yt": AccountConfig(
        name="@sample_shorts_yt",
        slug="sample_shorts_yt",
        platform=Platform.YOUTUBE,
        group="Sample Clips",
        cap_rolling_24h=10,
        cap_calendar_day=10,
        step_min=90,
        daily_hours_et=(7, 23),
        max_caption_chars=5000,
        max_hashtags=8,
        max_title_chars=69,
        render_profile=RenderProfile(
            profile_id="shorts_yt_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.08:saturation=1.08",
            hook_badge="RATE 1-10",
            hook_ass_color="&H0088FF4D",  # mint-green
            hook_style=HookStyle(
                font_name="Montserrat", font_size=88, name_font_size=120,
                primary_ass="&H00FFFFFF", outline_ass="&H00000000", back_ass="&H80000000",
                outline=5, shadow=2, alignment=8, margin_l=96, margin_r=96, margin_v=48,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="Montserrat",
                font_size=68,
                primary_ass="&H00FFFFFF",
                highlight_ass="&H0088FF4D",
                outline_ass="&H00000000",
                back_ass="&H80000000",
                outline=3,
                shadow=2,
                margin_v=470,
            ),
        ),
    ),
    "@sample_replay_yt": AccountConfig(
        name="@sample_replay_yt",
        slug="sample_replay_yt",
        platform=Platform.YOUTUBE,
        group="Sample Clips + Sample Vault",
        cap_rolling_24h=10,
        cap_calendar_day=10,
        step_min=90,
        daily_hours_et=(7, 23),
        max_caption_chars=5000,
        max_hashtags=8,
        max_title_chars=69,
        render_profile=RenderProfile(
            profile_id="replay_yt_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.03:brightness=-0.01:saturation=1.10",
            hook_badge="WATCH TWICE",
            hook_ass_color="&H00B469FF",  # hot pink
            hook_style=HookStyle(
                font_name="Inter", font_size=90, name_font_size=124,
                primary_ass="&H00FFFFFF", outline_ass="&H00000000", back_ass="&H80000000",
                outline=6, shadow=2, alignment=7, margin_l=72, margin_r=80, margin_v=40,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="Inter",
                font_size=70,
                primary_ass="&H00FFFFFF",
                highlight_ass="&H00B469FF",
                outline_ass="&H00000000",
                back_ass="&H80000000",
                outline=4,
                shadow=2,
                margin_v=540,
            ),
        ),
    ),
    "sample_vault_ig": AccountConfig(
        name="sample_vault_ig",
        slug="sample_vault_ig",
        platform=Platform.INSTAGRAM,
        group="Sample Vault",
        cap_rolling_24h=45,
        cap_calendar_day=45,
        step_min=20,
        daily_hours_et=(7, 23),
        max_caption_chars=2200,
        max_hashtags=10,
        max_title_chars=None,
        render_profile=RenderProfile(
            profile_id="vault_ig_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.07:saturation=1.18",
            hook_badge="VAULT FILE",
            hook_ass_color="&H00E22B8A",  # vice purple/magenta
            hook_style=HookStyle(
                font_name="DejaVu Sans", font_size=86, name_font_size=118,
                primary_ass="&H00F5F5F5", outline_ass="&H001A0824", back_ass="&H80000000",
                outline=5, shadow=2, alignment=8, margin_l=88, margin_r=88, margin_v=44,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="DejaVu Sans",
                font_size=66,
                primary_ass="&H00F5F5F5",
                highlight_ass="&H00FF90D0",
                outline_ass="&H001A0824",
                back_ass="&H80000000",
                outline=3,
                shadow=2,
                margin_v=495,
            ),
        ),
    ),
    "@sample_vault_tt": AccountConfig(
        name="@sample_vault_tt",
        slug="sample_vault_tt",
        platform=Platform.TIKTOK,
        group="Sample Vault",
        cap_rolling_24h=15,
        cap_calendar_day=15,
        step_min=45,
        daily_hours_et=(7, 23),
        max_caption_chars=2200,
        max_hashtags=6,
        max_title_chars=None,
        render_profile=RenderProfile(
            profile_id="vault_tt_v2",
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            lut_strength=QUALITY_PRESET.lut_strength,
            lut_filename=QUALITY_PRESET.lut_filename,
            opening_eq="contrast=1.05:brightness=-0.02:saturation=1.14",
            hook_badge="LEONIDA LOG",
            hook_ass_color="&H0055AAFF",  # sunset coral
            hook_style=HookStyle(
                font_name="Liberation Sans", font_size=94, name_font_size=126,
                primary_ass="&H00FFFFFF", outline_ass="&H00000000", back_ass="&H80000000",
                outline=6, shadow=2, alignment=9, margin_l=80, margin_r=72, margin_v=32,
            ),
            neon_boost=QUALITY_PRESET.neon_boost,
            subtitle=SubtitleStyle(
                font_name="Liberation Sans",
                font_size=74,
                primary_ass="&H00FFFFFF",
                highlight_ass="&H0055AAFF",
                outline_ass="&H00000000",
                back_ass="&H80000000",
                outline=4,
                shadow=2,
                margin_v=605,
            ),
        ),
    ),
}

ACCOUNT_ORDER: tuple[str, ...] = (
    "sample_clips_ig",
    "@sample_clips_tt",
    "@sample_shorts_yt",
    "@sample_replay_yt",
    "sample_vault_ig",
    "@sample_vault_tt",
)

# Every destination that may receive a new GTA 6 clip, including accounts that
# are not in the HighLevel six-account render loop. All of them must use the
# same topcam_v1 layout and Miami Vice grade. Captions/hashtags may
# still differ per account. sample_longform longform compilations that are not 9:16
# shorts are not produced by this pipeline; any short uploaded there still
# has to pass the cinematic-clean gate.
DELIVERY_CHANNELS: tuple[str, ...] = ACCOUNT_ORDER + (
    "sample_longform",
    "reddit",
    "twitch",
)


def get_account(name: str) -> AccountConfig:
    if name not in ACCOUNT_REGISTRY:
        raise KeyError(f"Unknown gaming account: {name!r}")
    return ACCOUNT_REGISTRY[name]
