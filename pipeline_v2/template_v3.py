"""Template v3 "example_look" (Ymairis, 2026-11-26): typed defaults matched to her reference video.

The v2 template (hook band + full-width top cam + gameplay, 4K Miami Vice neon) stays selectable
through TEMPLATE_VERSIONS["v2_hook_top_cam"]; nothing in v2 changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .chrome import CONTENT_POLICY, ContentPolicy


def hex_to_ass(hex_rgb: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> ASS '&HAABBGGRR'."""
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected #RRGGBB, got {hex_rgb!r}")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b.upper()}{g.upper()}{r.upper()}"


@dataclass(frozen=True)
class PipLayout:
    """Small streamer-cam PIP over full-bleed 9:16 gameplay."""
    width_frac: float = 0.22          # ~20% of frame width (example: 387/1920 = 20%)
    aspect: tuple[int, int] = (16, 9)
    x_margin_frac: float = 0.03       # from the left edge
    y_frac: float = 0.235             # top of the PIP, just under the hook overlay
    border_px: int = 3                # thin dark border (at 1080 wide)
    border_hex: str = "#101014"
    gameplay_fit: str = "cover"       # "cover" = full bleed (zoom/crop); no reserved bands


@dataclass(frozen=True)
class HookOverlayStyle:
    """'this GTA 6 moment got {Streamer}' overlaid at the top (no reserved band)."""
    font_name: str = "Anton"          # heavy condensed
    font_size: int = 116              # line 1, at PlayRes 1080x1920 (Anton cap height ~0.48 em)
    name_font_size: int = 160         # streamer name line
    fill_hex: str = "#ECFC04"
    stroke_hex: str = "#000000"
    outline: int = 9
    shadow: int = 3
    shadow_alpha: int = 0x60
    top_margin: int = 70              # px from top edge
    red_pill: bool = False            # optional red pill (example's "Clip #N" badge)
    pill_text: str = ""
    pill_hex: str = "#D71C14"


@dataclass(frozen=True)
class ReactionCaptionStyle:
    """Example caption look: lower third, ALL CAPS, white + cyan key word, thick stroke, no box."""
    font_name: str = "Anton"
    font_size: int = 168              # cap height ~80 px (example: ~4.6% of frame height)
    base_hex: str = "#FFFFFF"
    key_hex: str = "#07DEF4"
    stroke_hex: str = "#000000"
    outline: int = 11
    shadow: int = 4
    shadow_alpha: int = 0x50
    center_y_frac: float = 0.72       # lower third
    alt_center_y_fracs: tuple[float, ...] = (0.63, 0.80, 0.55)
    max_words: int = 3
    max_chars: int = 18
    pause_split_s: float = 0.35
    min_dur_s: float = 0.45
    pop_ms: int = 90
    # When the source already has burned captions: keep ours from colliding by moving it to the
    # next free slot; skip only when every slot collides.
    burned_caption_policy: str = "avoid_position"   # or "skip_if_burned"


@dataclass(frozen=True)
class GradeV3:
    """Clean, punchy, natural grade (example) instead of the v2 neon LUT."""
    denoise: str = "hqdn3d=0.4:0.4:1:1"
    sharpen_strength: float = 0.50     # cas
    cam_sharpen_strength: float = 0.40
    s_curve: str = "curves=master='0/0 0.25/0.225 0.5/0.5 0.75/0.775 1/1'"
    target_satavg: float = 15.0        # example gameplay 11.6-16.4
    satavg_band: tuple[float, float] = (13.0, 17.0)
    target_vavg: float = 132.0         # example 133.6 street
    vavg_band: tuple[float, float] = (130.0, 135.0)
    max_warm_k_drop: int = 2300        # cap on colortemperature drop (skin/blue protection)
    skin_red_desat: float = -0.10      # huesaturation on reds to protect skin
    use_lut: bool = False


@dataclass(frozen=True)
class CensorStyle:
    fill_hex: str = "#8A734C"
    opacity: float = 0.70
    feather_px: int = 16
    pad_frac: float = 0.60             # generous: detector boxes are tight, grow ~60% per side
    min_w_frac: float = 0.30           # of frame width
    time_pad_s: float = 0.30
    censor_score: float = 0.12         # skin-blob fraction of the plate (flag cue only, never censors alone)
    flag_score: float = 0.06           # kept for diagnostics
    explicit_censor: float = 0.45      # NudeNet explicit exposed part -> censor
    explicit_flag: float = 0.20        # 0.20-0.45 -> flagged for review
    body_cue: float = 0.35             # armpits/belly/male chest exposed + big skin blob -> flag
    sample_fps: float = 4.0
    cut_threshold: float = 28.0


@dataclass(frozen=True)
class EncodeV3:
    width: int = 1080
    height: int = 1920
    also_4k: bool = True
    vcodec: str = "libx264"
    profile: str = "high"
    level_1080: str = "4.2"
    level_4k: str = "5.2"
    crf: int = 18
    maxrate_1080: str = "16M"
    bufsize_1080: str = "32M"
    maxrate_4k: str = "45M"
    bufsize_4k: str = "90M"
    preset: str = "medium"
    pix_fmt: str = "yuv420p"
    movflags: str = "+faststart"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    target_lufs: float = -14.0
    target_tp: float = -1.5
    target_lra: float = 11.0
    keep_source_fps: bool = True       # 60 in -> 60 out; 30 in -> 30 out (never invent frames)


@dataclass(frozen=True)
class TemplateV3:
    version: str = "v3_example_look"
    pip: PipLayout = field(default_factory=PipLayout)
    hook: HookOverlayStyle = field(default_factory=HookOverlayStyle)
    captions: ReactionCaptionStyle = field(default_factory=ReactionCaptionStyle)
    grade: GradeV3 = field(default_factory=GradeV3)
    censor: CensorStyle = field(default_factory=CensorStyle)
    encode: EncodeV3 = field(default_factory=EncodeV3)
    content_policy: ContentPolicy = CONTENT_POLICY
    reference: str = "fictional sample reference clip (Flash Fern GTA 6 top 10 style)"


TEMPLATE_V3 = TemplateV3()

# Old template stays selectable; v2 renders go through render.render_account_variant unchanged.
TEMPLATE_VERSIONS: dict[str, str] = {
    "v2_hook_top_cam": "pipeline_v2.render.render_account_variant",
    "v3_example_look": "pipeline_v2.render_v3.render_v3",
}
DEFAULT_TEMPLATE_VERSION = "v2_hook_top_cam"  # flip only after Ymairis approves the v3 sample


def get_template(version: str):
    if version not in TEMPLATE_VERSIONS:
        raise KeyError(f"unknown template version {version!r}; choose from {sorted(TEMPLATE_VERSIONS)}")
    if version == "v3_example_look":
        return TEMPLATE_V3
    from .accounts import LAYOUT_TEMPLATE
    return LAYOUT_TEMPLATE
