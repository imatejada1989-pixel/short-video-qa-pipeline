"""Per-account 4K renderer: hook at top, sharp streamer cam under it, gameplay below.

Default delivery is 1080x1920 (work 2160x3840 then lanczos-down), Top-cam style top-cam
layout, Miami Vice LUT (per-account strength), light denoise, lanczos, CAS sharpen,
two-pass -14 LUFS. Settings live in QUALITY_PRESET. Word-level subtitles are off by default
so existing burned-in captions and credits are left alone.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .accounts import (
    ACCOUNT_ORDER,
    ENCODE_TEMPLATE,
    LAYOUT_TEMPLATE,
    AccountConfig,
    EncodeTemplate,
    LayoutTemplate,
    RenderProfile,
    get_account,
)
from .quality_preset import (
    QUALITY_PRESET,
    assert_matches_quality_preset,
    cam_slot,
    gameplay_x_range,
)
from .captions import on_screen_hook_text, parse_clip_stem
from .chrome import CONTENT_POLICY, evaluate_video_content_policy
from .layout import SourceLayout, detect_source_layout, even
from .transcribe import TranscriptResult, transcribe_words

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
LUTS_DIR = PIPELINE_ROOT / "luts"


class RenderError(RuntimeError):
    """Raised when ffprobe or ffmpeg fails."""


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    duration_s: float
    has_audio: bool
    fps: float = 30.0


@dataclass(frozen=True)
class RenderResult:
    account: str
    profile_id: str
    source_path: str
    output_path: str
    ass_path: str
    sha256: str
    size_bytes: int
    width: int
    height: int
    duration_s: float
    transcript_mode: str
    layout_mode: str = ""
    hook_text: str | None = None
    layout_notes: str = ""
    render_s: float = 0.0


def _escape_ffmpeg_filter_path(path: Path) -> str:
    s = str(path.resolve())
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _ass_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = s % 60.0
    cs = int(round((secs - int(secs)) * 100))
    sec_i = int(secs)
    if cs >= 100:
        cs -= 100
        sec_i += 1
    if sec_i >= 60:
        sec_i -= 60
        mins += 1
    return f"{hrs}:{mins:02d}:{sec_i:02d}.{cs:02d}"


def _parse_fps(rate: str | None) -> float:
    if not rate or rate in {"0/0", "0"}:
        return 30.0
    if "/" in rate:
        a, b = rate.split("/", 1)
        try:
            den = float(b)
            return float(a) / den if den else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate)
    except ValueError:
        return 30.0


def probe_video(video_path: Path) -> VideoProbe:
    if not video_path.exists():
        raise RenderError(f"Source video does not exist: {video_path}")
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"ffprobe failed on {video_path}: {res.stderr}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not v_streams:
        raise RenderError(f"No video stream in {video_path}")
    vs = v_streams[0]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    dur_raw = vs.get("duration") or data.get("format", {}).get("duration") or 0.0
    fps = _parse_fps(vs.get("avg_frame_rate") or vs.get("r_frame_rate"))
    return VideoProbe(
        width=int(vs["width"]),
        height=int(vs["height"]),
        duration_s=float(dur_raw),
        has_audio=bool(a_streams),
        fps=fps if 1.0 <= fps <= 120.0 else 30.0,
    )


def compute_crop_rect(
    src_w: int,
    src_h: int,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> tuple[int, int, int, int]:
    """Compute even integer crop (w, h, x, y) targeting 9:16 portrait framing."""
    if zoom < 1.0:
        raise ValueError(f"zoom must be >= 1.0, got {zoom}")
    target_ratio = 9.0 / 16.0
    src_ratio = src_w / float(src_h)
    if src_ratio > target_ratio:
        base_h = src_h
        base_w = int(src_h * target_ratio)
    else:
        base_w = src_w
        base_h = int(src_w / target_ratio)

    cw = max(64, int((base_w / zoom) // 2) * 2)
    ch = max(64, int((base_h / zoom) // 2) * 2)
    cw = min(cw, src_w - (src_w % 2))
    ch = min(ch, src_h - (src_h % 2))

    center_x = (src_w - cw) / 2.0 + pan_x * src_w
    center_y = (src_h - ch) / 2.0 + pan_y * src_h
    cx = max(0, min(int(round(center_x)), src_w - cw))
    cy = max(0, min(int(round(center_y)), src_h - ch))
    return even(cw), even(ch), even(cx), even(cy)


def build_hook_ass(
    out_ass: Path,
    cfg: AccountConfig,
    hook_text: str | None,
    duration_s: float,
    layout: LayoutTemplate | None = None,
) -> Path:
    """Write a 4K ASS file with only the hook in the top band (no word-level subs)."""
    layout = layout or LAYOUT_TEMPLATE
    st = cfg.render_profile.hook_style
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {layout.output_width}
PlayResY: {layout.output_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: HookStyle,{st.font_name},{st.font_size},&H00FFFFFF,&H00FFFFFF,{st.outline_ass},{st.back_ass},-1,0,0,0,100,100,1,0,1,{st.outline},{st.shadow},{st.alignment},{st.margin_l},{st.margin_r},{st.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if hook_text:
        prefix = "this GTA 6 moment got "
        if hook_text.startswith(prefix):
            name = hook_text[len(prefix):]
            # Exact wording; name on the second line, in the account hook color, slightly larger.
            body = (
                r"{\fad(80,0)}"
                f"this GTA 6 moment got"
                r"\N"
                f"{{\\b1\\fs{st.name_font_size}\\c{cfg.render_profile.hook_ass_color}}}"
                f"{name}"
            )
        else:
            body = hook_text.replace("{", "").replace("}", "")
        # Full duration — the hook lives in the reserved top band for the whole clip.
        events.append(
            f"Dialogue: 1,{_ass_time(0.0)},{_ass_time(max(0.4, duration_s))},HookStyle,,0,0,0,,{body}"
        )
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


# Backward-compatible name used by older tests; now hook-only (no second subtitle layer).
def build_ass_file(
    out_ass: Path,
    cfg: AccountConfig,
    transcript: TranscriptResult | None,
    clip_stem: str,
    duration_s: float,
) -> Path:
    hook = on_screen_hook_text(clip_stem)
    return build_hook_ass(out_ass, cfg, hook, duration_s)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def neon_grade_filter(neon_boost: float) -> str:
    """Hue-targeted neon boost with reduced red balance to protect skin tones."""
    n = max(0.4, min(1.6, neon_boost))
    vib = round(0.16 * n, 3)
    # rbal < 1 keeps skin from going neon-red; cyans/magentas/blues get the lift.
    c = round(0.07 * n, 3)
    m = round(0.09 * n, 3)
    b = round(0.10 * n, 3)
    return (
        f"vibrance=intensity={vib}:rbal=0.80:gbal=1.0:bbal=1.16,"
        f"selectivecolor=correction_method=relative:"
        f"cyans=0.06 0 {c} -0.03:"
        f"blues={b*0.6:.3f} 0 {b} -0.03:"
        f"magentas={m} {m*0.5:.3f} 0 -0.03:"
        f"reds=0 0 -0.03 0.04"
    )


def _gameplay_crop(src_w: int, src_h: int, zoom: float, pan_x: float, pan_y: float) -> str:
    cw, ch, cx, cy = compute_crop_rect(src_w, src_h, zoom, pan_x, pan_y)
    return f"crop={cw}:{ch}:{cx}:{cy}"


def _even(n: int) -> int:
    return int(n) // 2 * 2


def build_quality_filter_complex(
    *,
    cam: tuple[int, int, int, int] | None,
    game_x: tuple[int, int],
    lut_path: Path,
    neon: str,
    ass_path: Path,
    titleband: bool,
    gameplay_rect: tuple[int, int, int, int] | None = None,
    source_crop: tuple[int, int, int, int] | None = None,
) -> str:
    """Top-cam style composition: blur fill, white-bordered top cam, gameplay, LUT, 1080 out."""
    p = QUALITY_PRESET
    S, W, H = p.work_scale, p.work_width, p.work_height
    flags = p.scale_flags
    wx, wy, ww, wh = p.win_x, p.win_y, p.win_w, p.win_h
    trim = p.win_inner_trim
    win_y = wy + trim
    win_h = wh - 2 * trim
    if titleband:
        bg_crop = f"crop={ww}:{win_h}:{wx}:{win_y}"
    elif gameplay_rect is not None:
        gx, gy, gw, gh0 = gameplay_rect
        bg_crop = f"crop={gw}:{gh0}:{gx}:{gy}"
    else:
        bg_crop = "null"
    splits = 3 if cam is not None else 2
    labels = "[a][b][c]" if cam is not None else "[a][c]"
    if source_crop:
        scx, scy, scw, sch = source_crop
        head = f"[0:v]crop={scw}:{sch}:{scx}:{scy},{p.denoise},split={splits}{labels};"
    else:
        head = f"[0:v]{p.denoise},split={splits}{labels};"
    bg = (
        f"[a]{bg_crop},scale={W}:{H}:flags={flags}:force_original_aspect_ratio=increase,"
        f"crop={W}:{H},{p.bg_blur},{p.bg_eq},setsar=1[bg];"
    )
    if cam is not None:
        cx, cy, cw, ch = cam
        cam_w, cam_h, cam_x, cam_y = cam_slot(cw, ch, p)
        pad = p.pad_work
        cam_f = (
            f"[b]crop={cw}:{ch}:{cx}:{cy},scale={cam_w}:{cam_h}:flags={flags},setsar=1,"
            f"{p.cam_sharpen},pad={cam_w+2*pad}:{cam_h+2*pad}:{pad}:{pad}:color=white[cam];"
        )
        game_y = cam_y + cam_h + p.gap_base * S
        ov = (
            f"[bg][cam]overlay={cam_x-pad}:{cam_y-pad}[s1];"
            f"[s1][game]overlay=0:{game_y}[stack];"
        )
    else:
        cam_f = ""
        cam_h = 0
        cam_y = p.cam_y_base * S
        game_y = cam_y + p.gap_base * S
        ov = f"[bg][game]overlay=0:{game_y}[stack];"
    gx0, gx1 = game_x
    gcw = max(2, gx1 - gx0)
    if titleband:
        gch = win_h
        gy = win_y
        gxs = gx0
    elif gameplay_rect is not None:
        gxs, gy, gcw2, gch = gameplay_rect
        gcw = gcw2
    else:
        gxs, gy, gch = gx0, 0, 1080
    gh = p.game_h_base * S
    # Cover the 2160-wide game plate (title-band windows are wider than the
    # canvas; top-cam-split gameplay is often narrower). Same look as the
    # Harbor Plays script's center-crop when the scaled plate is wider than W.
    game = (
        f"[c]crop={gcw}:{gch}:{gxs}:{gy},"
        f"scale={W}:{gh}:flags={flags}:force_original_aspect_ratio=increase,"
        f"crop={W}:{gh},setsar=1,{p.gameplay_sharpen}[game];"
    )
    lut = f"lut3d=file='{_escape_ffmpeg_filter_path(lut_path)}':interp=tetrahedral"
    ass = f"ass='{_escape_ffmpeg_filter_path(ass_path)}'"
    tail = (
        f"{ov}[stack]format=gbrp,{lut},{neon},format=yuv420p,"
        f"{ass},scale={p.delivery_width}:{p.delivery_height}:flags={flags}[outv]"
    )
    return head + bg + cam_f + game + tail


def render_account_variant(
    source_path: Path,
    account: str,
    out_dir: Path,
    transcript: TranscriptResult | None = None,
    source_loudness: dict[str, float] | None = None,
    crf: int | None = None,
    preset: str | None = None,
    layout: SourceLayout | None = None,
    layout_template: LayoutTemplate | None = None,
    encode: EncodeTemplate | None = None,
    ss: float | None = None,
    duration_s: float | None = None,
    cam_rect: tuple[int, int, int, int] | None = None,
    game_x: tuple[int, int] | None = None,
    hook_text_override: str | None = None,
    output_stem: str | None = None,
) -> RenderResult:
    import time as _time
    import tempfile

    cfg = get_account(account)
    prof: RenderProfile = cfg.render_profile
    tpl = layout_template or LAYOUT_TEMPLATE
    enc = encode or ENCODE_TEMPLATE
    crf = enc.crf if crf is None else crf
    preset = enc.preset if preset is None else preset

    # Every channel must use the approved quality preset for layout, encode, and grade.
    # Hook typography may still differ; captions and hashtags differ per account.
    assert_matches_quality_preset(
        scale_flags=tpl.scale_flags,
        denoise=tpl.denoise,
        cam_sharpen=tpl.cam_sharpen,
        gameplay_sharpen=tpl.gameplay_sharpen,
        work_width=tpl.output_width,
        work_height=tpl.output_height,
        delivery_width=tpl.delivery_width,
        delivery_height=tpl.delivery_height,
        vcodec=enc.vcodec,
        profile=enc.profile,
        level=enc.level,
        maxrate=enc.maxrate,
        bufsize=enc.bufsize,
        pix_fmt=enc.pix_fmt,
    )

    probe = probe_video(source_path)
    clip_stem = output_stem or parse_clip_stem(source_path.name).stem
    hook_text = hook_text_override or on_screen_hook_text(source_path.name) or on_screen_hook_text(clip_stem)

    if prof.lut_filename != QUALITY_PRESET.lut_filename or prof.neon_boost != QUALITY_PRESET.neon_boost:
        raise RenderError(
            f"Account {account!r} grade override blocked: lut={prof.lut_filename!r} "
            f"neon={prof.neon_boost} (required lut={QUALITY_PRESET.lut_filename!r} "
            f"neon={QUALITY_PRESET.neon_boost})"
        )
    lut_path = LUTS_DIR / QUALITY_PRESET.lut_filename
    if not lut_path.exists():
        raise RenderError(f"Missing LUT file: {lut_path}")

    policy = evaluate_video_content_policy(source_path)
    if policy.action == "reject":
        raise RenderError(
            f"Content policy '{CONTENT_POLICY.name}': {policy.notes}. "
            "Only the stream (gameplay + streamer cam) and live chat may appear; "
            "computer chrome, player controls, and other apps are not allowed."
        )
    source_crop = policy.crop_box if policy.action == "crop" else None
    if layout is None:
        layout = detect_source_layout(source_path, source_crop=source_crop)

    # Title-band raws are 1080x1920 with a 16:9 game window near y=655 and dark bars.
    # Do not treat a native top-cam split (cam near y=0) or an already-styled
    # 1080 delivery as a title-band source.
    win_y = QUALITY_PRESET.win_y
    if (probe.width, probe.height) != (1080, 1920):
        titleband = False
    elif cam_rect is not None:
        titleband = (win_y - 80) <= cam_rect[1] <= (win_y + QUALITY_PRESET.win_h)
    elif layout.gameplay is not None and abs(layout.gameplay.y - win_y) < 120:
        titleband = True
    elif (
        layout.has_cam
        and layout.cam is not None
        and (win_y - 40) <= layout.cam.y <= (win_y + QUALITY_PRESET.win_h)
    ):
        titleband = True
    elif layout.mode == "letterboxed_no_cam":
        titleband = True
    else:
        titleband = False

    cam: tuple[int, int, int, int] | None
    if cam_rect is not None:
        cam = cam_rect
        mode_note = "manual_cam"
    elif layout.has_cam and layout.cam is not None:
        c = layout.cam
        cam = (c.x, c.y, c.w, c.h)
        mode_note = layout.mode
    else:
        cam = None
        mode_note = layout.mode

    if game_x is not None:
        gx = game_x
    elif cam is not None:
        gx = gameplay_x_range(cam[0], cam[2], probe.width)
    elif titleband:
        gx = (0, QUALITY_PRESET.win_w)
    elif layout.gameplay is not None:
        gx = (layout.gameplay.x, layout.gameplay.x + layout.gameplay.w)
    else:
        gx = (0, probe.width)

    gameplay_rect = None
    if not titleband and layout.gameplay is not None:
        g = layout.gameplay
        gameplay_rect = (g.x, g.y, g.w, g.h)

    start = 0.0 if ss is None else max(0.0, float(ss))
    dur = float(duration_s) if duration_s is not None else max(0.2, probe.duration_s - start)
    hook_dur = max(0.2, dur)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{clip_stem}__{cfg.slug}.mp4"
    out_ass = out_dir / f"{clip_stem}__{cfg.slug}.ass"
    build_hook_ass(out_ass, cfg, hook_text, hook_dur, tpl)

    neon = neon_grade_filter(QUALITY_PRESET.neon_boost)
    filter_complex = build_quality_filter_complex(
        cam=cam,
        game_x=gx,
        lut_path=lut_path,
        neon=neon,
        ass_path=out_ass,
        titleband=titleband,
        gameplay_rect=gameplay_rect,
        source_crop=source_crop,
    )

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.4f}"]
    cmd += ["-t", f"{dur:.4f}", "-i", str(source_path)]

    if probe.has_audio:
        from .bleep import prepare_bleeped_wav
        # Bleep first, then measure and loudnorm the bleeped audio so the
        # cinematic-clean loudness and clipping checks still pass.
        bleep_dir = out_dir / ".bleep_work"
        bleep_dir.mkdir(parents=True, exist_ok=True)
        bleep_wav = bleep_dir / f"{clip_stem}.wav"
        bleep_res = prepare_bleeped_wav(
            source_path, bleep_wav, ss=start, duration_s=dur, sidecar_for=out_mp4,
        )
        if bleep_res.loudness is None:
            bleep_res.loudness = measure_loudness(
                bleep_res.wav_path, target_lufs=prof.target_lufs,
                target_tp=prof.target_tp, target_lra=prof.target_lra,
            )
        stats = bleep_res.loudness
        af = (
            f"loudnorm=I={prof.target_lufs}:TP={prof.target_tp}:LRA={prof.target_lra}:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true"
        )
        cmd += [
            "-i", str(bleep_res.wav_path),
            "-af", af,
            "-c:a", enc.audio_codec, "-b:a", enc.audio_bitrate, "-ac", "2", "-ar", "48000",
        ]
    else:
        cmd += ["-an"]

    # Output options (-map, codecs) must follow every -i input.
    cmd += ["-filter_complex", filter_complex, "-map", "[outv]"]
    if probe.has_audio:
        cmd += ["-map", "1:a:0"]

    cmd += [
        "-r", "30",
        "-c:v", enc.vcodec, "-preset", preset, "-profile:v", enc.profile, "-level", enc.level,
        "-pix_fmt", enc.pix_fmt, "-crf", str(crf),
        "-maxrate", enc.maxrate, "-bufsize", enc.bufsize,
        "-movflags", enc.movflags,
        "-t", f"{dur:.4f}",
        str(out_mp4),
    ]

    t0 = _time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = _time.monotonic() - t0
    if res.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size < 10_000:
        raise RenderError(f"ffmpeg render failed for {account}: {res.stderr[-1500:]}")

    out_probe = probe_video(out_mp4)
    tx_mode = "hook_only_no_word_subs"
    if transcript is not None:
        tx_mode = f"hook_only (ignored transcript mode={transcript.mode})"

    from .quality_gate import assert_cinematic_clean
    production = crf == QUALITY_PRESET.crf and preset == QUALITY_PRESET.preset
    assert_cinematic_clean(out_mp4, production=production, clip_stem=clip_stem, write_sidecar=True)

    return RenderResult(
        account=account,
        profile_id=prof.profile_id,
        source_path=str(source_path),
        output_path=str(out_mp4),
        ass_path=str(out_ass),
        sha256=sha256_file(out_mp4),
        size_bytes=out_mp4.stat().st_size,
        width=out_probe.width,
        height=out_probe.height,
        duration_s=out_probe.duration_s,
        transcript_mode=tx_mode,
        layout_mode=mode_note,
        hook_text=hook_text,
        layout_notes=(layout.notes + (f"; titleband={titleband}" if layout.notes else f"titleband={titleband}")),
        render_s=round(elapsed, 2),
    )


def render_all_accounts(
    source_path: Path,
    out_dir: Path,
    crf: int | None = None,
    preset: str | None = None,
) -> dict[str, RenderResult]:
    probe = probe_video(source_path)
    policy = evaluate_video_content_policy(source_path)
    if policy.action == "reject":
        raise RenderError(
            f"Content policy '{CONTENT_POLICY.name}': {policy.notes}. "
            "Only the stream (gameplay + streamer cam) and live chat may appear."
        )
    source_crop = policy.crop_box if policy.action == "crop" else None
    shared_layout = detect_source_layout(source_path, source_crop=source_crop)
    shared_loudness = measure_loudness(source_path) if probe.has_audio else None
    return {
        acc: render_account_variant(
            source_path=source_path,
            account=acc,
            out_dir=out_dir,
            transcript=None,
            source_loudness=shared_loudness,
            crf=crf,
            preset=preset,
            layout=shared_layout,
        )
        for acc in ACCOUNT_ORDER
    }


def measure_loudness(
    video_path: Path,
    target_lufs: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, float]:
    """Run ffmpeg loudnorm measurement pass to inspect LUFS and two-pass stats."""
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(video_path),
        "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"loudnorm measure failed on {video_path}: {res.stderr[-300:]}")
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, flags=re.S)
    if not m:
        raise RenderError(f"No loudnorm JSON found for {video_path}")
    raw = json.loads(m[-1])
    return {
        "input_i": float(raw["input_i"]),
        "input_tp": float(raw["input_tp"]),
        "input_lra": float(raw["input_lra"]),
        "input_thresh": float(raw["input_thresh"]),
        "target_offset": float(raw["target_offset"]),
    }


def luma_clip_fractions(image: Image.Image) -> tuple[float, float]:
    """Fraction of pixels with luma 0 and 255."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    y = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return float((y <= 0.5).mean()), float((y >= 254.5).mean())


def compare_renders_perceptual(path_a: Path, path_b: Path, tmp_dir: Path) -> dict[str, float]:
    """Measure SSIM and frame pixel RMSE between two rendered videos."""
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(path_a), "-i", str(path_b),
        "-lavfi", "ssim", "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"SSIM comparison failed: {res.stderr[-300:]}")
    m = re.search(r"All:([0-9.]+)", res.stderr)
    if not m:
        raise RenderError(f"Could not parse SSIM from: {res.stderr[-300:]}")
    ssim_all = float(m.group(1))

    tmp_dir.mkdir(parents=True, exist_ok=True)
    rmses: list[float] = []
    for ts in ("0.5", "3.0"):
        fa = tmp_dir / f"a_{ts}.png"
        fb = tmp_dir / f"b_{ts}.png"
        for src, dst in ((path_a, fa), (path_b, fb)):
            r = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", ts, "-i", str(src), "-frames:v", "1", str(dst)],
                capture_output=True, text=True,
            )
            if r.returncode != 0 or not dst.exists():
                raise RenderError(f"Frame extract failed at {ts}s for {src}")
        arr_a = np.asarray(Image.open(fa).convert("RGB"), dtype=np.float32)
        arr_b = np.asarray(Image.open(fb).convert("RGB"), dtype=np.float32)
        rmses.append(float(np.sqrt(np.mean((arr_a - arr_b) ** 2))))

    return {
        "ssim": round(ssim_all, 6),
        "rmse_0_5s": round(rmses[0], 3),
        "rmse_3_0s": round(rmses[1], 3),
    }
