"""Template v3 "example_look" renderer (selectable; v2 render.py is untouched).

9:16 full-bleed gameplay, small 16:9 streamer-cam PIP with a thin dark border, hook overlaid at
the top, example-style reaction captions from faster-whisper, calibrated natural grade,
automatic tan-box censor, -14 LUFS. Content policy stays stream_and_chat_only.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .burned_text import BurnedSample, TextBox, detect_burned_text
from .captions import on_screen_hook_text, parse_clip_stem
from .censor import CensorPlan, censor_overlay_png, plan_censor, sample_frames
from .chrome import CONTENT_POLICY, evaluate_video_content_policy
from .grade_v3 import GradeParams, cam_chain, calibrate, grade_chain, measure_signalstats
from .layout import Rect, SourceLayout, detect_source_layout, even
from .reaction_captions import PlacedPhrase, build_phrases, build_v3_ass, place_phrases
from .render import RenderError, measure_loudness, probe_video, sha256_file
from .template_v3 import TEMPLATE_V3, TemplateV3
from .transcribe import TranscriptResult, transcribe_words


def _esc(path: Path) -> str:
    return str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


@dataclass(frozen=True)
class CoverMap:
    """Maps gameplay-plate pixels to 1080-wide output pixels for the cover (full-bleed) crop."""
    plate: Rect
    scale: float
    scaled_w: int
    scaled_h: int
    off_x: int
    off_y: int
    out_w: int
    out_h: int

    def to_out(self, b: TextBox) -> TextBox:
        return TextBox(
            int(round(b.x * self.scale)) - self.off_x,
            int(round(b.y * self.scale)) - self.off_y,
            int(round(b.w * self.scale)),
            int(round(b.h * self.scale)),
        )

    def clipped(self, b: TextBox, margin: int = 4) -> bool:
        o = self.to_out(b)
        return o.x < margin or o.x + o.w > self.out_w - margin or o.y < 0 or o.y + o.h > self.out_h


def cover_map(plate: Rect, out_w: int, out_h: int) -> CoverMap:
    s = max(out_w / plate.w, out_h / plate.h)
    sw, sh = even(math.ceil(plate.w * s)), even(math.ceil(plate.h * s))
    return CoverMap(plate, s, sw, sh, even((sw - out_w) // 2), even((sh - out_h) // 2), out_w, out_h)


def pip_geometry(tpl: TemplateV3, out_w: int, out_h: int) -> tuple[int, int, int, int, int]:
    """(x, y, w, h, border) of the PIP *including* its border, in output pixels."""
    k = out_w / 1080.0
    b = max(1, int(round(tpl.pip.border_px * k)))
    w = even(int(round(out_w * tpl.pip.width_frac)))
    aw, ah = tpl.pip.aspect
    h = even(int(round(w * ah / aw)))
    x = even(int(round(out_w * tpl.pip.x_margin_frac)))
    y = even(int(round(out_h * tpl.pip.y_frac)))
    return x, y, w + 2 * b, h + 2 * b, b


def cam_crop_16x9(cam: Rect, src_frame: np.ndarray | None, trim_bottom: int = 14) -> Rect:
    """16:9 crop inside the source cam, centred on the face (skin centroid), dropping the bottom
    rows where finished edits draw a progress bar."""
    usable_h = max(64, cam.h - trim_bottom)
    tw, th = cam.w, even(int(cam.w * 9 / 16))
    if th > usable_h:
        th = even(usable_h)
        tw = even(int(th * 16 / 9))
    cy = cam.y + usable_h // 2
    if src_frame is not None:
        reg = src_frame[cam.y: cam.y + usable_h, cam.x: cam.x + cam.w].astype(np.int32)
        r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
        m = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & ((r - g) > 15)
        if m.sum() > 200:
            ys = np.nonzero(m)[0]
            cy = cam.y + int(np.median(ys)) + int(0.08 * th)
    y0 = max(cam.y, min(cam.y + usable_h - th, cy - th // 2))
    x0 = cam.x + (cam.w - tw) // 2
    return Rect(even(x0), even(y0), tw, th)


@dataclass(frozen=True)
class SuppressSegment:
    """Burned source text removed with ffmpeg delogo (edge interpolation) on the gameplay plate."""
    start: float
    end: float
    box: TextBox      # plate pixels (source), padded
    reason: str


def _is_persistent(b: TextBox, samples: list[BurnedSample], frac: float = 0.8) -> bool:
    hits = sum(any(abs(o.y - b.y) < 12 and abs(o.x - b.x) < 40 for o in s.boxes) for s in samples)
    return hits >= frac * max(1, len(samples))


def plan_burned_text(
    samples: list[BurnedSample],
    cmap: CoverMap,
    hook_zone: TextBox,
    step: float,
    phrase_windows: list[tuple[float, float]] | None = None,
    pad: int = 14,
) -> tuple[list[SuppressSegment], list[tuple[float, TextBox]]]:
    """Decide what to do with text already burned into the source edit.

    Persistent text (streamer credit) is kept. Other burned text is removed (delogo) when it would be
    cut off by the full-bleed crop, when it sits under our hook (duplicate hook), or when it shows
    during one of our reaction captions (no doubled captions). Everything else stays visible and our
    captions are placed around it. Returns (suppress segments in plate px, visible boxes in output px).
    """
    phrase_windows = phrase_windows or []
    raw: list[tuple[float, TextBox, str]] = []
    visible: list[tuple[float, TextBox]] = []
    for s in samples:
        for b in s.boxes:
            o = cmap.to_out(b)
            if _is_persistent(b, samples):
                visible.append((s.t, o))
                continue
            if cmap.clipped(b):
                why = "cut off by the full-bleed crop"
            elif o.intersects(hook_zone, pad=8):
                why = "under our hook overlay (duplicate hook)"
            elif any(s.t + step / 2 >= a and s.t - step / 2 <= z for a, z in phrase_windows):
                why = "burned caption during our reaction caption (no doubling)"
            else:
                visible.append((s.t, o))
                continue
            raw.append((s.t, b, why))
    segs: list[SuppressSegment] = []
    for t, b, why in sorted(raw, key=lambda r: (r[0], r[1].y)):
        a, z = max(0.0, t - step / 2), t + step / 2
        bp = TextBox(b.x - pad, b.y - pad, b.w + 2 * pad, b.h + 2 * pad)
        for i, sg in enumerate(segs):
            if a <= sg.end + 1e-6 and sg.box.intersects(bp, pad=20):
                x0, y0 = min(sg.box.x, bp.x), min(sg.box.y, bp.y)
                x1 = max(sg.box.x + sg.box.w, bp.x + bp.w); y1 = max(sg.box.y + sg.box.h, bp.y + bp.h)
                reason = sg.reason if why in sg.reason else f"{sg.reason}; {why}"
                segs[i] = SuppressSegment(sg.start, max(sg.end, z), TextBox(x0, y0, x1 - x0, y1 - y0), reason)
                break
        else:
            segs.append(SuppressSegment(a, z, bp, why))
    return segs, visible


def delogo_filters(segs: list[SuppressSegment], plate_w: int, plate_h: int) -> list[str]:
    out = []
    for sg in segs:
        x0 = max(1, sg.box.x); y0 = max(1, sg.box.y)
        x1 = min(plate_w - 2, sg.box.x + sg.box.w); y1 = min(plate_h - 2, sg.box.y + sg.box.h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        out.append(f"delogo=x={x0}:y={y0}:w={x1 - x0}:h={y1 - y0}:enable='between(t,{sg.start:.3f},{sg.end:.3f})'")
    return out


def _clamp_box(b: TextBox, W: int, H: int, pad: int) -> tuple[int, int, int, int]:
    x0, y0 = max(0, b.x - pad), max(0, b.y - pad)
    x1, y1 = min(W, b.x + b.w + pad), min(H, b.y + b.h + pad)
    return even(x0), even(y0), even(max(16, x1 - x0)), even(max(16, y1 - y0))


@dataclass
class V3Report:
    source: str
    streamer: str | None
    hook_text: str | None
    layout_mode: str
    cam_crop: tuple[int, int, int, int] | None
    pip: tuple[int, int, int, int]
    cover: dict
    fps: float
    grade: dict
    transcript_mode: str
    words: int
    phrases: list[dict] = field(default_factory=list)
    burned_text: list[dict] = field(default_factory=list)
    hook_windows: list[tuple[float, float]] = field(default_factory=list)
    censor_segments: list[dict] = field(default_factory=list)
    censor_flags: list[dict] = field(default_factory=list)
    content_policy: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    loudness_in: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def render_v3(
    source_path: Path,
    out_path: Path,
    tpl: TemplateV3 = TEMPLATE_V3,
    work_dir: Path | None = None,
    also_4k_path: Path | None = None,
    transcript: TranscriptResult | None = None,
    allow_legacy_template: bool = False,
    detector=None,
) -> V3Report:
    if not allow_legacy_template:
        from .quality_preset import QualityPresetError
        raise QualityPresetError(
            "The v3 example_look template is retired for production. "
            "Every GTA 6 clip must be rendered with pipeline_v2.render.render_account_variant "
            "(topcam_v1). Tests may pass allow_legacy_template=True."
        )
    probe = probe_video(source_path)
    W, H = tpl.encode.width, tpl.encode.height
    work = work_dir or out_path.parent / (out_path.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    # --- content policy (unchanged rule) ---
    policy = evaluate_video_content_policy(source_path)
    if policy.action == "reject":
        raise RenderError(f"Content policy '{CONTENT_POLICY.name}': {policy.notes}")
    src_crop = policy.crop_box if policy.action == "crop" else None
    layout: SourceLayout = detect_source_layout(source_path, source_crop=src_crop)

    ident = parse_clip_stem(source_path.name)
    hook_text = on_screen_hook_text(source_path.name)

    # --- geometry ---
    sx = src_crop[0] if src_crop else 0
    sy = src_crop[1] if src_crop else 0
    if layout.gameplay is not None:
        g = layout.gameplay
        plate = Rect(g.x + sx, g.y + sy, g.w, g.h)
    else:
        plate = Rect(sx, sy, src_crop[2] if src_crop else probe.width, src_crop[3] if src_crop else probe.height)
    cmap = cover_map(plate, W, H)
    px, py, pw, ph, pb = pip_geometry(tpl, W, H)

    mid = work / "mid.png"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{probe.duration_s / 2:.2f}",
                    "-i", str(source_path), "-frames:v", "1", str(mid)], capture_output=True)
    mid_arr = np.asarray(Image.open(mid).convert("RGB")) if mid.exists() else None
    cam_rect = None
    if layout.has_cam and layout.cam is not None:
        c = layout.cam
        cam_rect = cam_crop_16x9(Rect(c.x + sx, c.y + sy, c.w, c.h), mid_arr)
    else:
        notes.append(f"layout {layout.mode}: no streamer cam in source, so no PIP (never invented)")

    plate_vf = (
        f"crop={plate.w}:{plate.h}:{plate.x}:{plate.y},{tpl.grade.denoise},"
        f"scale={cmap.scaled_w}:{cmap.scaled_h}:flags=lanczos,crop={W}:{H}:{cmap.off_x}:{cmap.off_y}"
    )  # analysis view (burned text is removed in the render chain, after detection)

    # --- burned text in the source edit ---
    step = 0.25
    samples = detect_burned_text(source_path, (plate.x, plate.y, plate.w, plate.h), probe.duration_s, fps=1 / step)
    hs = tpl.hook
    hook_zone = TextBox(40, hs.top_margin - 10, W - 80,
                        int(hs.font_size * 1.25 + hs.name_font_size * 1.25 + 2 * hs.outline + 20))
    # --- transcript -> phrases ---
    tx = transcript or transcribe_words(source_path, ident.stem, probe.duration_s, model_size="base.en", vad=False)
    if tx.mode != "faster_whisper":
        notes.append(f"transcript mode {tx.mode}: captions are a stub, not real speech")
    phrases = build_phrases(tx.words, tpl.captions)
    windows = [(p.start, p.end) for p in phrases] if tpl.captions.burned_caption_policy == "avoid_position" else []
    supp_segs, visible = plan_burned_text(samples, cmap, hook_zone, step, phrase_windows=windows)
    delogos = delogo_filters(supp_segs, plate.w, plate.h)

    def burned_for(t0: float, t1: float) -> list[TextBox]:
        return [b for (t, b) in visible if t + step / 2 >= t0 and t - step / 2 <= t1]
    pip_box = TextBox(px, py, pw, ph)
    placed = place_phrases(phrases, tpl.captions, W, H, burned_for, reserved=[pip_box, hook_zone])

    hook_windows = [(0.0, probe.duration_s)] if hook_text else []

    # --- censor (gameplay plate, PIP area excluded) ---
    frames, times = sample_frames(source_path, plate_vf, tpl.censor.sample_fps)
    cplan: CensorPlan = plan_censor(frames, times, tpl.censor, exclude=[(px, py, pw, ph)], duration_s=probe.duration_s,
                            detector=detector)

    # --- grade calibration on the plate ---
    gp, tried = calibrate(source_path, plate_vf, tpl.grade, duration_s=probe.duration_s)
    if not gp.in_band:
        notes.append(f"grade: no setting reached both bands; closest SATAVG={gp.satavg} VAVG={gp.vavg}")

    # --- ASS ---
    def ass_for(scale_w: int, scale_h: int, path: Path) -> Path:
        k = scale_w / 1080.0
        scaled = [PlacedPhrase(pp.phrase, None if pp.center_y is None else int(pp.center_y * k), pp.note) for pp in placed]
        return build_v3_ass(path, scale_w, scale_h, hook_text, hook_windows, scaled, tpl.hook, tpl.captions, scale=k)

    loud = measure_loudness(source_path, tpl.encode.target_lufs, tpl.encode.target_tp, tpl.encode.target_lra) if probe.has_audio else {}

    def run(out: Path, ow: int, oh: int, level: str, maxrate: str, bufsize: str, preset: str) -> dict:
        k = ow / 1080.0
        cm = cover_map(plate, ow, oh)
        ppx, ppy, ppw, pph, ppb = pip_geometry(tpl, ow, oh)
        inner_w, inner_h = ppw - 2 * ppb, pph - 2 * ppb
        ass = ass_for(ow, oh, work / f"{out.stem}.ass")
        inputs = ["-i", str(source_path)]
        parts = [
            f"[0:v]split=2[gs][cs]",
            f"[gs]crop={plate.w}:{plate.h}:{plate.x}:{plate.y},{''.join(d + ',' for d in delogos)}{tpl.grade.denoise},"
            f"scale={cm.scaled_w}:{cm.scaled_h}:flags=lanczos,crop={ow}:{oh}:{cm.off_x}:{cm.off_y},"
            f"format=gbrp,{grade_chain(gp, tpl.grade)},cas=strength={tpl.grade.sharpen_strength:.2f},format=yuv420p[g0]",
        ]
        cur = "g0"
        for j, cs in enumerate(cplan.segments):
            x, y, w, h = cs.box
            png = censor_overlay_png(work / f"censor_{ow}_{j}.png", ow, oh,
                                     (int(x * k), int(y * k), int(w * k), int(h * k)),
                                     type(tpl.censor)(**{**asdict(tpl.censor), "feather_px": int(tpl.censor.feather_px * k)}))
            inputs += ["-loop", "1", "-i", str(png)]
            parts.append(f"[{cur}][{1 + j}:v]overlay=0:0:shortest=1:enable='between(t,{cs.start:.3f},{cs.end:.3f})'[cz{j}]")
            cur = f"cz{j}"
        if cam_rect is not None:
            parts.append(
                f"[cs]crop={cam_rect.w}:{cam_rect.h}:{cam_rect.x}:{cam_rect.y},{tpl.grade.denoise},"
                f"scale={inner_w}:{inner_h}:flags=lanczos,format=gbrp,{cam_chain(tpl.grade)},format=yuv420p,"
                f"pad={ppw}:{pph}:{ppb}:{ppb}:color=0x{tpl.pip.border_hex.lstrip('#')}[pip]"
            )
            parts.append(f"[{cur}][pip]overlay={ppx}:{ppy}:shortest=1[wp]")
            cur = "wp"
        else:
            parts.append("[cs]nullsink")
        parts.append(f"[{cur}]ass='{_esc(ass)}',format=yuv420p[outv]")
        fc = ";".join(parts)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", fc, "-map", "[outv]"]
        if probe.has_audio:
            e = tpl.encode
            af = (f"loudnorm=I={e.target_lufs}:TP={e.target_tp}:LRA={e.target_lra}:measured_I={loud['input_i']}:"
                  f"measured_TP={loud['input_tp']}:measured_LRA={loud['input_lra']}:measured_thresh={loud['input_thresh']}:"
                  f"offset={loud['target_offset']}:linear=true,aresample=48000")
            cmd += ["-map", "0:a:0", "-af", af, "-c:a", e.audio_codec, "-b:a", e.audio_bitrate, "-ac", "2"]
        e = tpl.encode
        cmd += ["-r", f"{probe.fps:.3f}", "-c:v", e.vcodec, "-preset", preset, "-profile:v", e.profile, "-level", level,
                "-pix_fmt", e.pix_fmt, "-crf", str(e.crf), "-maxrate", maxrate, "-bufsize", bufsize,
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-movflags", e.movflags, "-t", f"{probe.duration_s:.3f}", str(out)]
        t0 = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            (work / f"{out.stem}_ffmpeg_err.txt").write_text(r.stderr + "\n\n" + fc)
            raise RenderError(f"v3 render failed: {r.stderr[-1200:]}")
        op = probe_video(out)
        return {"path": str(out), "width": op.width, "height": op.height, "fps": op.fps, "duration_s": op.duration_s,
                "size_bytes": out.stat().st_size, "sha256": sha256_file(out), "render_s": round(time.monotonic() - t0, 1)}

    e = tpl.encode
    outputs = {"1080x1920": run(out_path, W, H, e.level_1080, e.maxrate_1080, e.bufsize_1080, e.preset)}
    if also_4k_path is not None:
        outputs["2160x3840"] = run(also_4k_path, 2160, 3840, e.level_4k, e.maxrate_4k, e.bufsize_4k, "fast")

    if probe.fps < 59:
        notes.append(f"source is {probe.fps:.0f} fps, so output stays {probe.fps:.0f} fps (60 only when the source is 60)")

    return V3Report(
        source=str(source_path), streamer=ident.creator_name, hook_text=hook_text, layout_mode=layout.mode,
        cam_crop=(cam_rect.x, cam_rect.y, cam_rect.w, cam_rect.h) if cam_rect else None,
        pip=(px, py, pw, ph),
        cover={"plate": [plate.x, plate.y, plate.w, plate.h], "scale": round(cmap.scale, 4),
               "kept_width_frac": round(W / cmap.scaled_w, 3)},
        fps=probe.fps,
        grade={"chosen": asdict(gp), "chain": grade_chain(gp, tpl.grade), "cas": tpl.grade.sharpen_strength,
               "denoise": tpl.grade.denoise, "candidates_in_band": sum(p.in_band for p in tried)},
        transcript_mode=tx.mode, words=len(tx.words),
        phrases=[{"text": pp.phrase.text, "key": None if pp.phrase.key_index is None else pp.phrase.words[pp.phrase.key_index],
                  "start": round(pp.phrase.start, 2), "end": round(pp.phrase.end, 2), "center_y": pp.center_y, "note": pp.note}
                 for pp in placed],
        burned_text=[{"start": round(b.start, 2), "end": round(b.end, 2), "plate_box": asdict(b.box), "action": "removed (delogo)", "reason": b.reason}
                     for b in supp_segs] + [{"kept_visible_boxes": len(visible), "note": "persistent streamer credit is kept"}],
        hook_windows=hook_windows,
        censor_segments=[{"start": s.start, "end": s.end, "box": s.box, "peak": s.peak_score} for s in cplan.segments],
        censor_flags=[{"t": v.t, "reason": v.reason, "box": v.detection.box} for v in cplan.flagged],
        content_policy={"name": CONTENT_POLICY.name, "result": policy.action, "notes": policy.notes},
        outputs=outputs, loudness_in=loud, notes=notes,
    )


def write_report(report: V3Report, path: Path) -> Path:
    path.write_text(json.dumps(asdict(report), indent=2, default=str) + "\n", encoding="utf-8")
    return path
