"""Stream-and-chat-only content policy: keep the stream (gameplay + streamer cam) and live chat, reject the rest of the computer screen."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Permanent rule (Ymairis, 2026-11-26): only the stream and its live chat may appear.
ALLOWED_CONTENT = (
    "stream_gameplay",
    "streamer_cam_overlay",
    "live_chat_panel",
    "template_hook",  # our on-screen hook band, not computer chrome
)

FORBIDDEN_COMPUTER_UI = (
    "browser_chrome",       # tabs, bookmarks bar, address bar
    "youtube_page_ui",      # title/channel row, recommendations, subscribe row
    "player_controls",      # play/pause, 10s skip, progress bar, control timestamps
    "os_status_bar",        # phone/OS status bars
    "cursor",
    "notifications",
    "other_apps",
)


@dataclass(frozen=True)
class ContentPolicy:
    """Typed template constraint for every clip and render."""
    name: str = "stream_and_chat_only"
    allowed: tuple[str, ...] = ALLOWED_CONTENT
    forbidden: tuple[str, ...] = FORBIDDEN_COMPUTER_UI
    # Screen recordings are cropped to the video frame plus the live chat panel.
    screen_recording_action: str = "crop_to_video_frame_and_chat"
    # Controls drawn on top of the video cannot be cropped away without losing the stream.
    overlaid_controls_action: str = "skip_segments_or_reject"


CONTENT_POLICY = ContentPolicy()


@dataclass(frozen=True)
class ChromeFinding:
    kind: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h in frame pixels
    note: str
    overlaid_on_video: bool


@dataclass(frozen=True)
class ContentPolicyResult:
    ok: bool
    action: str  # "pass", "crop", "reject"
    findings: tuple[ChromeFinding, ...]
    crop_box: tuple[int, int, int, int] | None  # x,y,w,h to keep, if action=="crop"
    notes: str

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({f.kind for f in self.findings}))


def _luma(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]


def detect_forbidden_chrome(im: Image.Image) -> tuple[ChromeFinding, ...]:
    """Inspect one frame for computer/player/page chrome that is not stream or chat."""
    rgb = np.asarray(im.convert("RGB"))
    H, W = rgb.shape[:2]
    y = _luma(rgb)
    findings: list[ChromeFinding] = []

    # --- Player progress bar: thin, high-saturation (often red) horizontal line in the lower 18% ---
    bot = rgb[int(H * 0.82) :, :, :]
    bot_y = y[int(H * 0.82) :, :]
    # Red-ish, thin rows that span most of the width
    r, g, b = bot[:, :, 0].astype(np.int16), bot[:, :, 1].astype(np.int16), bot[:, :, 2].astype(np.int16)
    red = (r > 150) & (r > g + 50) & (r > b + 50)
    red_rows = red.mean(axis=1)
    for i, frac in enumerate(red_rows):
        if frac >= 0.35:
            # thin: neighboring rows should be weaker (a bar, not a red object)
            neigh = float(np.mean(red_rows[max(0, i - 6) : i] + red_rows[i + 1 : i + 7] if False else
                                  np.r_[red_rows[max(0, i - 4) : i], red_rows[i + 1 : i + 5]])) if len(red_rows) > 2 else 0
            # compute neighbor mean safely
            lo, hi = max(0, i - 4), min(len(red_rows), i + 5)
            others = np.r_[red_rows[lo:i], red_rows[i + 1 : hi]]
            neigh = float(others.mean()) if len(others) else 0.0
            if frac > neigh + 0.18:
                yy = int(H * 0.82) + i
                findings.append(ChromeFinding(
                    kind="player_controls",
                    confidence=min(1.0, 0.45 + frac),
                    bbox=(0, max(0, yy - 8), W, 16),
                    note=f"thin red progress-bar row at y={yy} covering {frac:.0%} of width",
                    overlaid_on_video=True,
                ))
                break

    # A bright line in a dark area is often a facecam white border, not a scrubber.
    # Only treat it as a control bar when it looks like a single thin scrubber
    # (no matching vertical borders that would close a rectangle) sitting in a
    # dark band at the extreme bottom, with a short neighbouring dark row.
    band = bot_y
    row_span = (band > 200).mean(axis=1)
    if len(row_span) >= 8:
        for i, frac in enumerate(row_span):
            if frac < 0.5:
                continue
            # cam frames have a matching bright line 80-400px below/above and vertical sides
            yy = int(H * 0.82) + i
            # skip if this row is the edge of a rectangle (vertical bright edges near the ends)
            xs = (band[i] > 200)
            if xs.any():
                x0 = int(np.argmax(xs))
                x1 = int(W - 1 - np.argmax(xs[::-1]))
                if x1 - x0 > int(W * 0.25):
                    # sample a vertical just inside the ends; a cam border stays bright
                    sl = rgb[max(0, yy): min(H, yy + min(int(H * 0.25), 400)), x0 : min(x0 + 3, W), :]
                    sr = rgb[max(0, yy): min(H, yy + min(int(H * 0.25), 400)), max(0, x1 - 2) : x1 + 1, :]
                    if sl.size and sr.size:
                        if (sl.min(axis=2) > 180).mean() > 0.2 and (sr.min(axis=2) > 180).mean() > 0.2:
                            continue  # rectangular white frame (streamer cam), not a scrubber
            # extreme-bottom dark control strip (YouTube/Twitch controls hug the player edge)
            if yy < int(H * 0.90):
                continue
            local = y[max(0, yy - 20): min(H, yy + 30)]
            if float(local.mean()) < 50 and frac >= 0.55:
                findings.append(ChromeFinding(
                    kind="player_controls",
                    confidence=0.72,
                    bbox=(0, max(0, yy - 12), W, 28),
                    note=f"thin scrubber in a dark bottom control strip at y={yy}",
                    overlaid_on_video=True,
                ))
                break

    # --- Top browser / tab / address bar: a wide, relatively flat light (or mid-grey) strip ---
    top_h = max(8, int(H * 0.08))
    top = rgb[:top_h]
    top_y = y[:top_h]
    # Address/tab bars are horizontally uniform (low row variance) and span the width.
    row_std = top_y.std(axis=1)
    row_mean_t = top_y.mean(axis=1)
    flat_light = (row_std < 18) & (row_mean_t > 200)
    flat_mid = (row_std < 16) & (row_mean_t > 140) & (row_mean_t < 200)
    if flat_light.mean() > 0.35 or (flat_light.mean() + flat_mid.mean()) > 0.55:
        # Avoid flagging a naturally flat bright sky: require a second, different strip
        # (tabs vs address) or a very thin tall-to-wide bar at the extreme top.
        findings.append(ChromeFinding(
            kind="browser_chrome",
            confidence=0.55 + 0.3 * float(flat_light.mean()),
            bbox=(0, 0, W, top_h),
            note="flat light/mid strip across the top (tab or address bar)",
            overlaid_on_video=False,
        ))

    # --- OS / phone status bar: very thin top strip with icon-like left/right lumps ---
    sh = max(6, int(round(H * 0.025)))
    status = y[:sh]
    # Status bars are short, fairly dark or light, with small bright icons at the sides.
    left = status[:, : max(8, W // 8)]
    right = status[:, -max(8, W // 8) :]
    mid = status[:, W // 3 : 2 * W // 3]
    if status.std() < 40 and left.std() > mid.std() + 4 and right.std() > mid.std() + 4:
        if status.mean() < 60 or status.mean() > 180:
            findings.append(ChromeFinding(
                kind="os_status_bar",
                confidence=0.6,
                bbox=(0, 0, W, sh),
                note="thin top status-bar strip with side icon activity",
                overlaid_on_video=False,
            ))

    # De-duplicate overlapping findings of the same kind (keep the highest confidence).
    by: dict[str, ChromeFinding] = {}
    for f in findings:
        if f.kind not in by or f.confidence > by[f.kind].confidence:
            by[f.kind] = f
    return tuple(by.values())


def evaluate_content_policy(
    frames: list[Image.Image],
    policy: ContentPolicy = CONTENT_POLICY,
) -> ContentPolicyResult:
    """Combine per-frame findings. Overlaid player controls => reject; cropable chrome => crop."""
    all_f: list[ChromeFinding] = []
    for im in frames:
        all_f.extend(detect_forbidden_chrome(im))
    if not all_f:
        return ContentPolicyResult(True, "pass", (), None, "stream and chat only; no computer chrome found")

    overlaid = [f for f in all_f if f.overlaid_on_video and f.kind == "player_controls"]
    if overlaid:
        best = max(overlaid, key=lambda f: f.confidence)
        if best.confidence >= 0.6:
            return ContentPolicyResult(
                False,
                "reject",
                tuple(all_f),
                None,
                "player controls are overlaid on the video frame; skip these segments or reject the clip",
            )

    # Cropable chrome lives in the margins (top browser/status). Keep the interior.
    cropable = [f for f in all_f if not f.overlaid_on_video]
    if cropable and not overlaid:
        # Suggested crop: below the lowest top-bar and above any bottom page UI we found
        H, W = frames[0].size[1], frames[0].size[0]
        top_cut = 0
        bot_cut = H
        for f in cropable:
            x, y, w, h = f.bbox
            if y <= H * 0.2:
                top_cut = max(top_cut, y + h)
            if y >= H * 0.75:
                bot_cut = min(bot_cut, y)
        if bot_cut - top_cut >= int(H * 0.5):
            box = (0, top_cut, W, bot_cut - top_cut)
            return ContentPolicyResult(
                True,
                "crop",
                tuple(all_f),
                box,
                f"screen recording: crop to the video frame (and chat if present) y={top_cut}..{bot_cut}",
            )

    return ContentPolicyResult(
        False,
        "reject",
        tuple(all_f),
        None,
        "forbidden computer UI found and cannot be safely cropped",
    )


def evaluate_video_content_policy(video_path: Path, sample_times: list[float] | None = None) -> ContentPolicyResult:
    """Sample frames from a clip and apply CONTENT_POLICY."""
    import subprocess
    import tempfile
    from .render import probe_video, RenderError

    probe = probe_video(video_path)
    dur = max(0.5, probe.duration_s)
    if sample_times is None:
        sample_times = [
            min(0.4, dur * 0.05),
            min(max(1.0, dur * 0.35), max(0.3, dur - 0.2)),
            min(max(2.0, dur * 0.7), max(0.4, dur - 0.15)),
        ]
    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="chrome_") as tmp:
        tmp_p = Path(tmp)
        for i, ts in enumerate(sample_times):
            dest = tmp_p / f"c{i}.png"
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
            frames.append(Image.open(dest).convert("RGB").copy())
    if not frames:
        raise RenderError(f"Could not sample frames for content policy: {video_path}")
    return evaluate_content_policy(frames)


def make_synthetic_player_chrome(w: int = 1080, h: int = 1920) -> Image.Image:
    """Test fixture: a gameplay-like frame with a YouTube-style control bar overlaid."""
    im = Image.new("RGB", (w, h), (30, 80, 40))
    d = ImageDraw.Draw(im)
    # fake gameplay gradient
    for y in range(h):
        d.line([(0, y), (w, y)], fill=(20, 40 + (y * 40 // h), 30))
    # dark control bar + red progress
    bar_y = int(h * 0.88)
    d.rectangle([0, bar_y, w, h], fill=(10, 10, 10))
    d.rectangle([40, bar_y + 18, w - 40, bar_y + 24], fill=(80, 80, 80))
    d.rectangle([40, bar_y + 18, int(w * 0.55), bar_y + 24], fill=(220, 20, 20))
    d.ellipse([int(w * 0.55) - 8, bar_y + 12, int(w * 0.55) + 10, bar_y + 30], fill=(255, 255, 255))
    # play triangle + skip
    d.polygon([(60, bar_y + 50), (60, bar_y + 90), (100, bar_y + 70)], fill=(240, 240, 240))
    d.text((120, bar_y + 58), "0:12 / 1:04", fill=(230, 230, 230))
    return im


def make_synthetic_browser_chrome(w: int = 1280, h: int = 720) -> Image.Image:
    """Test fixture: a window with a tab strip and address bar above a video."""
    im = Image.new("RGB", (w, h), (40, 40, 40))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 36], fill=(230, 230, 232))  # tab bar
    d.rectangle([8, 6, 160, 30], fill=(250, 250, 250))
    d.rectangle([0, 36, w, 72], fill=(245, 245, 247))  # address bar
    d.rounded_rectangle([80, 42, w - 80, 66], radius=8, fill=(255, 255, 255), outline=(200, 200, 200))
    # video area
    d.rectangle([0, 72, w, h], fill=(20, 90, 50))
    return im


def make_synthetic_clean_stream(w: int = 1080, h: int = 1920) -> Image.Image:
    """Test fixture: gameplay + a streamer cam, no computer chrome."""
    im = Image.new("RGB", (w, h), (20, 70, 40))
    d = ImageDraw.Draw(im)
    for y in range(h):
        d.line([(0, y), (w, y)], fill=(30, 50 + (y * 80 // h) % 120, 70))
    # cam box
    d.rectangle([200, 80, 880, 560], fill=(80, 50, 40), outline=(255, 255, 255), width=4)
    d.ellipse([420, 200, 660, 480], fill=(196, 140, 110))
    return im
