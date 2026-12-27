"""Frame-level tests for the 4K hook-top / cam / gameplay template and the stream-and-chat policy."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

from pipeline_v2.accounts import ACCOUNT_ORDER, CONTENT_POLICY, ENCODE_TEMPLATE, LAYOUT_TEMPLATE, get_account
from pipeline_v2.captions import known_streamer, on_screen_hook_text, HOOK_TEXT_TEMPLATE
from pipeline_v2.chrome import (
    evaluate_content_policy,
    evaluate_video_content_policy,
    make_synthetic_browser_chrome,
    make_synthetic_clean_stream,
    make_synthetic_player_chrome,
)
from pipeline_v2.layout import detect_layout_from_image
from pipeline_v2.render import luma_clip_fractions, measure_loudness, probe_video

FIXTURES = Path(__file__).resolve().parent.parent / "samples" / "media"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_media import sample_render, sample_source  # noqa: E402


class TestHookAndStreamer(unittest.TestCase):
    def test_hook_pattern_uses_creator_map_display_name(self) -> None:
        self.assertEqual(HOOK_TEXT_TEMPLATE, "this GTA 6 moment got {streamer}")
        self.assertEqual(on_screen_hook_text("riverarcade-018-00h09m44s-2233"), "this GTA 6 moment got River Arcade")
        self.assertEqual(on_screen_hook_text("novaplays-146-00h27m39s-0206"), "this GTA 6 moment got Nova Plays")
        self.assertEqual(on_screen_hook_text("2026-11-20 18-07-31 - Nova Plays.mp4"), "this GTA 6 moment got Nova Plays")
        self.assertEqual(on_screen_hook_text("quietquest-068"), "this GTA 6 moment got Quiet Quest")
        self.assertEqual(on_screen_hook_text("pixelpilot-068"), "this GTA 6 moment got Pixel Pilot")

    def test_unknown_and_nocredit_get_no_hook(self) -> None:
        self.assertIsNone(known_streamer("nocredit-001-00h00m00s"))
        self.assertIsNone(on_screen_hook_text("nocredit-001-00h00m00s"))
        self.assertIsNone(on_screen_hook_text("2026-11-20-18-07-31-unknowncreator"))
        self.assertIsNone(on_screen_hook_text("c4bef258-c906-4d25-838a-1c21fda3c80e"))
        self.assertIsNone(on_screen_hook_text("2026-11-01-12-00-00"))  # date-only, no invented "2026"


class TestLayoutDetection(unittest.TestCase):
    def test_bottom_pip_riverarcade(self) -> None:
        L = detect_layout_from_image(Image.open(FIXTURES / "layout_bottom_pip_sample.png"))
        self.assertEqual(L.mode, "bottom_pip")
        self.assertIsNotNone(L.cam)
        self.assertGreater(L.cam.y, 1000)  # type: ignore[union-attr]
        self.assertLess(L.gameplay.y, L.cam.y)  # type: ignore[union-attr]

    def test_top_cam_novaplays(self) -> None:
        L = detect_layout_from_image(Image.open(FIXTURES / "layout_top_cam_split_sample.png"))
        self.assertEqual(L.mode, "top_cam_split")
        self.assertIsNotNone(L.cam)
        self.assertEqual(L.cam.y, 0)  # type: ignore[union-attr]
        self.assertGreater(L.cam.h, 600)  # type: ignore[union-attr]

    def test_top_pip_pixelpilot(self) -> None:
        L = detect_layout_from_image(Image.open(FIXTURES / "layout_top_pip_sample.png"))
        self.assertEqual(L.mode, "top_pip")
        self.assertIsNotNone(L.cam)
        self.assertLess(L.cam.y, 200)  # type: ignore[union-attr]

    def test_letterbox_is_not_silently_treated_as_a_cam(self) -> None:
        L = detect_layout_from_image(Image.open(FIXTURES / "layout_letterbox_sample.png"))
        self.assertEqual(L.mode, "letterboxed_no_cam")
        self.assertIsNone(L.cam)
        self.assertIn("no streamer cam", L.notes)


class TestContentPolicy(unittest.TestCase):
    def test_policy_is_stream_and_chat_only(self) -> None:
        self.assertEqual(CONTENT_POLICY.name, "stream_and_chat_only")
        self.assertIn("stream_gameplay", CONTENT_POLICY.allowed)
        self.assertIn("streamer_cam_overlay", CONTENT_POLICY.allowed)
        self.assertIn("live_chat_panel", CONTENT_POLICY.allowed)
        for item in ("browser_chrome", "player_controls", "youtube_page_ui", "os_status_bar", "cursor", "notifications", "other_apps"):
            self.assertIn(item, CONTENT_POLICY.forbidden)
        self.assertEqual(CONTENT_POLICY.overlaid_controls_action, "skip_segments_or_reject")
        self.assertEqual(CONTENT_POLICY.screen_recording_action, "crop_to_video_frame_and_chat")

    def test_clean_stream_passes(self) -> None:
        r = evaluate_content_policy([make_synthetic_clean_stream()])
        self.assertTrue(r.ok)
        self.assertEqual(r.action, "pass")

    def test_overlaid_player_controls_are_rejected(self) -> None:
        r = evaluate_content_policy([make_synthetic_player_chrome()])
        self.assertFalse(r.ok)
        self.assertEqual(r.action, "reject")
        self.assertIn("player_controls", r.kinds)

    def test_browser_chrome_is_cropped_not_kept(self) -> None:
        r = evaluate_content_policy([make_synthetic_browser_chrome()])
        self.assertEqual(r.action, "crop")
        self.assertIn("browser_chrome", r.kinds)
        self.assertIsNotNone(r.crop_box)
        self.assertGreater(r.crop_box[1], 0)  # type: ignore[index]  # top cut below the tab/address bar


class TestSampleRenderFrames(unittest.TestCase):
    """Checks a production render of the generated fictional sample clip against the template."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sample = sample_render("sample_clips_ig")
        cls.ass_path = cls.sample.with_suffix(".ass")
        cls.probe = probe_video(cls.sample)
        cls.policy = evaluate_video_content_policy(cls.sample)
        frames_dir = cls.sample.parent / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        cls.frames = {}
        for ts in ("0.5", "4.0"):
            path = frames_dir / f"sample_frame_{ts.replace('.', '_')}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", ts, "-i", str(cls.sample), "-frames:v", "1", str(path)],
                check=True,
            )
            cls.frames[ts] = Image.open(path).convert("RGB")
        cls.scale = LAYOUT_TEMPLATE.delivery_height / LAYOUT_TEMPLATE.output_height

    def _band(self, im: Image.Image, y0_work: int, y1_work: int) -> Image.Image:
        w = im.size[0]
        return im.crop((0, int(y0_work * self.scale), w, int(y1_work * self.scale)))

    def test_delivery_geometry_and_duration(self) -> None:
        self.assertEqual((self.probe.width, self.probe.height), (1080, 1920))
        self.assertLessEqual(abs(self.probe.duration_s - 6.0), 0.35)
        self.assertEqual(LAYOUT_TEMPLATE.output_width, 2160)  # work canvas
        self.assertEqual(LAYOUT_TEMPLATE.output_height, 3840)
        self.assertEqual(LAYOUT_TEMPLATE.delivery_width, 1080)
        self.assertEqual(LAYOUT_TEMPLATE.delivery_height, 1920)
        self.assertEqual(ENCODE_TEMPLATE.crf, 18)
        self.assertEqual(ENCODE_TEMPLATE.profile, "high")
        self.assertEqual(ENCODE_TEMPLATE.level, "4.2")
        self.assertEqual(ENCODE_TEMPLATE.maxrate, "16M")
        self.assertEqual(ENCODE_TEMPLATE.preset, "medium")

    def test_loudness_near_minus_14_lufs(self) -> None:
        lufs = measure_loudness(self.sample)
        self.assertGreaterEqual(lufs["input_i"], -16.0)
        self.assertLessEqual(lufs["input_i"], -12.0)

    def test_hook_is_at_the_very_top(self) -> None:
        hook_text = "this GTA 6 moment got Nova Plays"
        ass = self.ass_path.read_text(encoding="utf-8")
        self.assertIn("this GTA 6 moment got", ass)
        self.assertIn("Nova Plays", ass)
        self.assertNotIn("Dialogue: 0,", ass)  # no word-level subtitle events
        im = self.frames["0.5"]
        hook = self._band(im, 0, LAYOUT_TEMPLATE.hook_band_px)
        cam = self._band(im, LAYOUT_TEMPLATE.hook_band_px, LAYOUT_TEMPLATE.hook_band_px + LAYOUT_TEMPLATE.cam_band_px)
        # The hook band carries bright hook text on the darkened background plate.
        self.assertGreater(hook.convert("L").getextrema()[1], 200)
        self.assertGreater(sum(cam.resize((1, 1)).getpixel((0, 0))) / 3, 80)
        self.assertEqual(on_screen_hook_text(sample_source().name), hook_text)

    def test_cam_under_hook_gameplay_below(self) -> None:
        im = self.frames["4.0"]
        top = LAYOUT_TEMPLATE.hook_band_px + LAYOUT_TEMPLATE.cam_band_px
        game = self._band(im, top, LAYOUT_TEMPLATE.output_height)
        hook = self._band(im, 0, LAYOUT_TEMPLATE.hook_band_px)
        self.assertGreater(hook.convert("L").getextrema()[1], 200)
        self.assertGreater(sum(game.resize((1, 1)).getpixel((0, 0))), 150)

    def test_no_second_subtitle_layer(self) -> None:
        ass = self.ass_path.read_text(encoding="utf-8")
        self.assertEqual(ass.count("Dialogue:"), 1)
        bottom = self.frames["4.0"].crop((0, 1750, 1080, 1920))
        self.assertGreater(bottom.convert("L").resize((1, 1)).getpixel((0, 0)), 20)

    def test_luma_clipping_under_half_percent_vs_source(self) -> None:
        src_frame = self.sample.parent / "frames" / "source_t4.0.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", "4.0", "-i", str(sample_source()), "-frames:v", "1", str(src_frame)],
            check=True,
        )
        top = LAYOUT_TEMPLATE.hook_band_px + LAYOUT_TEMPLATE.cam_band_px
        out_game = self._band(self.frames["4.0"], top, LAYOUT_TEMPLATE.output_height)
        src_im = Image.open(src_frame).convert("RGB")
        src_game = src_im.crop((0, 706, src_im.size[0], src_im.size[1]))
        out0, out255 = luma_clip_fractions(out_game)
        src0, src255 = luma_clip_fractions(src_game)
        self.assertLess(out0 - src0, 0.005)
        self.assertLess(out255 - src255, 0.005)

    def test_sample_passes_stream_and_chat_policy(self) -> None:
        self.assertTrue(self.policy.ok)
        self.assertEqual(self.policy.action, "pass")
        self.assertEqual(self.policy.kinds, ())


class TestAccountHookStylesDistinct(unittest.TestCase):
    def test_each_account_keeps_its_own_hook_style(self) -> None:
        fonts = [get_account(a).render_profile.hook_style.font_name for a in ACCOUNT_ORDER]
        colors = [get_account(a).render_profile.hook_ass_color for a in ACCOUNT_ORDER]
        self.assertEqual(len(set(fonts)), 6)
        self.assertEqual(len(set(colors)), 6)
        from pipeline_v2.quality_preset import QUALITY_PRESET
        strengths = [get_account(a).render_profile.lut_strength for a in ACCOUNT_ORDER]
        luts = [get_account(a).render_profile.lut_filename for a in ACCOUNT_ORDER]
        neons = [get_account(a).render_profile.neon_boost for a in ACCOUNT_ORDER]
        self.assertEqual(set(strengths), {QUALITY_PRESET.lut_strength})
        self.assertEqual(set(luts), {QUALITY_PRESET.lut_filename})
        self.assertEqual(set(neons), {QUALITY_PRESET.neon_boost})


if __name__ == "__main__":
    unittest.main()
