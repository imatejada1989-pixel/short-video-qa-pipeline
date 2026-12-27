"""Every channel must render with the approved topcamstyle quality preset."""
from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.accounts import ACCOUNT_ORDER, DELIVERY_CHANNELS, ENCODE_TEMPLATE, LAYOUT_TEMPLATE, get_account
from pipeline_v2.quality_preset import (
    QUALITY_PRESET,
    QualityPresetError,
    assert_matches_quality_preset,
    cam_slot,
)


def _account_quality_kwargs(account: str) -> dict:
    cfg = get_account(account)
    # RenderProfile has no per-account layout/encode override; dressing is LUT + hook only.
    assert not hasattr(cfg.render_profile, "layout") or getattr(cfg.render_profile, "layout", None) is None
    return dict(
        scale_flags=LAYOUT_TEMPLATE.scale_flags,
        denoise=LAYOUT_TEMPLATE.denoise,
        cam_sharpen=LAYOUT_TEMPLATE.cam_sharpen,
        gameplay_sharpen=LAYOUT_TEMPLATE.gameplay_sharpen,
        work_width=LAYOUT_TEMPLATE.output_width,
        work_height=LAYOUT_TEMPLATE.output_height,
        delivery_width=LAYOUT_TEMPLATE.delivery_width,
        delivery_height=LAYOUT_TEMPLATE.delivery_height,
        vcodec=ENCODE_TEMPLATE.vcodec,
        profile=ENCODE_TEMPLATE.profile,
        level=ENCODE_TEMPLATE.level,
        maxrate=ENCODE_TEMPLATE.maxrate,
        bufsize=ENCODE_TEMPLATE.bufsize,
        pix_fmt=ENCODE_TEMPLATE.pix_fmt,
    )


class TestQualityPresetIsSingleSourceOfTruth(unittest.TestCase):
    def test_layout_and_encode_templates_match_preset(self) -> None:
        p = QUALITY_PRESET
        self.assertEqual(LAYOUT_TEMPLATE.name, p.name)
        self.assertEqual(LAYOUT_TEMPLATE.output_width, p.work_width)
        self.assertEqual(LAYOUT_TEMPLATE.output_height, p.work_height)
        self.assertEqual(LAYOUT_TEMPLATE.delivery_width, p.delivery_width)
        self.assertEqual(LAYOUT_TEMPLATE.delivery_height, p.delivery_height)
        self.assertEqual(LAYOUT_TEMPLATE.scale_flags, p.scale_flags)
        self.assertEqual(LAYOUT_TEMPLATE.denoise, p.denoise)
        self.assertEqual(LAYOUT_TEMPLATE.cam_sharpen, p.cam_sharpen)
        self.assertEqual(LAYOUT_TEMPLATE.gameplay_sharpen, p.gameplay_sharpen)
        self.assertEqual(ENCODE_TEMPLATE.vcodec, p.vcodec)
        self.assertEqual(ENCODE_TEMPLATE.profile, p.profile)
        self.assertEqual(ENCODE_TEMPLATE.level, p.level)
        self.assertEqual(ENCODE_TEMPLATE.crf, p.crf)
        self.assertEqual(ENCODE_TEMPLATE.maxrate, p.maxrate)
        self.assertEqual(ENCODE_TEMPLATE.bufsize, p.bufsize)
        self.assertEqual(ENCODE_TEMPLATE.pix_fmt, p.pix_fmt)
        self.assertEqual(ENCODE_TEMPLATE.preset, p.preset)
        self.assertEqual(ENCODE_TEMPLATE.audio_codec, p.audio_codec)
        self.assertEqual(ENCODE_TEMPLATE.audio_bitrate, p.audio_bitrate)
        self.assertEqual(ENCODE_TEMPLATE.target_lufs, p.target_lufs)
        self.assertEqual(p.lut_filename, "miami_vice_s35.cube")
        self.assertEqual(p.lut_strength, 0.35)
        self.assertEqual(p.neon_boost, 1.05)

    def test_every_channel_resolves_to_the_same_quality_preset(self) -> None:
        self.assertGreaterEqual(len(ACCOUNT_ORDER), 6)
        self.assertTrue(set(ACCOUNT_ORDER).issubset(DELIVERY_CHANNELS))
        for channel in DELIVERY_CHANNELS:
            with self.subTest(channel=channel):
                if channel in ACCOUNT_ORDER:
                    assert_matches_quality_preset(**_account_quality_kwargs(channel))
                    cfg = get_account(channel)
                    self.assertEqual(cfg.render_profile.zoom, 1.0)
                    self.assertEqual(cfg.render_profile.pan_x, 0.0)
                    self.assertEqual(cfg.render_profile.pan_y, 0.0)
                    self.assertEqual(cfg.render_profile.lut_filename, QUALITY_PRESET.lut_filename)
                    self.assertEqual(cfg.render_profile.lut_strength, QUALITY_PRESET.lut_strength)
                    self.assertEqual(cfg.render_profile.neon_boost, QUALITY_PRESET.neon_boost)
                else:
                    # reddit, twitch, sample_longform have no per-channel layout/grade override.
                    assert_matches_quality_preset(**_account_quality_kwargs(ACCOUNT_ORDER[0]))

    def test_conflicting_preset_fails(self) -> None:
        kwargs = _account_quality_kwargs(ACCOUNT_ORDER[0])
        kwargs["level"] = "5.2"
        kwargs["maxrate"] = "45M"
        with self.assertRaises(QualityPresetError) as ctx:
            assert_matches_quality_preset(**kwargs)
        self.assertIn("topcam_v1", str(ctx.exception))
        self.assertIn("level", str(ctx.exception))

    def test_cam_slot_preserves_aspect(self) -> None:
        # A nearly square cam must not be stretched to 860x600.
        w, h, x, y = cam_slot(184, 180)
        self.assertEqual(y, QUALITY_PRESET.cam_y_base * QUALITY_PRESET.work_scale)
        self.assertLessEqual(h, QUALITY_PRESET.cam_max_h_base * QUALITY_PRESET.work_scale)
        self.assertAlmostEqual(w / h, 184 / 180, places=2)
        self.assertEqual(x, (QUALITY_PRESET.work_width - w) // 2)


if __name__ == "__main__":
    unittest.main()
