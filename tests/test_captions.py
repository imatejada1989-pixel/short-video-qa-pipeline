"""Behavior and invariant tests for per-account captions and guards."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.accounts import ACCOUNT_ORDER, Platform, get_account
from pipeline_v2.captions import (
    CaptionResult,
    CaptionValidationError,
    generate_all_captions,
    generate_caption,
    parse_clip_stem,
    validate_caption,
)


class TestCaptions(unittest.TestCase):
    def test_deterministic_and_unique_across_six_accounts(self) -> None:
        clips = [
            "novaplays-146-00h27m39s-0206.mp4",
            "pixelpilot-068-00h28m18s-0206.mp4",
            "flashfern-top3-01.mp4",
            "quietquest-top3-02.mp4",
        ]
        for clip in clips:
            run_a = generate_all_captions(clip)
            run_b = generate_all_captions(clip)
            self.assertEqual(run_a, run_b, f"Non-deterministic output for {clip}")
            self.assertEqual(tuple(run_a.keys()), ACCOUNT_ORDER)
            summaries = [r.summary for r in run_a.values()]
            self.assertEqual(len(set(summaries)), 6, f"Duplicate caption text for {clip}")
            hooks = [r.hook for r in run_a.values()]
            self.assertEqual(len(set(hooks)), 6, f"Duplicate hook text for {clip}")
            ctas = [r.cta for r in run_a.values()]
            self.assertGreaterEqual(len(set(ctas)), 5)

    def test_platform_limits_and_credits(self) -> None:
        res = generate_all_captions("novaplays-146-00h27m39s-0206.mp4")
        for acc, cap in res.items():
            cfg = get_account(acc)
            self.assertLessEqual(len(cap.summary), cfg.max_caption_chars)
            self.assertGreaterEqual(len(cap.hashtags), 1)
            self.assertLessEqual(len(cap.hashtags), cfg.max_hashtags)
            self.assertIn("@novaplays", cap.summary)
            if cfg.platform == Platform.YOUTUBE:
                self.assertIsNotNone(cap.youtube_title)
                self.assertLessEqual(len(cap.youtube_title or ""), 100)
            else:
                self.assertIsNone(cap.youtube_title)

        out_path = ROOT / "tests" / "outputs" / "sample_captions_novaplays_146.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    acc: {
                        "platform": cap.platform.value,
                        "youtube_title": cap.youtube_title,
                        "hashtags": list(cap.hashtags),
                        "summary": cap.summary,
                    }
                    for acc, cap in res.items()
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    def test_caption_guards_reject_forbidden_and_overflow(self) -> None:
        base = generate_caption("novaplays-146-00h27m39s-0206.mp4", "sample_clips_ig")
        bad_cases = [
            CaptionResult(**{**base.__dict__, "summary": "   "}),
            CaptionResult(**{**base.__dict__, "summary": base.summary + "\n$file:/tmp/secret.txt"}),
            CaptionResult(**{**base.__dict__, "summary": base.summary + "\n/workspace/gta_diag/foo"}),
            CaptionResult(**{**base.__dict__, "summary": "No credit here #GTA6"}),
            CaptionResult(**{**base.__dict__, "summary": "Credit: @x\n#a #b #c #d #e #f"}),
        ]
        for bad in bad_cases:
            with self.assertRaises(CaptionValidationError):
                validate_caption(bad)

        yt_base = generate_caption("novaplays-146-00h27m39s-0206.mp4", "@sample_shorts_yt")
        with self.assertRaises(CaptionValidationError):
            validate_caption(CaptionResult(**{**yt_base.__dict__, "youtube_title": "X" * 101}))
        with self.assertRaises(CaptionValidationError):
            validate_caption(CaptionResult(**{**yt_base.__dict__, "youtube_title": None}))

    def test_parse_clip_stem_variants(self) -> None:
        a = parse_clip_stem("/tmp/riverarcade-top3-01.mp4")
        self.assertEqual(a.creator_name, "River Arcade")
        self.assertEqual(a.label, "")  # labels never carry clip or sequence numbers


if __name__ == "__main__":
    unittest.main()
