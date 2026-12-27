"""End-to-end render test on a generated fictional sample clip across all six account profiles."""
from __future__ import annotations

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.accounts import ACCOUNT_ORDER
from pipeline_v2.render import (
    compare_renders_perceptual,
    measure_loudness,
    probe_video,
    render_all_accounts,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_media import sample_source  # noqa: E402

REAL_CLIP = sample_source()  # generated fictional sample clip (sample data)


class TestRealClipRender(unittest.TestCase):
    def test_render_all_six_profiles_on_real_clip(self) -> None:
        self.assertTrue(REAL_CLIP.exists(), f"Missing real test clip: {REAL_CLIP}")
        src_probe = probe_video(REAL_CLIP)

        out_dir = ROOT / "tests" / "outputs" / "renders"
        results = render_all_accounts(REAL_CLIP, out_dir=out_dir, crf=23, preset="veryfast")
        self.assertEqual(tuple(results.keys()), ACCOUNT_ORDER)

        # 1. File integrity, geometry, duration bounds, LUFS
        loudness_by_acc: dict[str, dict[str, float]] = {}
        for acc, res in results.items():
            out_p = Path(res.output_path)
            self.assertTrue(out_p.exists())
            self.assertGreater(res.size_bytes, 100_000)
            self.assertEqual((res.width, res.height), (1080, 1920))
            self.assertLessEqual(abs(res.duration_s - src_probe.duration_s), 0.35)
            lufs = measure_loudness(out_p)
            loudness_by_acc[acc] = lufs
            self.assertGreaterEqual(lufs["input_i"], -16.5, f"{acc} too quiet: {lufs}")
            self.assertLessEqual(lufs["input_i"], -11.5, f"{acc} too loud: {lufs}")

        # 1b. Hook wording, no second subtitle layer, topcamstyle 1080 delivery, content policy
        from pipeline_v2.captions import on_screen_hook_text
        from pipeline_v2.chrome import evaluate_video_content_policy
        expected_hook = on_screen_hook_text(REAL_CLIP.name)
        self.assertEqual(expected_hook, "this GTA 6 moment got Nova Plays")
        for acc, res in results.items():
            self.assertEqual((res.width, res.height), (1080, 1920))
            self.assertEqual(res.hook_text, expected_hook)
            ass = Path(res.ass_path).read_text(encoding="utf-8")
            self.assertIn("this GTA 6 moment got", ass)
            self.assertEqual(ass.count("Dialogue:"), 1)
            self.assertIn(res.layout_mode, {"top_cam_split", "top_pip", "bottom_pip"})
        policy = evaluate_video_content_policy(Path(results[ACCOUNT_ORDER[0]].output_path))
        self.assertTrue(policy.ok)
        self.assertEqual(policy.action, "pass")

        # 2. Byte-level uniqueness (SHA-256)
        hashes = [r.sha256 for r in results.values()]
        self.assertEqual(len(set(hashes)), 6, "Rendered MP4 hashes must all differ")

        # 3. Pairwise perceptual difference across all 15 account pairs
        pair_metrics: list[dict] = []
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_path = Path(tmpd)
            for idx, (acc_a, acc_b) in enumerate(itertools.combinations(ACCOUNT_ORDER, 2)):
                m = compare_renders_perceptual(
                    Path(results[acc_a].output_path),
                    Path(results[acc_b].output_path),
                    tmp_path / f"pair_{idx}",
                )
                pair_metrics.append({"a": acc_a, "b": acc_b, **m})
                # Grade and layout are shared. Hook typography may still differ, so the
                # opening frame can change while the mid gameplay frame stays nearly identical.
                self.assertGreater(m["ssim"], 0.40, f"{acc_a} vs {acc_b} diverged unexpectedly: {m}")
                self.assertGreater(m["rmse_0_5s"], 1.5, f"{acc_a} vs {acc_b} hook frame too similar: {m}")

        report = {
            "source_clip": REAL_CLIP.name,
            "sample_data": True,
            "source_duration_s": src_probe.duration_s,
            "source_dimensions": [src_probe.width, src_probe.height],
            "renders": {
                acc: {
                    "profile_id": r.profile_id,
                    "output_path": r.output_path,
                    "sha256": r.sha256,
                    "size_bytes": r.size_bytes,
                    "width": r.width,
                    "height": r.height,
                    "duration_s": r.duration_s,
                    "transcript_mode": r.transcript_mode,
                    "loudness": loudness_by_acc[acc],
                }
                for acc, r in results.items()
            },
            "pairwise_perceptual_diff": pair_metrics,
        }
        report_path = ROOT / "tests" / "outputs" / "render_test_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
