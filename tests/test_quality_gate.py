"""Cinematic-clean gate: Harbor Plays references pass; degraded copies fail."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.quality_gate import (
    GATE_SCHEMA,
    QualityGateError,
    THRESHOLDS,
    assert_cinematic_clean,
    assert_plan_renders_ready,
    assert_upload_allowed,
    inspect_clip,
    sidecar_path,
)
from pipeline_v2.quality_preset import QUALITY_PRESET
from pipeline_v2.render_v3 import render_v3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_media import sample_render  # noqa: E402

# Generated fictional sample renders (sample data), production settings.
REF_SHORT = sample_render("sample_clips_ig")
REF_ZOMBIE = sample_render("sample_vault_ig")
OUT = ROOT / "tests" / "outputs" / "quality_gate"


def _nudity_model_installed() -> bool:
    """The NudeNet 640m model is not redistributed; see README, Model setup."""
    import os
    env = os.environ.get("NUDENET_MODEL_PATH")
    return Path(env).exists() if env else (ROOT / "pipeline_v2" / "models" / "640m.onnx").exists()


def _assert_fails_closed_without_model(case: unittest.TestCase, call) -> None:
    with case.assertRaises(QualityGateError) as ctx:
        call()
    case.assertIn("nudity gate could not scan", str(ctx.exception))


def _ffmpeg(dest: Path, args: list[str]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args, str(dest)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dest.exists():
        raise RuntimeError(r.stderr[-1500:])
    return dest


class TestThresholdsDocumented(unittest.TestCase):
    def test_thresholds_match_harborplays_envelope(self) -> None:
        t = THRESHOLDS
        self.assertEqual(t.width, QUALITY_PRESET.delivery_width)
        self.assertEqual(t.height, QUALITY_PRESET.delivery_height)
        self.assertEqual(t.fps, QUALITY_PRESET.fps)
        self.assertEqual(t.min_video_bitrate_production, 2_500_000)
        self.assertEqual(t.min_audio_bitrate, 128_000)
        self.assertEqual(t.min_lufs, -16.5)
        self.assertEqual(t.max_lufs, -11.5)
        self.assertEqual(t.max_true_peak_db, 0.0)
        self.assertEqual(t.max_silence_s, 1.5)
        self.assertEqual(t.max_black_s, 0.15)
        self.assertEqual(t.max_freeze_s, 0.50)
        self.assertEqual(t.min_cam_laplacian, 250.0)
        self.assertEqual(t.min_game_laplacian_mean, 8.0)
        self.assertEqual(t.min_hook_laplacian, 80.0)
        self.assertEqual(t.min_saturation, 0.12)
        self.assertEqual(t.max_saturation, 0.90)
        self.assertEqual(t.min_contrast, 15.0)
        self.assertEqual(t.min_colorfulness, 10.0)
        self.assertEqual(t.letterbox_min_px, 40)
        self.assertEqual(t.cam_top_white_y, (170, 220))


class TestSampleReferencesPass(unittest.TestCase):
    def test_helicopter_short_passes(self) -> None:
        self.assertTrue(REF_SHORT.exists())
        report = assert_cinematic_clean(REF_SHORT, production=True, write_sidecar=True)
        self.assertTrue(report["passed"], report["failed"])
        self.assertEqual(report["preset"], "topcam_v1")
        self.assertEqual(report["schema"], GATE_SCHEMA)
        self.assertTrue(sidecar_path(REF_SHORT).exists())

    def test_zombie_range_passes(self) -> None:
        self.assertTrue(REF_ZOMBIE.exists())
        report = assert_cinematic_clean(REF_ZOMBIE, production=True, write_sidecar=True)
        self.assertTrue(report["passed"], report["failed"])

    def test_upload_allowed_accepts_matching_sidecar(self) -> None:
        assert_cinematic_clean(REF_SHORT, production=True, write_sidecar=True)
        if not _nudity_model_installed():
            _assert_fails_closed_without_model(self, lambda: assert_upload_allowed(REF_SHORT))
            return
        again = assert_upload_allowed(REF_SHORT)
        self.assertTrue(again["passed"])
        self.assertEqual(again["sha256"], inspect_clip(REF_SHORT)["sha256"])


class TestDegradedClipsFail(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REF_SHORT.exists():
            raise unittest.SkipTest(f"missing reference {REF_SHORT}")
        OUT.mkdir(parents=True, exist_ok=True)
        # Use a 4s trim so degraded encodes stay fast.
        cls.base = OUT / "ref_trim.mp4"
        _ffmpeg(cls.base, ["-i", str(REF_SHORT), "-t", "4.0", "-c", "copy"])

    def _failing(self, name: str, args: list[str], expected_check: str) -> None:
        dest = OUT / f"bad_{name}.mp4"
        _ffmpeg(dest, args)
        report = inspect_clip(dest, production=True, clip_stem=dest.stem)
        self.assertFalse(report["passed"], f"{name} unexpectedly passed: {json.dumps(report['checks'], indent=2)[:1500]}")
        self.assertIn(
            expected_check,
            report["failed"],
            f"{name} failed {report['failed']}, expected {expected_check}",
        )
        with self.assertRaises(QualityGateError) as ctx:
            assert_upload_allowed(dest)
        self.assertIn(expected_check, str(ctx.exception))

    def test_wrong_resolution_fails(self) -> None:
        self._failing("resolution", ["-i", str(self.base), "-vf", "scale=720:1280", "-c:a", "copy"], "resolution")

    def test_low_fps_fails(self) -> None:
        self._failing("fps", ["-i", str(self.base), "-r", "15", "-c:a", "copy"], "fps")

    def test_letterbox_fails(self) -> None:
        # 16:9 picture padded to 9:16 with black bars.
        vf = "scale=1080:608,pad=1080:1920:0:656:black"
        self._failing("letterbox", ["-i", str(self.base), "-vf", vf, "-c:a", "copy"], "letterbox")

    def test_blur_fails_sharpness(self) -> None:
        self._failing("blur", ["-i", str(self.base), "-vf", "gblur=sigma=8", "-c:a", "copy"], "sharpness_cam")

    def test_grayscale_fails_grade(self) -> None:
        self._failing("gray", ["-i", str(self.base), "-vf", "hue=s=0", "-c:a", "copy"], "color_grade")

    def test_silence_fails(self) -> None:
        self._failing("silence", ["-i", str(self.base), "-af", "volume=0", "-c:v", "copy"], "silence")

    def test_freeze_fails(self) -> None:
        # Loop a single mid frame, keep the original audio and 1080x1920 @ 30fps.
        frame = OUT / "freeze_frame.png"
        dest = OUT / "bad_freeze.mp4"
        _ffmpeg(frame, ["-ss", "1.0", "-i", str(self.base), "-frames:v", "1"])
        _ffmpeg(dest, [
            "-loop", "1", "-t", "4", "-i", str(frame),
            "-i", str(self.base),
            "-map", "0:v:0", "-map", "1:a:0",
            "-r", "30", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", "4", "-shortest",
        ])
        report = inspect_clip(dest, production=True, clip_stem=dest.stem)
        self.assertFalse(report["passed"], report["failed"])
        self.assertIn("frozen_frames", report["failed"], report["failed"])
        with self.assertRaises(QualityGateError):
            assert_upload_allowed(dest)

    def test_black_frames_fail(self) -> None:
        # Prepend 0.4s of black at delivery resolution.
        black = OUT / "black.mp4"
        _ffmpeg(black, ["-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=0.4", "-t", "0.4"])
        dest = OUT / "bad_black.mp4"
        _ffmpeg(dest, ["-i", str(black), "-i", str(self.base), "-filter_complex",
                       "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-an", "-t", "4"])
        report = inspect_clip(dest, production=True, clip_stem=dest.stem)
        self.assertFalse(report["passed"], report["failed"])
        self.assertIn("black_frames", report["failed"])

    def test_soft_bitrate_fails_in_production(self) -> None:
        dest = OUT / "bad_bitrate.mp4"
        _ffmpeg(dest, ["-i", str(self.base), "-c:v", "libx264", "-crf", "40", "-preset", "veryfast", "-c:a", "copy"])
        report = inspect_clip(dest, production=True, clip_stem=dest.stem)
        self.assertFalse(report["passed"], report["failed"])
        self.assertIn("video_bitrate", report["failed"])
        # The same soft file is allowed to skip the bitrate floor for test encodes.
        report_test = inspect_clip(dest, production=False, clip_stem=dest.stem)
        self.assertNotIn("video_bitrate", report_test["failed"])

    def test_blocked_ip_filename_fails(self) -> None:
        dest = OUT / "flower_in_a_hurricane.mp4"
        _ffmpeg(dest, ["-i", str(self.base), "-t", "4", "-c", "copy"])
        report = inspect_clip(dest, production=True, clip_stem=dest.stem)
        self.assertFalse(report["passed"])
        self.assertIn("ip_filename", report["failed"])

    def test_nocredit_filename_fails(self) -> None:
        dest = OUT / "nocredit-clip.mp4"
        _ffmpeg(dest, ["-i", str(self.base), "-t", "4", "-c", "copy"])
        report = inspect_clip(dest, production=True, clip_stem="nocredit-001-00h00m00s")
        self.assertFalse(report["passed"])
        self.assertIn("ip_filename", report["failed"])


class TestDeliveryChokepoints(unittest.TestCase):
    def test_render_v3_is_retired(self) -> None:
        with self.assertRaises(Exception) as ctx:
            render_v3(REF_SHORT, OUT / "should_not_exist.mp4")
        self.assertIn("topcam_v1", str(ctx.exception))
        self.assertFalse((OUT / "should_not_exist.mp4").exists())

    def test_missing_file_is_refused(self) -> None:
        with self.assertRaises(QualityGateError):
            assert_upload_allowed(OUT / "does-not-exist.mp4")

    def test_plan_refuses_existing_bad_render(self) -> None:
        dest = OUT / "plan_bad.mp4"
        _ffmpeg(dest, ["-i", str(REF_SHORT), "-t", "4", "-vf", "hue=s=0", "-c:a", "copy"])
        plan = {"posts": [{"account": "sample_clips_ig", "clip_stem": dest.stem, "rendered_file": str(dest)}]}
        with self.assertRaises(QualityGateError):
            assert_plan_renders_ready(plan)

    def test_plan_ignores_missing_placeholder_renders(self) -> None:
        plan = {"posts": [{"account": "sample_clips_ig", "clip_stem": "demo", "rendered_file": "/tmp/missing-placeholder.mp4"}]}
        assert_plan_renders_ready(plan)  # does not raise

    def test_plan_accepts_harborplays_render(self) -> None:
        assert_cinematic_clean(REF_SHORT, production=True, write_sidecar=True)
        plan = {"posts": [{"account": "sample_clips_ig", "clip_stem": REF_SHORT.stem, "rendered_file": str(REF_SHORT)}]}
        if not _nudity_model_installed():
            _assert_fails_closed_without_model(self, lambda: assert_plan_renders_ready(plan))
            return
        assert_plan_renders_ready(plan)


class TestRenderPathLint(unittest.TestCase):
    """Every delivery encode path must import the preset assert or the upload gate."""

    ALLOW_WITHOUT_GATE = {
        "pipeline_v2/quality_gate.py",
        "pipeline_v2/transcribe.py",
        "pipeline_v2/chrome.py",
        "pipeline_v2/censor.py",
        "pipeline_v2/layout.py",
        "pipeline_v2/luts/generate_miami_vice_lut.py",
        "pipeline_v2/render_v3.py",  # retired; default call raises
    }

    def test_delivery_scripts_import_the_gate(self) -> None:
        root = ROOT
        skip_parts = {
            "vendor", "__pycache__", ".git", "fix1128", "caption_fixes",
            "tests", "dropbox_sync", "showtime_123", "treg_integration_20261127",
            "monetization_screen_20261127", "sharpness_tests_20261127",
            "differentiator_20261127", "top3_clean",
        }
        offenders: list[str] = []
        for path in root.rglob("*.py"):
            rel = path.relative_to(root).as_posix()
            if any(part in skip_parts or part in rel.split("/") for part in skip_parts):
                continue
            if rel in self.ALLOW_WITHOUT_GATE:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            encodes = ("filter_complex" in text or "libx264" in text) and "ffmpeg" in text
            if not encodes:
                continue
            gated = (
                "assert_matches_quality_preset" in text
                or "assert_cinematic_clean" in text
                or "assert_upload_allowed" in text
                or "build_quality_filter_complex" in text
            )
            if not gated:
                offenders.append(rel)
        self.assertEqual(offenders, [], f"render/export scripts missing the quality gate: {offenders}")


if __name__ == "__main__":
    unittest.main()
