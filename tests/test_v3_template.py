"""Template v3 'example_look' tests: captions, hook, burned text, censor, geometry, grade, sample."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.burned_text import BurnedSample, TextBox, detect_text_bands  # noqa: E402
from pipeline_v2.censor import (  # noqa: E402
    NUDENET_MODEL, BodyDetection, censor_overlay_png, judge_frame, plan_censor,
)
from pipeline_v2.grade_v3 import grade_chain, GradeParams  # noqa: E402
from pipeline_v2.layout import Rect  # noqa: E402
from pipeline_v2.reaction_captions import (  # noqa: E402
    Phrase, build_phrases, build_v3_ass, mask_profanity, place_phrases,
)
from pipeline_v2.render_v3 import cover_map, pip_geometry, plan_burned_text  # noqa: E402
from pipeline_v2.template_v3 import (  # noqa: E402
    DEFAULT_TEMPLATE_VERSION, TEMPLATE_V3, TEMPLATE_VERSIONS, get_template, hex_to_ass,
)
from pipeline_v2.transcribe import WordToken as W  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_media import OUT, sample_source  # noqa: E402

SAMPLE = OUT / "v3_sample" / "sample_v3_novaplays.mp4"
FONT = "/usr/share/fonts/truetype/sand-box/google/Anton/Anton-Regular.ttf"


class TestTemplateRegistry(unittest.TestCase):
    def test_both_versions_selectable_and_v2_stays_default(self):
        self.assertIn("v2_hook_top_cam", TEMPLATE_VERSIONS)
        self.assertIn("v3_example_look", TEMPLATE_VERSIONS)
        self.assertEqual(DEFAULT_TEMPLATE_VERSION, "v2_hook_top_cam")
        self.assertIs(get_template("v3_example_look"), TEMPLATE_V3)
        self.assertEqual(get_template("v2_hook_top_cam").output_width, 2160)
        with self.assertRaises(KeyError):
            get_template("v9")

    def test_spec_values(self):
        t = TEMPLATE_V3
        self.assertEqual(t.hook.fill_hex.upper(), "#ECFC04")
        self.assertEqual(t.captions.key_hex.upper(), "#07DEF4")
        self.assertEqual(t.censor.fill_hex.upper(), "#8A734C")
        self.assertAlmostEqual(t.censor.opacity, 0.70)
        self.assertEqual(t.censor.feather_px, 16)
        self.assertEqual(t.grade.denoise, "hqdn3d=0.4:0.4:1:1")
        self.assertAlmostEqual(t.grade.sharpen_strength, 0.5)
        self.assertEqual((t.encode.width, t.encode.height), (1080, 1920))
        self.assertEqual(t.content_policy.name, "stream_and_chat_only")

    def test_hex_to_ass(self):
        self.assertEqual(hex_to_ass("#ECFC04"), "&H0004FCEC")
        self.assertEqual(hex_to_ass("#07DEF4"), "&H00F4DE07")


class TestCaptions(unittest.TestCase):
    def test_profanity_masked_like_reference(self):
        self.assertEqual(mask_profanity("fuck"), "F*CK")
        self.assertEqual(mask_profanity("shit!"), "SH*T!")
        self.assertEqual(mask_profanity("dumbass"), "DUMB*SS")
        self.assertEqual(mask_profanity("assassin"), "ASSASSIN")
        self.assertEqual(mask_profanity("Class"), "CLASS")

    def test_phrases_caps_short_with_one_key_word(self):
        ws = [W("oh", 0.0, 0.2), W("my", 0.2, 0.4), W("god", 0.4, 0.7), W("bro", 1.5, 1.7), W("look", 1.7, 1.9),
              W("at", 1.9, 2.0), W("this", 2.0, 2.2)]
        ph = build_phrases(ws, TEMPLATE_V3.captions)
        self.assertEqual([p.text for p in ph], ["OH MY GOD", "BRO LOOK AT", "THIS"])
        for p in ph:
            self.assertEqual(p.text, p.text.upper())
            self.assertLessEqual(len(p.words), TEMPLATE_V3.captions.max_words)
            self.assertIsNotNone(p.key_index)
        self.assertEqual(ph[0].words[ph[0].key_index], "GOD")

    def test_one_v_one_and_dangling_dash(self):
        ws = [W("like", 0, 0.2), W("one", 0.2, 0.4), W("v", 0.4, 0.5), W("one", 0.5, 0.7), W("what", 3, 3.3),
              W("the", 3.3, 3.5), W("-", 3.5, 4.0)]
        texts = [p.text for p in build_phrases(ws, TEMPLATE_V3.captions)]
        self.assertEqual(texts, ["LIKE 1V1", "WHAT THE-"])

    def test_placement_avoids_burned_text_and_skip_policy(self):
        st = TEMPLATE_V3.captions
        p = Phrase(("NO", "WAY"), 1, 1.0, 2.0)
        primary_y = int(1920 * st.center_y_frac)
        blocker = TextBox(100, primary_y - 60, 880, 120)
        placed = place_phrases([p], st, 1080, 1920, lambda a, b: [blocker])
        self.assertIsNotNone(placed[0].center_y)
        self.assertNotEqual(placed[0].center_y, primary_y)
        from dataclasses import replace
        skip = place_phrases([p], replace(st, burned_caption_policy="skip_if_burned"), 1080, 1920, lambda a, b: [blocker])
        self.assertIsNone(skip[0].center_y)

    def test_ass_has_hook_overlay_and_example_caption_style(self):
        out = ROOT / "tests" / "outputs" / "v3_test.ass"
        st = TEMPLATE_V3.captions
        placed = place_phrases([Phrase(("OH", "MY", "GOD"), 2, 1.0, 2.0)], st, 1080, 1920, lambda a, b: [])
        build_v3_ass(out, 1080, 1920, "this GTA 6 moment got Nova Plays", [(0.0, 10.0)], placed, TEMPLATE_V3.hook, st)
        txt = out.read_text()
        self.assertIn("Style: Hook,Anton,", txt)
        self.assertIn("&H0004FCEC", txt)                        # yellow hook
        self.assertIn("this GTA 6 moment got", txt)
        self.assertIn("Nova Plays", txt)
        react = [l for l in txt.splitlines() if l.startswith("Style: React")][0].split(",")
        self.assertEqual(react[15], "1")                       # BorderStyle 1 = outline, no box
        self.assertGreaterEqual(int(react[16]), 8)             # thick stroke
        self.assertGreaterEqual(int(react[17]), 1)             # slight shadow
        self.assertIn("{\\c&H00F4DE07}GOD", txt)               # cyan key word
        self.assertIn(f"\\pos(540,{int(1920 * st.center_y_frac)})", txt)  # lower third
        self.assertNotIn("Pill", [l.split(",")[3] for l in txt.splitlines() if l.startswith("Dialogue")])


class TestBurnedText(unittest.TestCase):
    def _stroked(self, text: str) -> np.ndarray:
        im = Image.new("RGB", (1080, 400), (70, 120, 170))
        f = ImageFont.truetype(FONT, 64)
        ImageDraw.Draw(im).text((120, 160), text, font=f, fill=(255, 40, 200), stroke_width=6, stroke_fill=(0, 0, 0))
        return np.asarray(im)

    def test_detects_stroked_caption_not_plain_scene(self):
        bands = detect_text_bands(self._stroked("WELL, WHY WE CAN'T?"))
        self.assertEqual(len(bands), 1)
        self.assertTrue(140 <= bands[0].y <= 200)
        grad = np.tile(np.linspace(0, 255, 1080, dtype=np.uint8)[None, :, None], (400, 1, 3))
        self.assertEqual(detect_text_bands(grad), [])

    def test_plan_keeps_credit_removes_clipped_and_doubling(self):
        plate = Rect(0, 810, 1080, 1110)
        cm = cover_map(plate, 1080, 1920)
        credit = TextBox(340, 1050, 400, 28)
        wide = TextBox(120, 568, 834, 63)      # clipped by the cover crop
        narrow = TextBox(380, 568, 320, 60)    # fits, but during our caption
        samples = [BurnedSample(t / 4, (credit,) + ((wide,) if t < 4 else (narrow,) if t < 8 else ())) for t in range(40)]
        segs, visible = plan_burned_text(samples, cm, TextBox(40, 60, 1000, 380), 0.25, phrase_windows=[(1.0, 2.0)])
        reasons = " | ".join(s.reason for s in segs)
        self.assertIn("cut off by the full-bleed crop", reasons)
        self.assertIn("no doubling", reasons)
        self.assertTrue(all(abs(o.y - cm.to_out(credit).y) < 3 for _, o in visible))


class TestCensor(unittest.TestCase):
    st = TEMPLATE_V3.censor

    def test_overlay_png_color_opacity_feather(self):
        p = censor_overlay_png(ROOT / "tests" / "outputs" / "v3_censor.png", 400, 300, (100, 100, 200, 100), self.st)
        a = np.asarray(Image.open(p))
        self.assertEqual(tuple(a[150, 200, :3]), (0x8A, 0x73, 0x4C))
        self.assertAlmostEqual(a[150, 200, 3] / 255, 0.70, delta=0.02)
        self.assertEqual(a[10, 10, 3], 0)
        edge = a[150, 96:106, 3]
        self.assertTrue(0 < edge.min() < edge.max() < 180)    # soft edge, not a hard cut

    def _frames(self, n, cut_at=None):
        out = []
        for i in range(n):
            c = (40, 90, 160) if cut_at is None or i < cut_at else (200, 200, 60)
            out.append(np.full((360, 200, 3), c, dtype=np.uint8))
        return out

    def test_explicit_hits_give_one_stable_generous_box_within_shot(self):
        frames = self._frames(16, cut_at=10)
        times = [i * 0.25 for i in range(16)]
        boxes = {3: (80, 150, 30, 30), 4: (84, 152, 30, 30), 5: (88, 156, 30, 30)}

        def det(f, _i=iter(range(16))):
            i = next(_i)
            return [BodyDetection("BUTTOCKS_EXPOSED", 0.8, boxes[i])] if i in boxes else []

        plan = plan_censor(frames, times, self.st, detector=det, duration_s=4.0)
        self.assertEqual(len(plan.segments), 1)
        seg = plan.segments[0]
        x, y, w, h = seg.box
        self.assertLessEqual(x, 80); self.assertGreaterEqual(x + w, 118)
        self.assertGreaterEqual(w, int(200 * self.st.min_w_frac))
        self.assertLess(seg.start, 0.75); self.assertGreater(seg.end, 1.5)
        self.assertLessEqual(seg.end, 2.5 + 1e-6)              # never crosses the cut at t=2.5

    def test_low_confidence_flags_and_skin_alone_never_censors(self):
        warm = np.full((360, 200, 3), (205, 150, 110), dtype=np.uint8)   # skin-coloured wall
        lvl, _, _ = judge_frame(warm, [], self.st)
        self.assertEqual(lvl, "clear")
        lvl, _, why = judge_frame(warm, [BodyDetection("ARMPITS_EXPOSED", 0.5, (50, 50, 40, 40))], self.st)
        self.assertEqual(lvl, "flag"); self.assertIn("skin", why)
        lvl, _, _ = judge_frame(warm, [BodyDetection("FEMALE_BREAST_EXPOSED", 0.3, (50, 50, 40, 40))], self.st)
        self.assertEqual(lvl, "flag")
        lvl, _, _ = judge_frame(warm, [BodyDetection("FEMALE_BREAST_EXPOSED", 0.7, (50, 50, 40, 40))], self.st)
        self.assertEqual(lvl, "censor")

    def test_real_detector_leaves_clothed_gameplay_alone(self):
        """Uses the NudeNet model when installed; otherwise checks the same decision on a drawn sample frame."""
        from pipeline_v2.censor import nudenet_detect
        frame_path = ROOT / "samples" / "media" / "layout_top_cam_split_sample.png"
        rgb = np.asarray(Image.open(frame_path).convert("RGB"))[706:, :, :]
        if NUDENET_MODEL.exists():
            detections = nudenet_detect(rgb)
        else:
            detections = []  # model not redistributed; the drawn sample gameplay has no people
        lvl, _, _ = judge_frame(rgb, detections, self.st)
        self.assertNotEqual(lvl, "censor")


class TestGeometryAndGrade(unittest.TestCase):
    def test_full_bleed_cover_and_small_16x9_pip(self):
        cm = cover_map(Rect(0, 810, 1080, 1110), 1080, 1920)
        self.assertGreaterEqual(cm.scaled_w, 1080); self.assertGreaterEqual(cm.scaled_h, 1920)
        x, y, w, h, b = pip_geometry(TEMPLATE_V3, 1080, 1920)
        iw, ih = w - 2 * b, h - 2 * b
        self.assertAlmostEqual(iw / 1080, TEMPLATE_V3.pip.width_frac, delta=0.01)
        self.assertAlmostEqual(iw / ih, 16 / 9, delta=0.03)
        self.assertTrue(1 <= b <= 4)

    def test_grade_chain_parts(self):
        c = grade_chain(GradeParams(0.64, 4800), TEMPLATE_V3.grade)
        for part in ("eq=saturation=0.640", "colortemperature=temperature=4800", "huesaturation=", "curves="):
            self.assertIn(part, c)
        self.assertNotIn("lut3d", c)


class TestV3Sample(unittest.TestCase):
    """Legacy v3 template rendered on the generated fictional sample clip (sample data)."""

    @classmethod
    def setUpClass(cls):
        from dataclasses import asdict
        from pipeline_v2.render_v3 import render_v3, write_report
        SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        detector = None
        if not NUDENET_MODEL.exists():
            detector = lambda frame: []  # noqa: E731 - model not redistributed; sample media is drawn
        report = render_v3(sample_source(), SAMPLE, allow_legacy_template=True, detector=detector)
        write_report(report, SAMPLE.with_suffix(".json"))

    def test_sample_specs_and_metrics(self):
        pr = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(SAMPLE)], capture_output=True, text=True).stdout)
        v = [s for s in pr["streams"] if s["codec_type"] == "video"][0]
        self.assertEqual((v["width"], v["height"]), (1080, 1920))
        self.assertEqual(v["avg_frame_rate"], "30/1")          # source is 30 fps
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(SAMPLE), "-af", "ebur128", "-f", "null", "-"],
                           capture_output=True, text=True)
        import re
        lufs = float(re.findall(r"I:\s+(-?[0-9.]+) LUFS", r.stderr)[-1])
        self.assertAlmostEqual(lufs, -14.0, delta=1.0)
        rep = json.loads(SAMPLE.with_suffix(".json").read_text())
        self.assertEqual(rep["content_policy"]["name"], "stream_and_chat_only")
        self.assertTrue(rep["grade"]["chosen"]["in_band"])


if __name__ == "__main__":
    unittest.main()
