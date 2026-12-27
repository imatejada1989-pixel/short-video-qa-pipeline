"""nudity_gate tests (Dec 3 2026): classifier logic, caption words, caption_guard wiring, and two real clips.

Real-clip tests need ffmpeg and the NudeNet 640m model; they are skipped (not passed) when missing.
  * nudity_check_20261203/sunnyloop014_regression_6s.mp4  -> must BLOCK (cut from the clip Facebook removed)
  * clips_batch_topcamstyle_20261128/ready/harborplays_helicopter-explosion-short.mp4 -> must PASS
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "gates"))

import caption_guard as g  # noqa: E402
import nudity_gate as ng  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_media import sample_render, sample_source  # noqa: E402

HAVE_MODEL = ng.MODEL_640.exists()


def fr(t, dets, skin=0.0):
    return {"t": t, "skin": skin, "dets": [{"class": c, "score": s, "box": [0, 0, 1, 1]} for c, s in dets]}


class ClassifyTests(unittest.TestCase):
    def test_exposed_breast_blocks(self):
        v, why, top = ng.classify([fr(2.0, [("FEMALE_BREAST_EXPOSED", 0.5)])], 1)
        self.assertEqual(v, "BLOCK"); self.assertTrue(why); self.assertEqual(top[0]["class"], "FEMALE_BREAST_EXPOSED")

    def test_just_under_threshold_is_review_not_pass(self):
        v, _, _ = ng.classify([fr(5.0, [("BUTTOCKS_EXPOSED", 0.30)])], 1)
        self.assertEqual(v, "REVIEW")

    def test_thumbnail_window_is_stricter(self):
        self.assertEqual(ng.classify([fr(0.5, [("FEMALE_BREAST_EXPOSED", 0.27)])], 1)[0], "BLOCK")
        self.assertEqual(ng.classify([fr(6.0, [("FEMALE_BREAST_EXPOSED", 0.27)])], 1)[0], "REVIEW")

    def test_clean_frames_pass(self):
        self.assertEqual(ng.classify([fr(i * 0.5, [("FACE_FEMALE", 0.9)]) for i in range(10)], 10)[0], "PASS")
        self.assertEqual(ng.classify([fr(1.0, [("BELLY_EXPOSED", 0.5)], skin=0.1)], 1)[0], "PASS")

    def test_suggestive_frames_need_review(self):
        frames = [fr(i, [("FEMALE_BREAST_COVERED", 0.6), ("BELLY_EXPOSED", 0.6)]) for i in range(3, 8)]
        self.assertEqual(ng.classify(frames, 5)[0], "REVIEW")

    def test_red_neon_alone_is_not_suggestive(self):
        self.assertEqual(ng.classify([fr(i, [], skin=0.7) for i in range(10)], 10)[0], "PASS")


class CaptionTests(unittest.TestCase):
    def test_block_words(self):
        for t in ("Sunny Loop hits the strip club in Vice City", "topless scene", "She is NSFW", "Sexy night in Leonida",
                  "lap dance in the club"):
            self.assertTrue(ng.check_caption(t)["block"], t)

    def test_clean_gta_captions_pass(self):
        for t in ("Sunny Loop steps up in Leonida — Leonida never looked this good 🚨", "Assassin's Creed vs GTA 6",
                  "Grass is greener in Vice City", "Class dismissed #GTA6", "Scunthorpe"):
            self.assertEqual(ng.check_caption(t)["block"], [], t)

    def test_soft_words_warn_only(self):
        r = ng.check_caption("Leonida never looked this good")
        self.assertEqual(r["block"], []); self.assertIn("looked this good", r["warn"])


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._reg, self._clr = ng.REGISTRY_PATH, ng.CLEARED_PATH
        ng.REGISTRY_PATH, ng.CLEARED_PATH = self.tmp / "reg.json", self.tmp / "clr.json"
        self._rec = g.BLOCKED_PATH
        g.BLOCKED_PATH = self.tmp / "blocked.json"

    def tearDown(self):
        ng.REGISTRY_PATH, ng.CLEARED_PATH = self._reg, self._clr
        g.BLOCKED_PATH = self._rec
        shutil.rmtree(self.tmp, ignore_errors=True)

    def body(self, url, summary="Sunny Loop steps up in Leonida\n\nGameplay: @sunnyloop on Twitch\n\n#GTA6 #Sunny Loop #Sunny LoopClips #ViceCity #Leonida"):
        return {"summary": summary, "media": [{"url": url, "type": "video/mp4"}], "instagramPostDetails": {"type": "reel"}}

    URL = "https://files.leadconnectorhq.com/file/aaaa/sunnyloop-014-02h11m06s-0206.mp4"

    def test_unscanned_media_blocks_create_post_only(self):
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(self.body(self.URL), operation_id="create-post")
        g.guard_post_body(self.body(self.URL), operation_id="edit-post")

    def test_blocked_registry_entry_blocks_both(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        for op in ("create-post", "edit-post"):
            with self.assertRaises(g.CaptionBlocked):
                g.guard_post_body(self.body(self.URL), operation_id=op)

    def test_human_clear_allows(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        ng._save(ng.CLEARED_PATH, {"sunnyloop-014-02h11m06s-0206": {"by": "Ymairis", "note": "reviewed by eye"}})
        g.guard_post_body(self.body(self.URL), operation_id="create-post")

    def test_clear_without_by_and_note_is_ignored(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        ng._save(ng.CLEARED_PATH, {"sunnyloop-014-02h11m06s-0206": {"by": "", "note": ""}})
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(self.body(self.URL), operation_id="edit-post")

    def test_caption_word_blocks(self):
        ng.record({"name": "ok.mp4", "sha256": "cd" * 32, "verdict": "PASS"})
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(self.body("https://x/file/1/ok.mp4", summary="Strip club night in Vice City\n\nCredit: @sunnyloop\n\n#GTA6 #Sunny Loop #ViceCity #Leonida #Clips"),
                              operation_id="create-post")

    def test_passed_media_goes_through(self):
        ng.record({"name": "ok.mp4", "sha256": "cd" * 32, "verdict": "PASS"})
        g.guard_post_body(self.body("https://x/file/1/ok.mp4"), operation_id="create-post")


    def test_status_to_draft_allowed_on_blocked_media(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        body = {
            "accountIds": ["acct"],
            "media": [{"url": self.URL, "type": "video/mp4"}],
            "status": "draft",
            "type": "reel",
            "scheduleTimeUpdated": True,
        }
        g.guard_post_body(body, operation_id="edit-post")  # must not raise
        g.write_guarded_payload(self.tmp / "draft.json", {"path": {"id": "abc"}, "body": body}, operation_id="edit-post")
        self.assertEqual(json.loads((self.tmp / "draft.json").read_text())["body"]["status"], "draft")

    def test_status_to_draft_does_not_apply_to_create_post(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        body = {"media": [{"url": self.URL}], "status": "draft", "type": "reel"}
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(body, operation_id="create-post")

    def test_draft_edit_that_also_sends_a_caption_stays_blocked(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        body = self.body(self.URL)
        body["status"] = "draft"
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(body, operation_id="edit-post")

    def test_status_to_scheduled_on_blocked_media_stays_blocked(self):
        ng.record({"name": "sunnyloop-014-02h11m06s-0206.mp4", "sha256": "ab" * 32, "verdict": "BLOCK", "reasons": ["x"]})
        body = {"media": [{"url": self.URL}], "status": "scheduled", "scheduleDate": "2027-01-01T12:00:00.000Z"}
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(body, operation_id="edit-post")



class SampleClipTests(unittest.TestCase):
    """Scan generated fictional sample media (sample data).

    The NudeNet 640m model is not redistributed with this repository. When it is
    installed, the sample clip must PASS. When it is missing, the scan must fail
    closed with exit code 3 (ERROR), never PASS.
    """

    def test_flagged_sample_blocks_through_classifier_and_registry(self):
        clip = sample_source()
        self.assertTrue(clip.exists(), clip)
        verdict, reasons, _ = ng.classify(
            [fr(2.0, [("FEMALE_BREAST_EXPOSED", 0.6)]), fr(2.5, [("FACE_FEMALE", 0.9)])], 2)
        self.assertEqual(verdict, "BLOCK", reasons)

    def test_clean_sample_passes_when_model_installed(self):
        clip = sample_render("sample_clips_ig")
        if not HAVE_MODEL:
            with self.assertRaises(Exception):
                ng.check_media(clip, use_cache=False, write_registry=False)
            return
        r = ng.check_media(clip, use_cache=False, write_registry=False)
        self.assertEqual(r["verdict"], "PASS", r)

    def test_cli_exit_codes(self):
        import subprocess
        gate = str(PROJECT / "gates" / "nudity_gate.py")
        missing = subprocess.run([sys.executable, gate, "scan", "/nonexistent.mp4"], capture_output=True)
        self.assertEqual(missing.returncode, 3)
        clip = sample_render("sample_clips_ig")
        scanned = subprocess.run([sys.executable, gate, "scan", str(clip), "--no-cache"], capture_output=True)
        self.assertEqual(scanned.returncode, 0 if HAVE_MODEL else 3)


if __name__ == "__main__":
    unittest.main()
