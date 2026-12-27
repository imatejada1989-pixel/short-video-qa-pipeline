"""caption_guard: hard constraint tests (no clip/sequence numbers, no file references).

- pattern unit tests, including tricky forms
- every generated caption for every account is clean and has the viral shape
- lint: any code that builds or sends a HighLevel create-post / edit-post must use caption_guard
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "pipeline_v2"))

import caption_guard as g  # noqa: E402
from pipeline_v2.accounts import ACCOUNT_ORDER  # noqa: E402
from pipeline_v2.captions import generate_all_captions  # noqa: E402
from pipeline_v2 import viral  # noqa: E402

REQUIRED_USER_REGEX = re.compile(r"clip\s*#?\d+|#\d+\b|\(\s*#?\d+\s*\)", re.I)

MUST_FLAG = [
    "Clip #146", "#146", "(146)", "(#146)", "clip146", "Clip 146", "Ep 12", "Episode 4", "Part 3",
    "00h27m39s", "novaplays-146-00h27m39s-0206.mp4", "a.mp4", "TOP3 #1", "Top 3", "No. 2", "Number 1 on the top 3.",
    "$file:/tmp/x.txt", "/workspace/gta_crosspromo/x", "Nova Plays — Clip #146 | GTA 6 🔥",
    "https://files.leadconnectorhq.com/file/0123456789abcdef01234567/x",
]
MUST_PASS = [
    "#GTA6", "#PS5", "#GTA6Clips #GTAVI #Shorts #fyp", "GTA 6", "Nova Plays | GTA 6 🔥", "1v1", "#NovaPlays #ViceCity #Leonida",
    "Rate it out of ten 👇", "Comment your rating 1-10 👇", "Credit: @novaplays on Twitch 🎮",
]

# A generated-style caption sweep covers every streamer we have ever posted plus unknown names.
CLIP_STEMS = [
    "novaplays-146-00h27m39s-0206.mp4", "novaplays-clip146-gta6.mp4", "pixelpilot-068-00h28m18s-0206.mp4",
    "flashfern-top3-01.mp4", "quietquest-top3-02.mp4", "riverarcade-018-00h10m00s-0206.mp4", "turbofinch-012-00h01m02s-0206.mp4",
    "sunnyloop-033-00h03m04s-0206.mp4", "unknownguy-007-00h00m09s-0206.mp4", "coppercomet-split-02.mp4",
]


class TestGuardPatterns(unittest.TestCase):
    def test_must_flag(self) -> None:
        for s in MUST_FLAG:
            self.assertTrue(g.find_violations(s), f"guard failed to flag {s!r}")

    def test_must_pass_real_hashtags_and_gta6(self) -> None:
        for s in MUST_PASS:
            self.assertEqual(g.find_violations(s), [], f"false positive on {s!r}")

    def test_user_regex_is_part_of_the_guard(self) -> None:
        for s in ("Clip #146", "clip 9", "#146", "(146)", "( #7 )"):
            self.assertTrue(REQUIRED_USER_REGEX.search(s))
            self.assertTrue(any(v["rule"] == "user_pattern" for v in g.find_violations(s)))

    def test_strip_numbers_examples(self) -> None:
        self.assertEqual(g.strip_numbers("Nova Plays — Clip #146 | GTA 6 🔥"), "Nova Plays | GTA 6 🔥")
        self.assertEqual(g.strip_numbers("Nova Plays in Leonida (Clip #146) 🔁 | GTA 6"), "Nova Plays in Leonida 🔁 | GTA 6")
        self.assertEqual(g.strip_numbers("#GTA6 #PS5"), "#GTA6 #PS5")
        for s in MUST_FLAG:
            if "leadconnector" in s or "$file" in s or "workspace" in s:
                continue
            self.assertEqual([v for v in g.find_violations(g.strip_numbers(f"Nova Plays {s} | GTA 6 🔥")) if v["rule"] != "ranking"], [], s)


class TestStreamTimestamps(unittest.TestCase):
    """Pre-publish rule (Ymairis): no stream timestamps in any post text."""

    def test_timestamp_forms_are_flagged_and_stripped(self) -> None:
        for t in ("VOD mark: 0:25:01.", "Filed at the 2:31:01 mark.", "Clipped at 0:47:45 in the VOD.",
                  "stream timestamp 1:02:03", "Nova at 0:25 in the stream"):
            self.assertTrue(g.find_violations(t), t)
            self.assertEqual(g.find_violations(g.strip_numbers(t)), [], t)

    def test_clean_text_with_colons_is_not_flagged(self) -> None:
        for t in ("Nova Plays: wait for it", "Vice City 2:1 odds", "#GTA6 #Shorts", "GTA 6 trailer: Lucia"):
            self.assertEqual(g.find_violations(t), [], t)

    def test_generated_captions_never_carry_timestamps(self) -> None:
        for acc in viral.PLATFORM:
            for i in range(30):
                b = viral.build(acc, name="Nova Plays", credit_line="Credit: @novaplays on Twitch", seed_key=f"ts{i}")
                self.assertEqual(g.find_violations(b["summary"]), [])

    def test_auto_scene_from_file_name_kinds(self) -> None:
        b = viral.build("@sample_shorts_yt", name=None, credit_line=None, seed_key="x", media_name="clip3-lucia-warehouse.mp4")
        self.assertIn("Lucia", b["summary"].split("\n")[0])
        self.assertLessEqual(len(b["title"]), g.YT_TITLE_MAX)
        self.assertEqual(g.find_violations(b["summary"]) + g.find_violations(b["title"]), [])


class TestGuardBlocks(unittest.TestCase):
    def setUp(self) -> None:
        self._orig = g.BLOCKED_PATH
        self._tmp = tempfile.TemporaryDirectory()
        g.BLOCKED_PATH = Path(self._tmp.name) / "blocked_captions.json"

    def tearDown(self) -> None:
        g.BLOCKED_PATH = self._orig
        self._tmp.cleanup()

    def test_edit_post_body_blocked_and_flagged_never_written(self) -> None:
        out = Path(self._tmp.name) / "payload.json"
        bad = {"path": {"id": "abc"}, "body": {"summary": "Nova Plays\nClip #146\n\n#GTA6", "status": "scheduled"}}
        with self.assertRaises(g.CaptionBlocked):
            g.write_guarded_payload(out, bad, post_id="abc", account="@sample_shorts_yt")
        self.assertFalse(out.exists(), "blocked payload must never be written")
        flagged = json.loads(g.BLOCKED_PATH.read_text())
        self.assertEqual(flagged[0]["post_id"], "abc")

    def test_every_text_field_is_checked(self) -> None:
        base = {"summary": "Nova Plays hook\nWhat happens next? 👇\n\n#GTA6 #Shorts #PS5"}
        for field, body in {
            "title": {**base, "youtubePostDetails": {"title": "Nova Plays Clip #146 | GTA 6"}},
            "photoTitle": {**base, "tiktokPostDetails": {"photoTitle": "novaplays.mp4"}},
            "followUp": {**base, "followUpComment": "Part 3 is up"},
            "empty": {"summary": "   "},
        }.items():
            with self.assertRaises(g.CaptionBlocked, msg=field):
                g.guard_post_body(body, post_id=field)

    def test_clean_body_is_written(self) -> None:
        out = Path(self._tmp.name) / "ok.json"
        ok = {"path": {"id": "ok"}, "body": {"summary": "Nova Plays lost it 😳\nWhat happens next? 👇\n\n#GTA6 #Shorts #PS5"}}
        g.write_guarded_payload(out, ok, post_id="ok")
        self.assertTrue(out.exists())

    def test_hl_call_guard_only_for_post_writes(self) -> None:
        g.guard_hl_call("get-posts", {"body": {"type": "all"}})
        with self.assertRaises(g.CaptionBlocked):
            g.guard_hl_call("create-post", {"body": {"summary": "Clip #1 #GTA6"}})


class TestGeneratedCaptions(unittest.TestCase):
    def test_all_generated_captions_clean_and_viral_shaped(self) -> None:
        for stem in CLIP_STEMS:
            for acc, cap in generate_all_captions(stem).items():
                plat = viral.PLATFORM[acc]
                self.assertEqual(g.find_violations(cap.summary), [], f"{stem} {acc} summary")
                self.assertEqual(g.find_violations(cap.youtube_title), [], f"{stem} {acc} title")
                self.assertFalse(REQUIRED_USER_REGEX.search(cap.summary), f"{stem} {acc}")
                self.assertEqual(g.shape_problems(plat, cap.summary, cap.youtube_title), [], f"{stem} {acc}")
                lo, hi = g.HASHTAG_CAPS[plat]
                self.assertTrue(lo <= len(cap.hashtags) <= hi, f"{stem} {acc} tags={len(cap.hashtags)}")
                self.assertTrue(cap.summary.splitlines()[0].strip(), "hook line exists")
                self.assertIn("Credit:", cap.summary)
                if plat == "youtube":
                    self.assertLessEqual(len(cap.youtube_title), 69)
                    self.assertTrue(cap.youtube_title.endswith("| GTA 6"))

    def test_scene_specific_lines_for_clip_with_real_transcript(self) -> None:
        caps = generate_all_captions("novaplays-146-00h27m39s-0206.mp4")
        self.assertIn("1v1", caps["@sample_shorts_yt"].youtube_title)
        self.assertIn("what the-", caps["@sample_shorts_yt"].summary)

    def test_tags_vary_per_account(self) -> None:
        caps = generate_all_captions("novaplays-146-00h27m39s-0206.mp4")
        sets = {a: tuple(c.hashtags) for a, c in caps.items()}
        self.assertEqual(len(set(sets.values())), len(ACCOUNT_ORDER))

    def test_pools_have_no_digits_or_banned_text(self) -> None:
        pools = [viral.HOOKS, viral.HOOKS_NAMELESS, viral.ENGAGE, viral.ENGAGE_NAMELESS]
        for pool in pools:
            for acc, items in pool.items():
                for item in items:
                    self.assertFalse(re.search(r"\d", item.replace("GTA 6", "")), f"digit in template {item!r}")
        for pool in (viral.YT_TITLES, viral.YT_TITLES_NAMELESS):
            for acc, items in pool.items():
                for item in items:
                    self.assertEqual(g.find_violations(item), [], item)
                    self.assertFalse(re.search(r"\d", item.replace("GTA 6", "")), item)


class TestEveryPostCallUsesTheGuard(unittest.TestCase):
    """Lint: no code may build or send a HighLevel create-post / edit-post without caption_guard."""

    CALL_MARKERS = re.compile(r"create-post|edit-post|create_post|edit_post|social-media-posting/\{?[A-Za-z]*\}?/posts")
    SCAN_ROOTS = [PROJECT]
    SKIP = {"caption_guard.py"}

    def _py_files(self):
        for root in self.SCAN_ROOTS:
            if not root.exists():
                continue
            for p in root.rglob("*.py"):
                if "__pycache__" in p.parts or "tests" in p.parts or p.name in self.SKIP:
                    continue
                yield p

    def test_files_that_mention_post_calls_import_the_guard(self) -> None:
        offenders = []
        for p in self._py_files():
            src = p.read_text(errors="ignore")
            code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
            code = re.sub(r'"""[\s\S]*?"""', "", code)
            if self.CALL_MARKERS.search(code) and "caption_guard" not in src:
                offenders.append(str(p))
        self.assertEqual(offenders, [], f"post-call code without caption_guard: {offenders}")

    def test_payload_files_only_written_through_write_guarded_payload(self) -> None:
        offenders = []
        pat = re.compile(r"(json\.dump\([^)]*open\([^)]*payload|write_text\([^)]*\)[^\n]*payload)", re.I)
        for p in self._py_files():
            for i, ln in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                is_write = re.search(r"json\.dump|write_text|open\([^)]*['\"][wa]b?\+?['\"]", ln)
                if ("swap_payloads" in ln or "edit_payloads" in ln or "post_payloads" in ln) and is_write \
                        and "write_guarded_payload" not in ln:
                    offenders.append(f"{p}:{i}")
        self.assertEqual(offenders, [], offenders)

    def test_read_only_marked_files_never_write_payloads_or_call_post_apis(self) -> None:
        marker = "# caption_guard: read-only"
        for p in self._py_files():
            src = p.read_text(errors="ignore")
            if marker not in src:
                continue
            for ln in src.splitlines():
                if "payload" in ln:
                    self.assertFalse(re.search(r"json\.dump|write_text|open\([^)]*['\"][wa]", ln), f"{p}: {ln}")
                self.assertNotIn("execute_operation(", ln, f"{p}: {ln}")

    def test_guarded_modules_actually_call_it(self) -> None:
        # Modules in this repository that finalize caption text must call the guard.
        for rel in ("pipeline_v2/captions.py", "pipeline_v2/viral.py", "hooks/comment_builder.py"):
            p = PROJECT / rel
            self.assertTrue(p.exists(), rel)
            src = p.read_text()
            self.assertTrue("guard_text(" in src or "caption_guard" in src, rel)

    def test_no_stored_payload_file_breaks_the_constraint(self) -> None:
        bad = []
        for d in ("caption_fixes/swap_payloads", "caption_fixes/clipnum_payloads"):
            for f in (PROJECT / d).glob("*.json") if (PROJECT / d).exists() else []:
                params = json.loads(f.read_text())
                fields = g.text_fields_of_body(params.get("body", params))
                if any(g.find_violations(v) for v in fields.values() if v):
                    bad.append(str(f))
        # swap_payloads hold older IG captions that were swapped before this rule; only the new
        # clipnum_payloads directory is required to be clean.
        self.assertEqual([b for b in bad if "clipnum_payloads" in b], [])


if __name__ == "__main__":
    unittest.main()
