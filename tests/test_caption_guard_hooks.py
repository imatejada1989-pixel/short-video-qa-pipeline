"""GTA 6 hashtag focus and unique-comment checks (Ymairis, Nov 29 2026 12:37 AM ET).

These tests cover the opt-in caption_guard helpers used by the hooks plan.
They do not change guard_post_body, so in-flight caption edits keep passing.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import caption_guard as g  # noqa: E402

HOOKS_PLAN = PROJECT / "samples" / "sample_hooks_plan.json"

MUST_FLAG_TAGS = ["#gaming", "#gamer", "#ps5", "#PS5", "#fyp", "#shorts", "#reels", "#GTA", "#TwitchClips", "#RockstarGames"]
MUST_PASS_TAGS = ["#GTA6", "#GTAVI", "#GrandTheftAuto6", "#GTA6Clips", "#GTA6Gameplay", "#ViceCity", "#Leonida", "#GTA6Vault", "#GTA6Shorts", "#GTA6Reels"]


class TestGta6HashtagFocus(unittest.TestCase):
    def test_generic_tags_are_flagged(self) -> None:
        for tag in MUST_FLAG_TAGS:
            self.assertFalse(g.is_gta6_focused_hashtag(tag), tag)
        self.assertEqual(
            g.hashtag_focus_problems("#GTA6 #gaming #ps5 #ViceCity"),
            ["#gaming", "#ps5"],
        )

    def test_gta6_tags_pass(self) -> None:
        for tag in MUST_PASS_TAGS:
            self.assertTrue(g.is_gta6_focused_hashtag(tag), tag)
        self.assertEqual(g.hashtag_focus_problems(" ".join(MUST_PASS_TAGS)), [])

    def test_existing_number_guard_still_allows_legacy_ps5(self) -> None:
        # find_violations must keep allowing #PS5 so the caption job is not blocked.
        self.assertEqual(g.find_violations("#GTA6 #PS5"), [])


class TestCommentUniqueness(unittest.TestCase):
    def test_exact_duplicate_is_flagged(self) -> None:
        problems = g.comment_uniqueness_problems([
            ("a", "Harbor Plays hits the zombie range countdown and the targets rush in."),
            ("b", "Harbor Plays hits the zombie range countdown and the targets rush in."),
        ])
        self.assertTrue(any(p["kind"] == "exact" and p["id"] == "b" for p in problems), problems)

    def test_near_duplicate_is_flagged(self) -> None:
        problems = g.comment_uniqueness_problems([
            ("a", "Harbor Plays hits the zombie range countdown and the targets rush in fast."),
            ("b", "Harbor Plays hits the zombie range countdown and the targets rush in quickly."),
        ])
        self.assertTrue(any(p["kind"] == "near" and p["id"] == "b" for p in problems), problems)

    def test_distinct_clip_comments_pass(self) -> None:
        problems = g.comment_uniqueness_problems([
            ("a", "Harbor Plays counts three, two, one and the zombie range rushes him. First try?"),
            ("b", "The chopper blows up right in Harbor Plays's face after chat told him to push it back."),
            ("c", "Turbo Finch's Leonida run ends with him talking his way through a tight alley."),
        ])
        self.assertEqual(problems, [])

    def test_empty_comment_is_flagged(self) -> None:
        problems = g.comment_uniqueness_problems([("a", "   ")])
        self.assertTrue(any(p["kind"] == "empty" for p in problems))


class TestNumberedLinesAndFileTokens(unittest.TestCase):
    def test_numbered_lines_are_flagged(self) -> None:
        self.assertTrue(g.numbered_line_problems("1. Wait for Harbor Plays\nPush the chopper"))
        self.assertEqual(g.numbered_line_problems("Wait for Harbor Plays\nPush the chopper"), [])

    def test_file_tokens_still_blocked(self) -> None:
        self.assertTrue(g.find_violations("see $file:/tmp/x"))
        self.assertTrue(g.find_violations("from /workspace/gta_crosspromo/x"))


@unittest.skipUnless(HOOKS_PLAN.exists(), "sample hooks plan missing; run samples/make_sample_hooks_plan.py")
class TestHooksPlanFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = json.loads(HOOKS_PLAN.read_text())

    def test_plan_posts_and_videos_are_clean(self) -> None:
        posts = self.plan["posts"]
        videos = self.plan["videos"]
        self.assertGreater(len(posts), 0)
        self.assertGreater(len(videos), 0)
        comments = []
        for post in posts:
            self.assertTrue(post["comment"].strip(), post["post_id"])
            self.assertTrue(post["hooks"][0].strip(), post["post_id"])
            self.assertEqual(g.find_violations(post["comment"]), [], post["post_id"])
            self.assertEqual(g.find_violations("\n".join(post["hooks"])), [], post["post_id"])
            self.assertEqual(g.numbered_line_problems(post["comment"]), [], post["post_id"])
            self.assertEqual(g.hashtag_focus_problems(post["hashtags"]), [], post["post_id"])
            plat = post["platform"]
            lo, hi = g.HASHTAG_CAPS[plat]
            n = len(post["hashtags"])
            self.assertTrue(lo <= n <= hi, f"{post['post_id']} {n} tags")
            if plat == "instagram":
                self.assertLessEqual(n, g.IG_PLATFORM_HASHTAG_MAX, post["post_id"])
            if plat == "tiktok":
                self.assertLessEqual(len(post["comment"]), g.TT_COMMENT_MAX, post["post_id"])
            comments.append((post["post_id"], post["comment"]))
        for vid, rec in videos.items():
            self.assertEqual(len(rec["hooks"]), 3, vid)
            for hook in rec["hooks"]:
                self.assertTrue(hook["text"].strip(), vid)
                self.assertLessEqual(len(hook["text"].split()), 10, hook["text"])
                self.assertEqual(g.find_violations(hook["text"]), [], hook["text"])
                self.assertFalse(g.numbered_line_problems(hook["text"]), hook["text"])
                self.assertNotIn("this streamer", hook["text"].lower())
                self.assertNotIn("@gta6clips", hook["text"].lower())
        problems = g.comment_uniqueness_problems(comments)
        self.assertEqual(problems, [], problems[:8])


if __name__ == "__main__":
    unittest.main()

class TestCaptionQuality(unittest.TestCase):
    """Reject the templated, trailing-off comments from the first test-batch apply."""

    BAD_TRAILERS = [
        "The vault note is the scramble after the easy part ends — The vault keeps Turbo Finch's Leonida run —.",
        "The spectacle is the overconfident opener that does not last — Quiet Quest rolls through Vice City — the.",
        "The punch of this one is the commit, for better or worse — Pixel Pilot takes the GTA 6 world for.",
    ]
    BAD_TEMPLATES = [
        "The frame to watch is that stare once the play is already over — Okay, three, two, one.",
        "the moment is the line right as the scene breaks — Maple Moose cannot be trusted with Vice City.",
        "Held onto the follow-through after the first hit — Vault viewing: Maple Moose in Leonida — streamer.",
    ]
    GOOD = [
        "Harbor Plays staring down an attack chopper in the middle of a storm, and it just blows up in his face 😭🚁💥",
        "The countdown hits GO, the zombie targets are already standing in the lot, and he just starts dumping rounds.",
        "He grabs a pistol off a workbench, then there's a guy with a gun in the doorway under a red EXIT sign, smoke already in the air.",
    ]

    def test_em_dash_trailers_are_flagged(self) -> None:
        for text in self.BAD_TRAILERS:
            problems = g.caption_quality_problems(text)
            self.assertTrue(any("em-dash" in p for p in problems), (text, problems))

    def test_truncated_endings_are_flagged(self) -> None:
        for text in [
            "Pixel Pilot takes the GTA 6 world for.",
            "Quiet Quest rolls through Vice City — the.",
            "The vault keeps Turbo Finch's Leonida run —.",
        ]:
            problems = g.caption_quality_problems(text)
            self.assertTrue(
                any("truncated" in p or "em-dash" in p for p in problems),
                (text, problems),
            )

    def test_template_phrases_are_flagged(self) -> None:
        for text in self.BAD_TEMPLATES + self.BAD_TRAILERS:
            problems = g.caption_quality_problems(text)
            self.assertTrue(any("template phrase" in p for p in problems), (text, problems))

    def test_natural_comments_pass(self) -> None:
        for text in self.GOOD:
            self.assertEqual(g.caption_quality_problems(text), [], text)

    def test_followup_must_not_copy_caption(self) -> None:
        caption = self.GOOD[1]
        self.assertTrue(g.followup_comment_problems(caption, caption))
        self.assertEqual(
            g.followup_comment_problems(caption, "How many of those targets are you actually hitting?"),
            [],
        )

    def test_near_duplicate_comments_still_flagged(self) -> None:
        problems = g.comment_uniqueness_problems([
            ("a", "Harbor Plays counts down at the zombie range and opens fire on the targets."),
            ("b", "Harbor Plays counts down at the zombie range and opens fire on the targets."),
            ("c", "Harbor Plays counts down at the zombie range and opens fire on those targets."),
        ])
        kinds = {p["kind"] for p in problems}
        self.assertIn("exact", kinds)
        self.assertIn("near", kinds)


class TestNewCommentGenerator(unittest.TestCase):
    """The plan builder must not be able to emit the old spliced comments."""

    def setUp(self) -> None:
        hooks_dir = PROJECT / "hooks"
        if str(hooks_dir) not in sys.path:
            sys.path.insert(0, str(hooks_dir))
        import comment_builder as bp  # noqa: WPS433
        self.bp = bp

    def test_make_comment_uses_real_facts_and_no_em_dash(self) -> None:
        used: set[str] = set()
        text = self.bp.make_comment(
            "@sample_shorts_yt",
            "Harbor Plays in the zombie range",
            "Harbor Plays counting down at a zombie range",
            "test-harborplays",
            used,
            streamer="Harbor Plays",
            scene="zombie range",
            quote="Okay, three, two, one.",
        )
        self.assertIn("zombie range", text.lower())
        self.assertIn("three, two, one", text.lower())
        self.assertEqual(g.caption_quality_problems(text), [], text)
        self.assertNotIn("—", text)
        self.assertNotIn("the frame to watch is", text.lower())
        self.assertNotIn("the play", text.lower())

    def test_make_comment_is_honest_when_facts_are_thin(self) -> None:
        used: set[str] = set()
        text = self.bp.make_comment(
            "sample_vault_ig",
            "",
            "Wait for Turbo Finch in GTA 6",
            "test-turbofinch-thin",
            used,
            streamer="Turbo Finch",
            scene="",
            quote="",
        )
        self.assertIn("Turbo Finch", text)
        self.assertEqual(g.caption_quality_problems(text), [], text)
        self.assertNotIn("—", text)
        self.assertNotIn("the vault note is", text.lower())
        # Do not invent a specific event when we have no scene or quote.
        self.assertNotRegex(text.lower(), r"\b(crashes|explodes|gunfight|chopper)\b")

    def test_follow_up_is_different_from_the_caption(self) -> None:
        used: set[str] = set()
        fu_used: set[str] = set()
        comment = self.bp.make_comment(
            "sample_clips_ig",
            "",
            "Pixel Pilot watching a crane drop a car on a house",
            "test-pixelpilot",
            used,
            streamer="Pixel Pilot",
            scene="",
            quote="Grab that thing, Lulu.",
        )
        follow = self.bp.make_follow_up_comment(
            "sample_clips_ig",
            "test-pixelpilot",
            comment,
            fu_used,
            streamer="Pixel Pilot",
            quote="Grab that thing, Lulu.",
        )
        self.assertEqual(g.followup_comment_problems(comment, follow), [], follow)
        self.assertNotEqual(g.normalize_for_similarity(comment), g.normalize_for_similarity(follow))

class TestModerationSafety(unittest.TestCase):
    """Profanity and flag-prone phrases must be caught on captions, titles, and comments."""

    def test_swear_words_are_flagged(self) -> None:
        problems = g.moderation_problems('You can hear him go, "okay, three, two, one... oh shit."')
        self.assertTrue(any("shit" in p for p in problems), problems)

    def test_flag_prone_phrases_are_flagged(self) -> None:
        cases = [
            "he just starts dumping rounds",
            "Maple Moose just walked into a shop with a gun out",
            "somebody just robbed a police car",
            "Copper Comet cruising at sunset after jacking a car",
            'Would you have fallen for "I won\'t shoot you, I promise"?',
        ]
        for text in cases:
            self.assertTrue(g.moderation_problems(text), text)

    def test_shooting_range_and_neutral_wording_pass(self) -> None:
        safe = [
            "Harbor Plays counting down at a zombie shooting range",
            "The countdown hits GO, the zombie targets are already standing in the lot, and he starts lining up shots.",
            "He grabs a pickup off a workbench, then there's someone waiting in the doorway.",
            "The alarm's going off, he realizes somebody just took a police car.",
            "Copper Comet cruising at sunset after a car swap",
        ]
        for text in safe:
            self.assertEqual(g.moderation_problems(text), [], text)

    def test_soften_keeps_the_safe_part_of_a_quote(self) -> None:
        self.assertEqual(
            g.soften_for_moderation("Okay, three, two, one. Oh shit."),
            "Okay, three, two, one.",
        )
        self.assertEqual(g.soften_for_moderation("somebody just robbed a police car"), "")

    def test_guard_blocks_a_flagged_caption_and_title(self) -> None:
        with self.assertRaises(g.CaptionBlocked) as ctx:
            g.guard_text({"summary": "Harbor Plays goes oh shit at the range"})
        self.assertTrue(any(v.get("rule") == "moderation" for v in ctx.exception.violations))
        with self.assertRaises(g.CaptionBlocked):
            g.guard_text({"youtube_title": "Copper Comet after jacking a car | GTA 6"})
        with self.assertRaises(g.CaptionBlocked):
            g.guard_text({"followUpComment": "I won't shoot you, I promise"})

    def test_generator_rewrites_or_avoids_flagged_quotes(self) -> None:
        hooks_dir = PROJECT / "hooks"
        if str(hooks_dir) not in sys.path:
            sys.path.insert(0, str(hooks_dir))
        import comment_builder as bp  # noqa: WPS433
        used: set[str] = set()
        text = bp.make_comment(
            "@sample_shorts_yt",
            "",
            "Harbor Plays counting down at a zombie range",
            "moderation-test-harborplays",
            used,
            streamer="Harbor Plays",
            scene="zombie range",
            quote="Okay, three, two, one. Oh shit.",
        )
        self.assertNotIn("shit", text.lower())
        self.assertIn("three, two, one", text.lower())
        self.assertEqual(g.moderation_problems(text), [])

