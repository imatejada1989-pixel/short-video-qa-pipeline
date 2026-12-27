"""Stream-position phrases and IG hashtag cap (Ymairis, Nov 28 2026 10:57 PM ET)."""
from __future__ import annotations
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caption_guard as g

MUST_FLAG = [
    "59 min into the stream", "3h 19m in", "Timestamp: 28 min into the VOD",
    "At 25 min into the stream", "Found 21 min into the stream",
    "This one hit 18 min into the stream.", "2h 41m into the stream and it all went sideways.",
    "1h 8m in, and chat lost it.", "Caught 47 min in.", "Pulled from 3 sec into the VOD.",
    "Happened 21 min into the VOD.", "VOD mark: 1:02:33.",
]
MUST_PASS = [
    "He jumped into the river 😂", "GTA 6 drops in 2026", "Nova Plays hits the streets of Leonida",
    "Subscribe for daily quick clips", "#GTA6 #GTAVI #ViceCity", "Comment your rating 1-10 👇",
]

def ig_body(n):
    tags = " ".join(f"#Tag{chr(65+i)}x" for i in range(n))
    return {"summary": f"Hook line here 🔥\nFollow for more\n\n{tags}", "instagramPostDetails": {"type": "reel"},
            "accountIds": ["x"], "media": []}

class StreamPositionGuard(unittest.TestCase):
    def test_flags_stream_position_phrases(self):
        for t in MUST_FLAG:
            self.assertTrue(g.find_violations(t), t)

    def test_passes_normal_text(self):
        for t in MUST_PASS:
            self.assertEqual(g.find_violations(t), [], t)

    def test_post_body_with_stream_position_is_blocked(self):
        body = {"summary": "Hook line here 🔥\n59 min into the stream.\n\n#GTA6 #GTAVI #ViceCity", "media": []}
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(body, post_id="t", context="test")

    def test_ig_hashtags_over_ten_blocked(self):
        g.guard_post_body(ig_body(10), post_id="t", context="test")
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body(ig_body(11), post_id="t", context="test")
        with self.assertRaises(g.CaptionBlocked):
            g.guard_post_body({**ig_body(11), "instagramPostDetails": {}}, post_id="t", account="sample_clips_ig", context="test")

    def test_non_ig_body_not_capped_at_ten(self):
        b = ig_body(11); b.pop("instagramPostDetails")
        g.guard_post_body(b, post_id="t", account="@sample_shorts_yt", context="test")

if __name__ == "__main__":
    unittest.main()
