#!/usr/bin/env python3
"""Build a fictional hooks / hashtags / comments plan (sample data).

Uses the comment generator in hooks/comment_builder.py and checks every text
with caption_guard. All clip names, creators and accounts are fictional.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hooks"))

import caption_guard as g  # noqa: E402
import comment_builder as cb  # noqa: E402

OUT = ROOT / "samples" / "sample_hooks_plan.json"

ACCOUNTS = [
    ("sample_clips_ig", "instagram", ["#GTA6", "#GTAVI", "#GTA6Clips", "#ViceCity", "#Leonida"]),
    ("@sample_clips_tt", "tiktok", ["#GTA6", "#GTAVI", "#GTA6Clips", "#ViceCity"]),
    ("@sample_shorts_yt", "youtube", ["#GTA6", "#GTAVI", "#GTA6Clips", "#Leonida"]),
    ("@sample_replay_yt", "youtube", ["#GTA6", "#ViceCity", "#Leonida", "#GTA6Clips"]),
    ("sample_vault_ig", "instagram", ["#GTA6", "#GTAVI", "#GTA6Vault", "#ViceCity", "#Leonida"]),
    ("@sample_vault_tt", "tiktok", ["#GTA6", "#Leonida", "#GTA6Vault", "#ViceCity"]),
]

CLIPS = [
    ("sample_novaplays_top_cam", "Nova Plays", "zombie range", "Okay, three, two, one."),
    ("sample_pixelpilot_top_pip", "Pixel Pilot", "crane drop", "Grab that thing, Lulu."),
    ("sample_riverarcade_bottom_pip", "River Arcade", "night drive", "Look at that skyline."),
    ("sample_quietquest_letterbox", "Quiet Quest", "harbor chase", "Not the boat again."),
]


def build() -> dict:
    posts = []
    videos: dict[str, dict] = {}
    used: set[str] = set()
    fu_by_acc: dict[str, set[str]] = {}
    for clip, creator, scene, quote in CLIPS:
        hooks = [
            {"text": f"{creator} at the {scene}", "angle": "scene"},
            {"text": f"Wait for {creator} in this {scene}", "angle": "curiosity"},
            {"text": f"{creator} vs this {scene}", "angle": "proof"},
        ]
        videos[clip] = {"hooks": hooks, "sample_data": True}
        for account, platform, tags in ACCOUNTS:
            key = f"{clip}::{account}"
            comment = cb.make_comment(account, "", hooks[0]["text"], key, used,
                                      streamer=creator, scene=scene, quote=quote)
            follow = cb.make_follow_up_comment(account, key, comment, fu_by_acc.setdefault(account, set()),
                                               streamer=creator, scene=scene, quote=quote)
            for text in (comment, follow, *(h["text"] for h in hooks)):
                g.guard_text({"summary": text}, account=account, context="sample_hooks_plan", record=False)
            posts.append({
                "post_id": key,
                "account": account,
                "platform": platform,
                "clip": clip,
                "hooks": [h["text"] for h in hooks],
                "comment": comment,
                "follow_up_comment": follow,
                "hashtags": list(tags),
                "sample_data": True,
            })
    return {
        "sample_data": True,
        "note": "Fictional sample data. No real creators, accounts, posts or client data.",
        "posts": posts,
        "videos": videos,
    }


def main() -> None:
    plan = build()
    OUT.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} posts={len(plan['posts'])} videos={len(plan['videos'])}")


if __name__ == "__main__":
    main()
