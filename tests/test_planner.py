"""Behavior and invariant tests for schedule planner, cap validator, and approval gate."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.accounts import ACCOUNT_ORDER, get_account
from pipeline_v2.captions import generate_caption
from pipeline_v2.planner import (
    ApprovalRequiredError,
    PlanState,
    PlanValidationError,
    build_plan,
    compute_plan_sha256,
    load_existing_schedule_timestamps,
    prepare_dispatch,
    record_approval,
    validate_plan,
    write_plan,
)


def _synthetic_post(acc: str, clip_stem: str, epoch: int) -> dict:
    cfg = get_account(acc)
    cap = generate_caption(clip_stem, acc)
    dt_utc = datetime.fromtimestamp(epoch, timezone.utc)
    return {
        "account": acc,
        "platform": cfg.platform.value,
        "group": cfg.group,
        "clip_stem": clip_stem,
        "source_file": f"/tmp/{clip_stem}.mp4",
        "rendered_file": f"/tmp/{clip_stem}__{cfg.slug}.mp4",
        "timestamp_epoch": epoch,
        "schedule_date_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "schedule_date_et": "2026-12-01 10:00:00 EST",
        "summary": cap.summary,
        "youtube_title": cap.youtube_title,
        "hashtags": list(cap.hashtags),
    }


class TestPlanner(unittest.TestCase):
    def test_dense_50_clip_plan_respects_all_caps_and_jitter(self) -> None:
        clips = [{"clip_stem": f"novaplays-{100 + i}-00h01m00s-0206"} for i in range(50)]
        start_epoch = int(datetime(2026, 12, 1, 13, 0, 0, tzinfo=timezone.utc).timestamp())
        plan = build_plan(clips, start_epoch=start_epoch)

        self.assertEqual(plan["status"], PlanState.PENDING_APPROVAL.value)
        self.assertIs(plan["live_dispatch"], False)
        self.assertEqual(len(plan["posts"]), 50 * 6)

        # Every post across all 6 accounts has a unique timestamp
        epochs = [p["timestamp_epoch"] for p in plan["posts"]]
        self.assertEqual(len(set(epochs)), len(epochs))

        # Validator succeeds on dense 50-clip plan (pushes YT to 5+ days, IG to >1 day)
        validate_plan(plan)

    def test_plan_against_readonly_live_schedule_saves_sample(self) -> None:
        ex_ts, ex_stems, g_ts = load_existing_schedule_timestamps()
        # Pick fresh synthetic stems guaranteed not in the sample schedule
        clips = [
            {
                "clip_stem": "novaplays-v2test-901",
                "source_file": "samples/media/novaplays-146-00h27m39s-0206.mp4",
            },
            {
                "clip_stem": "pixelpilot-v2test-902",
                "source_file": "samples/media/pixelpilot-068-00h28m18s-0206.mp4",
            },
        ]
        plan = build_plan(clips, existing_ts=ex_ts, existing_stems=ex_stems, global_used_ts=g_ts)
        validate_plan(plan, existing_ts=ex_ts, existing_stems=ex_stems)

        out_plan = ROOT / "tests" / "outputs" / "sample_plan_pending.json"
        write_plan(plan, out_plan)
        self.assertTrue(out_plan.exists())

    def test_validator_rejects_cap_overflow_for_each_platform(self) -> None:
        base_epoch = int(datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc).timestamp())

        # IG: 46 in rolling 24h (> 45)
        ig_posts = [_synthetic_post("sample_clips_ig", f"novaplays-{i}", base_epoch + i * 600) for i in range(46)]
        with self.assertRaises(PlanValidationError):
            validate_plan({"status": "pending_approval", "posts": ig_posts, "plan_sha256": compute_plan_sha256(ig_posts)})

        # TikTok: 16 in rolling 24h (> 15)
        tt_posts = [_synthetic_post("@sample_vault_tt", f"novaplays-{i}", base_epoch + i * 600) for i in range(16)]
        with self.assertRaises(PlanValidationError):
            validate_plan({"status": "pending_approval", "posts": tt_posts, "plan_sha256": compute_plan_sha256(tt_posts)})

        # YouTube: 11 in same ET day (> 10)
        yt_posts = [_synthetic_post("@sample_shorts_yt", f"novaplays-{i}", base_epoch + i * 600) for i in range(11)]
        with self.assertRaises(PlanValidationError):
            validate_plan({"status": "pending_approval", "posts": yt_posts, "plan_sha256": compute_plan_sha256(yt_posts)})

    def test_validator_rejects_duplicate_clip_and_timestamp_collision(self) -> None:
        base_epoch = int(datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc).timestamp())

        # Duplicate clip on one account
        with self.assertRaises(PlanValidationError):
            build_plan([{"clip_stem": "novaplays-500"}, {"clip_stem": "novaplays-500"}], start_epoch=base_epoch)

        # Timestamp collision across two accounts
        p1 = _synthetic_post("sample_clips_ig", "novaplays-700", base_epoch)
        p2 = _synthetic_post("@sample_clips_tt", "novaplays-700", base_epoch)
        with self.assertRaises(PlanValidationError):
            validate_plan({"status": "pending_approval", "posts": [p1, p2], "plan_sha256": compute_plan_sha256([p1, p2])})

    def test_approval_gate_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            plan_path = td_path / "plan.json"
            approval_path = td_path / "approval.json"
            plan = build_plan([{"clip_stem": "novaplays-801"}], start_epoch=1800000000)
            write_plan(plan, plan_path)

            # 1. Missing approval -> refuses
            with self.assertRaises(ApprovalRequiredError):
                prepare_dispatch(plan_path, approval_path)

            # 2. Wrong signer -> refuses
            record_approval(plan_path, approval_path, approved_by="Some Bot", approved=True)
            with self.assertRaises(ApprovalRequiredError):
                prepare_dispatch(plan_path, approval_path)

            # 3. Declined -> refuses
            record_approval(plan_path, approval_path, approved_by="Ymairis Tejada", approved=False)
            with self.assertRaises(ApprovalRequiredError):
                prepare_dispatch(plan_path, approval_path)

            # 4. Signed by Ymairis -> passes dry-run gate
            record_approval(plan_path, approval_path, approved_by="Ymairis Tejada", approved=True, notes="ok")
            gate = prepare_dispatch(plan_path, approval_path)
            self.assertTrue(gate["gate_passed"])
            self.assertIs(gate["live_dispatch"], False)
            self.assertEqual(gate["post_count"], 6)

            # 5. Tampering with plan after sign-off -> refuses
            tampered = json.loads(plan_path.read_text(encoding="utf-8"))
            tampered["posts"][0]["summary"] = tampered["posts"][0]["summary"] + " edited"
            tampered["plan_sha256"] = compute_plan_sha256(tampered["posts"])
            write_plan(tampered, plan_path)
            with self.assertRaises(ApprovalRequiredError):
                prepare_dispatch(plan_path, approval_path)


if __name__ == "__main__":
    unittest.main()
