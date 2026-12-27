"""Schedule planner, rolling-24h/daily cap validator, and Ymairis approval gate.

Never calls GoHighLevel or posts anything live. Outputs JSON plans with
status="pending_approval" and refuses dispatch without a valid signed approval file.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .accounts import ACCOUNT_ORDER, ACCOUNT_REGISTRY, Platform, get_account
from .captions import CaptionResult, CaptionValidationError, generate_caption, parse_clip_stem, validate_caption

ET = ZoneInfo("America/New_York")


class PlanState(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


class PlanValidationError(ValueError):
    """Raised when a schedule plan breaks caps, uniqueness, or caption invariants."""


class ApprovalRequiredError(PermissionError):
    """Raised when scheduling/dispatch is attempted without valid owner sign-off."""


def compute_plan_sha256(posts: list[dict[str, Any]]) -> str:
    canonical = json.dumps(posts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


SAMPLE_SCHEDULE_PATH = Path(__file__).resolve().parent.parent / "samples" / "existing_schedule_sample.json"


def load_existing_schedule_timestamps(
    schedule_path: Path = SAMPLE_SCHEDULE_PATH,
) -> tuple[dict[str, list[int]], dict[str, set[str]], set[int]]:
    """Read-only load of already-scheduled slots from a local sample schedule file.

    The file is a JSON list of {"account": <account name>, "scheduleDate": <ISO UTC>,
    "clip_stem": <stem>} rows. A missing file means no existing slots.
    """
    ts_map: dict[str, list[int]] = {acc: [] for acc in ACCOUNT_ORDER}
    stems_map: dict[str, set[str]] = {acc: set() for acc in ACCOUNT_ORDER}
    all_ts: set[int] = set()

    schedule_path = Path(schedule_path)
    if not schedule_path.exists():
        return ts_map, stems_map, all_ts

    raw = json.loads(schedule_path.read_text(encoding="utf-8"))
    for item in raw:
        sd = item.get("scheduleDate")
        acc = item.get("account")
        if not sd or acc not in ACCOUNT_REGISTRY:
            continue
        t = int(datetime.fromisoformat(sd.replace("Z", "+00:00")).timestamp())
        ts_map[acc].append(t)
        all_ts.add(t)
        stem = item.get("clip_stem") or ""
        if stem:
            stems_map[acc].add(stem)

    for acc in ts_map:
        ts_map[acc].sort()
    return ts_map, stems_map, all_ts


def _clip_jitter_seconds(clip_stem: str, account: str) -> int:
    digest = hashlib.sha256(f"jitter::{clip_stem}::{account}".encode("utf-8")).digest()
    # 17 .. 431 seconds offset so accounts never align on identical minute marks
    return 17 + (int.from_bytes(digest[:4], "big") % 415)


def _count_in_rolling_24h(sorted_ts: list[int], candidate: int) -> int:
    lo = bisect.bisect_left(sorted_ts, candidate - 86400 + 1)
    hi = bisect.bisect_right(sorted_ts, candidate)
    return hi - lo


def _count_on_et_day(sorted_ts: list[int], day_str: str) -> int:
    count = 0
    for t in sorted_ts:
        if datetime.fromtimestamp(t, timezone.utc).astimezone(ET).strftime("%Y-%m-%d") == day_str:
            count += 1
    return count


def _next_valid_slot(
    ts_list: list[int],
    global_used_ts: set[int],
    account: str,
    clip_stem: str,
    min_start_epoch: int,
) -> int:
    cfg = get_account(account)
    step = cfg.step_min * 60
    h_start, h_end = cfg.daily_hours_et
    jitter = _clip_jitter_seconds(clip_stem, account)

    base = max(min_start_epoch, (ts_list[-1] + step) if ts_list else min_start_epoch)
    cur = base + jitter

    while True:
        dt_et = datetime.fromtimestamp(cur, timezone.utc).astimezone(ET)
        if dt_et.hour < h_start:
            dt_et = dt_et.replace(hour=h_start, minute=0, second=0, microsecond=0)
            cur = int(dt_et.astimezone(timezone.utc).timestamp()) + (jitter % 300)
        elif dt_et.hour >= h_end:
            dt_et = (dt_et + timedelta(days=1)).replace(hour=h_start, minute=0, second=0, microsecond=0)
            cur = int(dt_et.astimezone(timezone.utc).timestamp()) + (jitter % 300)

        day_str = datetime.fromtimestamp(cur, timezone.utc).astimezone(ET).strftime("%Y-%m-%d")
        roll_cnt = _count_in_rolling_24h(ts_list, cur)
        day_cnt = _count_on_et_day(ts_list, day_str)

        if roll_cnt >= cfg.cap_rolling_24h:
            lo = bisect.bisect_left(ts_list, cur - 86400 + 1)
            oldest = ts_list[lo]
            cur = max(cur + step, oldest + 86400 + 5)
            continue

        if cfg.platform == Platform.YOUTUBE and day_cnt >= cfg.cap_calendar_day:
            next_day = (datetime.fromtimestamp(cur, timezone.utc).astimezone(ET) + timedelta(days=1)).replace(
                hour=h_start, minute=0, second=0, microsecond=0
            )
            cur = int(next_day.astimezone(timezone.utc).timestamp()) + (jitter % 300)
            continue

        if cur in global_used_ts:
            cur += 37
            continue

        return cur


def build_plan(
    clips: list[dict[str, str]],
    existing_ts: dict[str, list[int]] | None = None,
    existing_stems: dict[str, set[str]] | None = None,
    global_used_ts: set[int] | None = None,
    start_epoch: int | None = None,
    skip_duplicates: bool = False,
) -> dict[str, Any]:
    """Build a deterministic schedule plan in pending_approval state.

    Each item in `clips` is {"clip_stem": ..., "source_file": ..., "rendered_files": {acc: path}}.
    """
    ts_map = {acc: sorted(list((existing_ts or {}).get(acc, []))) for acc in ACCOUNT_ORDER}
    stems_map = {acc: set((existing_stems or {}).get(acc, set())) for acc in ACCOUNT_ORDER}
    used_ts = set(global_used_ts or set())
    for lst in ts_map.values():
        used_ts.update(lst)

    now_epoch = int(datetime.now(timezone.utc).timestamp())
    min_start = start_epoch if start_epoch is not None else (now_epoch + 3600)

    posts: list[dict[str, Any]] = []
    for clip in clips:
        stem = parse_clip_stem(clip["clip_stem"]).stem
        rendered_files = clip.get("rendered_files") or {}
        source_file = clip.get("source_file", "")

        for acc in ACCOUNT_ORDER:
            cfg = get_account(acc)
            if stem in stems_map[acc]:
                if skip_duplicates:
                    continue
                raise PlanValidationError(f"Duplicate clip {stem!r} for account {acc}")

            cap_res: CaptionResult = generate_caption(stem, acc)
            slot = _next_valid_slot(ts_map[acc], used_ts, acc, stem, min_start)
            bisect.insort(ts_map[acc], slot)
            used_ts.add(slot)
            stems_map[acc].add(stem)

            dt_utc = datetime.fromtimestamp(slot, timezone.utc)
            posts.append({
                "account": acc,
                "platform": cfg.platform.value,
                "group": cfg.group,
                "clip_stem": stem,
                "source_file": source_file,
                "rendered_file": rendered_files.get(acc, ""),
                "timestamp_epoch": slot,
                "schedule_date_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "schedule_date_et": dt_utc.astimezone(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
                "summary": cap_res.summary,
                "youtube_title": cap_res.youtube_title,
                "hashtags": list(cap_res.hashtags),
            })

    plan: dict[str, Any] = {
        "schema_version": "2.0",
        "status": PlanState.PENDING_APPROVAL.value,
        "live_dispatch": False,
        "created_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "existing_counts": {acc: len((existing_ts or {}).get(acc, [])) for acc in ACCOUNT_ORDER},
        "posts": posts,
        "plan_sha256": compute_plan_sha256(posts),
    }
    validate_plan(plan, existing_ts=existing_ts, existing_stems=existing_stems)
    return plan


def validate_plan(
    plan: dict[str, Any],
    existing_ts: dict[str, list[int]] | None = None,
    existing_stems: dict[str, set[str]] | None = None,
) -> None:
    """Strictly validate caps, uniqueness, jitter, captions, and hash integrity."""
    status = plan.get("status")
    if status not in {s.value for s in PlanState}:
        raise PlanValidationError(f"Invalid plan status: {status!r}")

    posts = plan.get("posts")
    if not isinstance(posts, list):
        raise PlanValidationError("plan['posts'] must be a list")

    expected_hash = compute_plan_sha256(posts)
    if plan.get("plan_sha256") != expected_hash:
        raise PlanValidationError("plan_sha256 mismatch — plan was modified without re-hashing")

    seen_stems: dict[str, set[str]] = {acc: set((existing_stems or {}).get(acc, set())) for acc in ACCOUNT_ORDER}
    per_acc_ts: dict[str, list[int]] = {acc: list((existing_ts or {}).get(acc, [])) for acc in ACCOUNT_ORDER}
    plan_global_ts: set[int] = set()
    clip_summaries: dict[str, list[str]] = defaultdict(list)

    for idx, p in enumerate(posts):
        acc = p.get("account")
        if acc not in ACCOUNT_REGISTRY:
            raise PlanValidationError(f"Post {idx}: unknown account {acc!r}")
        cfg = get_account(acc)

        stem = p.get("clip_stem", "")
        if not stem:
            raise PlanValidationError(f"Post {idx}: empty clip_stem")
        if stem in seen_stems[acc]:
            raise PlanValidationError(f"Post {idx}: duplicate clip {stem!r} on {acc}")
        seen_stems[acc].add(stem)

        ts = p.get("timestamp_epoch")
        if not isinstance(ts, int):
            sd = p.get("schedule_date_utc", "")
            ts = int(datetime.fromisoformat(sd.replace("Z", "+00:00")).timestamp())

        if ts in plan_global_ts:
            raise PlanValidationError(f"Post {idx}: timestamp collision across accounts at epoch {ts}")
        plan_global_ts.add(ts)
        per_acc_ts[acc].append(ts)

        cap_obj = CaptionResult(
            account=acc,
            platform=cfg.platform,
            clip_stem=stem,
            hook="",
            cta="",
            hashtags=tuple(p.get("hashtags", [])),
            summary=p.get("summary", ""),
            youtube_title=p.get("youtube_title"),
        )
        try:
            validate_caption(cap_obj, cfg)
        except CaptionValidationError as exc:
            raise PlanValidationError(f"Post {idx}: {exc}") from exc
        clip_summaries[stem].append(cap_obj.summary)

    for stem, sums in clip_summaries.items():
        if len(set(sums)) != len(sums):
            raise PlanValidationError(f"Clip {stem!r} has identical captions across accounts")

    new_ts_by_acc: dict[str, set[int]] = {acc: set() for acc in ACCOUNT_ORDER}
    for p in posts:
        acc = p["account"]
        ts = p.get("timestamp_epoch")
        if not isinstance(ts, int):
            ts = int(datetime.fromisoformat(p["schedule_date_utc"].replace("Z", "+00:00")).timestamp())
        new_ts_by_acc[acc].add(ts)

    # Enforce rolling 24h cap (all platforms) and calendar-day ET cap (YouTube)
    # on every window/day that includes at least one newly planned post.
    for acc, ts_list in per_acc_ts.items():
        cfg = get_account(acc)
        s_ts = sorted(ts_list)
        new_set = new_ts_by_acc[acc]
        if not new_set:
            continue
        left = 0
        for right, t in enumerate(s_ts):
            while s_ts[left] <= t - 86400:
                left += 1
            if any(x in new_set for x in s_ts[left : right + 1]):
                win_count = right - left + 1
                if win_count > cfg.cap_rolling_24h:
                    raise PlanValidationError(
                        f"{acc}: rolling 24h count {win_count} exceeds cap {cfg.cap_rolling_24h} at {t}"
                    )

        if cfg.platform == Platform.YOUTUBE:
            day_counts: dict[str, int] = defaultdict(int)
            new_days: set[str] = {
                datetime.fromtimestamp(t, timezone.utc).astimezone(ET).strftime("%Y-%m-%d") for t in new_set
            }
            for t in s_ts:
                day = datetime.fromtimestamp(t, timezone.utc).astimezone(ET).strftime("%Y-%m-%d")
                day_counts[day] += 1
                if day in new_days and day_counts[day] > cfg.cap_calendar_day:
                    raise PlanValidationError(
                        f"{acc}: YouTube calendar-day count {day_counts[day]} on {day} exceeds cap {cfg.cap_calendar_day}"
                    )


def write_plan(plan: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def record_approval(
    plan_path: Path,
    approval_path: Path,
    approved_by: str,
    approved: bool = True,
    notes: str = "",
) -> Path:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_plan(plan)
    payload = {
        "schema_version": "2.0",
        "plan_file": str(plan_path),
        "plan_sha256": plan["plan_sha256"],
        "approved": bool(approved),
        "approved_by": approved_by,
        "signed_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "notes": notes,
    }
    approval_path.parent.mkdir(parents=True, exist_ok=True)
    approval_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return approval_path


def prepare_dispatch(
    plan_path: Path,
    approval_path: Path,
    expected_signer: str = "Ymairis Tejada",
    existing_ts: dict[str, list[int]] | None = None,
    existing_stems: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Approval gate + dry-run verifier. Refuses to run without valid signed approval."""
    if not plan_path.exists():
        raise PlanValidationError(f"Plan file not found: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_plan(plan, existing_ts=existing_ts, existing_stems=existing_stems)

    if plan.get("status") == PlanState.REJECTED.value:
        raise ApprovalRequiredError("Plan status is rejected")

    if not approval_path.exists():
        raise ApprovalRequiredError(
            f"Approval file missing at {approval_path}; Ymairis sign-off is required before scheduling"
        )

    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if approval.get("approved") is not True:
        raise ApprovalRequiredError("Approval file does not set approved=true")
    if approval.get("approved_by") != expected_signer:
        raise ApprovalRequiredError(
            f"Approval must be signed by {expected_signer!r}, got {approval.get('approved_by')!r}"
        )
    if not approval.get("signed_at_et"):
        raise ApprovalRequiredError("Approval file missing signed_at_et timestamp")
    if approval.get("plan_sha256") != plan.get("plan_sha256"):
        raise ApprovalRequiredError(
            "Approval plan_sha256 does not match plan — plan changed after sign-off"
        )

    from .quality_gate import assert_plan_renders_ready
    assert_plan_renders_ready(plan)

    return {
        "gate_passed": True,
        "live_dispatch": False,  # v2 never calls HighLevel
        "approved_by": approval["approved_by"],
        "signed_at_et": approval["signed_at_et"],
        "plan_sha256": plan["plan_sha256"],
        "post_count": len(plan["posts"]),
        "accounts": sorted({p["account"] for p in plan["posts"]}),
    }
