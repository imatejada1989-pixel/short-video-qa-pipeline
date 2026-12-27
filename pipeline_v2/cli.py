"""Thin CLI boundary for GTA 6 pipeline v2 (build/render/plan/validate/gate only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .accounts import ACCOUNT_ORDER
from .captions import generate_all_captions
from .planner import (
    build_plan,
    load_existing_schedule_timestamps,
    prepare_dispatch,
    record_approval,
    validate_plan,
    write_plan,
)
from .render import render_all_accounts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GTA 6 clip pipeline v2 (offline / dry-run)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("captions", help="Preview 6 account captions for a clip stem")
    p_cap.add_argument("clip")

    p_ren = sub.add_parser("render", help="Render 6 unique per-account variants of one clip")
    p_ren.add_argument("source_mp4", type=Path)
    p_ren.add_argument("--out-dir", type=Path, required=True)

    p_plan = sub.add_parser("plan", help="Generate pending_approval schedule plan JSON")
    p_plan.add_argument("clips", nargs="+", help="Clip paths or stems")
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--no-live-sched", action="store_true")

    p_val = sub.add_parser("validate-plan", help="Validate an existing plan JSON")
    p_val.add_argument("plan_json", type=Path)

    p_gate = sub.add_parser("check-gate", help="Verify approval gate (never posts live)")
    p_gate.add_argument("plan_json", type=Path)
    p_gate.add_argument("approval_json", type=Path)

    p_app = sub.add_parser("record-approval", help="Write approval artifact (owner sign-off only)")
    p_app.add_argument("plan_json", type=Path)
    p_app.add_argument("approval_json", type=Path)
    p_app.add_argument("--signer", required=True)
    p_app.add_argument("--notes", default="")

    args = parser.parse_args(argv)

    if args.cmd == "captions":
        caps = generate_all_captions(args.clip)
        print(json.dumps({k: {"youtube_title": v.youtube_title, "summary": v.summary} for k, v in caps.items()}, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "render":
        res = render_all_accounts(args.source_mp4, args.out_dir)
        print(json.dumps({k: v.__dict__ for k, v in res.items()}, indent=2))
        return 0

    if args.cmd == "plan":
        if args.no_live_sched:
            ex_ts, ex_stems, g_ts = None, None, None
        else:
            ex_ts, ex_stems, g_ts = load_existing_schedule_timestamps()
        clip_items = [{"clip_stem": Path(c).name, "source_file": c} for c in args.clips]
        plan = build_plan(clip_items, existing_ts=ex_ts, existing_stems=ex_stems, global_used_ts=g_ts)
        write_plan(plan, args.out)
        print(f"Wrote {args.out} status={plan['status']} posts={len(plan['posts'])} sha256={plan['plan_sha256']}")
        return 0

    if args.cmd == "validate-plan":
        plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
        validate_plan(plan)
        print(f"VALID status={plan['status']} posts={len(plan['posts'])}")
        return 0

    if args.cmd == "record-approval":
        record_approval(args.plan_json, args.approval_json, approved_by=args.signer, notes=args.notes)
        print(f"Recorded approval at {args.approval_json}")
        return 0

    if args.cmd == "check-gate":
        summary = prepare_dispatch(args.plan_json, args.approval_json)
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
