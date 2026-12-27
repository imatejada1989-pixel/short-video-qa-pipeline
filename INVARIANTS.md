# Invariants (short video QA pipeline)

These are the rules encoded by the TLA+ sketch (`flow.tla`), the Mermaid statechart (`flow.mmd`) and the test suite (`tests/`).

`flow.tla` was checked with TLC: 16 distinct states, no invariant violation, and the liveness property holds under weak fairness. Reproduce with:

```bash
java -cp tla2tools.jar tlc2.TLC -deadlock -config flow.cfg flow.tla
```

## Flow

Source clip, then render, then the QA gates (cinematic-clean quality gate, bleep check, nudity gate) and the caption guard, then either `BLOCKED` or `READY_FOR_HUMAN_APPROVAL`. A ready plan still needs a signed human approval before the dry-run dispatch check. Nothing auto-posts.

## Safety

1. **Nothing is posted.** The pipeline has no action that publishes, schedules or uploads. `posted` stays 0 in every reachable state (`InvNothingPosted`).
2. **Ready means every gate passed.** A clip reaches `READY_FOR_HUMAN_APPROVAL` only if the quality gate passed, the bleep check passed, the nudity gate returned `PASS`, and the caption guard found no violation (`InvReadyImpliesAllGatesPassed`).
3. **Any failure blocks.** A failed quality check, unbleeped profanity, a caption violation, or a nudity result of `BLOCK`, `REVIEW` or `error` leads to `BLOCKED` (`InvFailuresBlock`).
4. **The nudity gate fails closed.** If the scan cannot run (missing file, ffmpeg failure, missing NudeNet model), the result is an error and the file is refused. An error is never treated as `PASS`.
5. **Thresholds are fixed.** Gate thresholds live in `pipeline_v2/quality_preset.py`, `pipeline_v2/quality_gate.py` and `gates/nudity_gate.py`. A cached quality sidecar is accepted only if its sha256 matches the file, and the nudity gate still runs.
6. **Approval is human.** `HumanApproved` and `DryRunChecked` require a recorded approval (`InvApprovalIsHuman`). `prepare_dispatch()` refuses a plan without an approval file whose `plan_sha256` matches and whose signer is the owner, and it only performs a dry run (`live_dispatch=false`).
7. **A human clear is explicit.** A `REVIEW` or `BLOCK` nudity result can only be overridden by an entry in `gates/nudity_cleared.json` that records who reviewed it and a note.

## Liveness

8. **Every clip reaches a decision.** From `Source`, every run eventually reaches `BLOCKED` or `READY_FOR_HUMAN_APPROVAL` (`LiveReachesDecision`, assuming weak fairness so the gates finish).

## Security

9. **No credentials in the repository.** The pipeline needs no API keys or tokens. It does not call HighLevel or any social platform.
10. **No local paths or file references in post text.** `caption_guard` and the caption generator reject `$file:` references, local machine paths and file-host URLs in captions, titles and comments.
11. **No network needed for local files.** Scanning a local file makes no network call. The nudity gate downloads media only when it is given a URL.
12. **Least privilege for overrides.** Registry and cleared-list files are local JSON. Tests redirect the blocked-caption log to a temporary file so they do not depend on shared state.
13. **Model not redistributed.** The NudeNet 640m model is not included. Its absence makes the nudity gate fail closed rather than skip the check.
14. **Sample data only.** All sample media is generated, and all creator and account names are fictional.
