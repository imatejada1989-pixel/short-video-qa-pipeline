#!/usr/bin/env python3
"""Run all pipeline_v2 verification suites and persist output artifacts."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tests" / "outputs"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    log_path = OUT_DIR / "test_run.log"
    with log_path.open("w", encoding="utf-8") as lf:
        runner = unittest.TextTestRunner(stream=lf, verbosity=2)
        result = runner.run(suite)
    elapsed_s = round(time.monotonic() - t0, 2)

    summary = {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "was_successful": result.wasSuccessful(),
        "elapsed_s": elapsed_s,
    }
    (OUT_DIR / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(log_path.read_text(encoding="utf-8"))
    print("SUMMARY:", json.dumps(summary))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
