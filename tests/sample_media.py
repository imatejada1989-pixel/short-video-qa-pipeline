"""Shared helpers for tests: generated, fictional sample media (sample data)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from samples.make_sample_media import ensure_source_clip  # noqa: E402

MEDIA = ROOT / "samples" / "media"
OUT = ROOT / "tests" / "outputs"


def sample_source() -> Path:
    """Synthetic top-cam source clip named for the fictional creator Nova Plays."""
    return ensure_source_clip()


_RENDERS: dict[str, Path] = {}


def sample_render(account: str = "sample_clips_ig") -> Path:
    """Production-settings render of the sample source for one account (cached per run)."""
    if account in _RENDERS and _RENDERS[account].exists():
        return _RENDERS[account]
    from pipeline_v2.accounts import get_account
    from pipeline_v2.render import render_account_variant

    out_dir = OUT / "sample_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    src = sample_source()
    dest = out_dir / f"{src.stem}__{get_account(account).slug}.mp4"
    if not dest.exists():
        render_account_variant(src, account, out_dir)
    _RENDERS[account] = dest
    return dest
