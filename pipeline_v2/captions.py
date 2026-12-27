"""Deterministic per-account caption, title, hook, CTA, and hashtag generation."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

from . import viral
from .accounts import ACCOUNT_ORDER, AccountConfig, Platform, get_account
from caption_guard import CaptionBlocked, guard_text, shape_problems  # single chokepoint


class CaptionValidationError(ValueError):
    """Raised when generated or supplied caption metadata violates platform/safety guards."""


@dataclass(frozen=True)
class ClipIdentity:
    stem: str
    creator_name: str
    credit: str
    creator_tag: str
    label: str


@dataclass(frozen=True)
class CaptionResult:
    account: str
    platform: Platform
    clip_stem: str
    hook: str
    cta: str
    hashtags: tuple[str, ...]
    summary: str
    youtube_title: str | None


CREATOR_MAP: dict[str, tuple[str, str, str]] = {
    "novaplays": ("Nova Plays", "@novaplays on Twitch", "NovaPlays"),
    "flashfern": ("Flash Fern", "Flash Fern's stream", "FlashFern"),
    "pixelpilot": ("Pixel Pilot", "@pixelpilot on Twitch", "PixelPilot"),
    "sunnyloop": ("Sunny Loop", "@sunnyloop on Twitch", "SunnyLoop"),
    "turbofinch": ("Turbo Finch", "@turbofinch on Twitch", "TurboFinch"),
    "riverarcade": ("River Arcade", "@riverarcade on Twitch", "RiverArcade"),
    "quietquest": ("Quiet Quest", "@quietquest on Twitch", "QuietQuest"),
    "harborplays": ("Harbor Plays", "@harborplays on Twitch", "HarborPlays"),
    "coppercomet": ("Copper Comet", "@coppercomet on Twitch", "CopperComet"),
}


# On-screen hook (not the caption hook). Exact wording for every account; styling is per-account.
HOOK_TEXT_TEMPLATE = "this GTA 6 moment got {streamer}"
_AGENT00 = re.compile(r"(^|[^a-z0-9])nocredit([^a-z0-9]|$)", re.I)


def known_streamer(filename_or_stem: str) -> tuple[str, str, str] | None:
    """Return CREATOR_MAP (display, credit, tag) if the clip names a known streamer.

    Skips nocredit and unknown names. Does not invent a name from a date prefix.
    """
    stem = os.path.splitext(os.path.basename((filename_or_stem or "").strip()))[0]
    if not stem:
        return None
    lowered = stem.lower().replace(" ", "-")
    if _AGENT00.search(lowered):
        return None
    best: tuple[str, tuple[str, str, str]] | None = None
    for key, val in CREATOR_MAP.items():
        k = key.lower()
        if re.search(rf"(^|[^a-z0-9]){re.escape(k)}([^a-z0-9]|$)", lowered):
            if best is None or len(k) > len(best[0]):
                best = (k, val)
        # "Nova Plays" style names in raw filenames (spaces, trailing " - Name")
        compact_key = re.sub(r"[^a-z0-9]", "", k)
        compact_disp = re.sub(r"[^a-z0-9]", "", val[0].lower())
        compact_stem = re.sub(r"[^a-z0-9]", "", lowered)
        tail = re.split(r"\s+-\s+", stem.strip())[-1].lower()
        tail_compact = re.sub(r"[^a-z0-9]", "", tail)
        for token in {compact_key, compact_disp}:
            if len(token) < 4:
                continue
            bounded = re.search(rf"(^|[^a-z0-9]){re.escape(token)}([^a-z0-9]|$)", compact_stem)
            # date-prefixed raw names glue the digits to the streamer: 20261120novaplays
            glued = len(token) >= 5 and (compact_stem.endswith(token) or tail_compact == token)
            if bounded or glued:
                if best is None or len(token) > len(best[0]):
                    best = (token, val)
    return best[1] if best else None


def on_screen_hook_text(filename_or_stem: str) -> str | None:
    """Exact pattern 'this GTA 6 moment got {Streamer}', or None if the streamer is unknown."""
    ident = known_streamer(filename_or_stem)
    if ident is None:
        return None
    return HOOK_TEXT_TEMPLATE.format(streamer=ident[0])




# Hooks, engagement lines, titles and hashtag pools per account live in viral.py (single source).
# They never contain clip or sequence numbers; caption_guard is the final chokepoint.


def parse_clip_stem(filename_or_stem: str) -> ClipIdentity:
    stem = os.path.splitext(os.path.basename(filename_or_stem.strip()))[0]
    if not stem:
        raise CaptionValidationError("clip stem cannot be empty")
    m = re.match(r"^([a-zA-Z0-9_]+?)-(\d+)(?:-|$)", stem)
    if m:
        raw_c, num = m.group(1).lower(), int(m.group(2))
        cname, credit, tag = CREATOR_MAP.get(raw_c, (raw_c.title(), f"@{raw_c}", raw_c.title()))
        return ClipIdentity(stem=stem, creator_name=cname, credit=credit, creator_tag=tag, label="")
    m2 = re.match(r"^([a-zA-Z0-9_]+?)-(top\d+|split|highlight|part)-?(\d+)?", stem, re.I)
    if m2:
        raw_c, kind, num = m2.group(1).lower(), m2.group(2).upper(), m2.group(3)
        cname, credit, tag = CREATOR_MAP.get(raw_c, (raw_c.title(), f"@{raw_c}", raw_c.title()))
        return ClipIdentity(stem=stem, creator_name=cname, credit=credit, creator_tag=tag, label="")
    parts = re.split(r"[-_]", stem)
    raw_c = parts[0].lower()
    cname, credit, tag = CREATOR_MAP.get(raw_c, (raw_c.title(), f"@{raw_c}", raw_c.title()))
    return ClipIdentity(stem=stem, creator_name=cname, credit=credit, creator_tag=tag, label="")


def _seed_int(clip_stem: str, account: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{clip_stem}::{account}::{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _pick(options: tuple[str, ...], seed: int) -> str:
    return options[seed % len(options)]


def _extract_hashtags(text: str) -> list[str]:
    return re.findall(r"(?<![A-Za-z0-9_])#[A-Za-z][A-Za-z0-9_]*", text)


def validate_caption(result: CaptionResult, cfg: AccountConfig | None = None) -> None:
    cfg = cfg or get_account(result.account)
    summary = result.summary
    if not summary or not summary.strip():
        raise CaptionValidationError(f"{result.account}: summary is empty")
    try:  # hard constraint: no clip/sequence numbers, no file references (caption_guard)
        guard_text({"summary": summary, "title": result.youtube_title}, account=result.account,
                   context="validate_caption", record=False)
    except CaptionBlocked as exc:
        raise CaptionValidationError(f"{result.account}: {exc}") from exc
    problems = shape_problems(cfg.platform.value, summary, result.youtube_title)
    if problems:
        raise CaptionValidationError(f"{result.account}: shape: {problems}")
    for forbidden in ("$file:", "/workspace/", "/home/box/"):
        if forbidden in summary:
            raise CaptionValidationError(f"{result.account}: forbidden token {forbidden!r} in summary")
    if len(summary) > cfg.max_caption_chars:
        raise CaptionValidationError(
            f"{result.account}: summary length {len(summary)} exceeds {cfg.max_caption_chars}"
        )
    tags = _extract_hashtags(summary)
    if not (1 <= len(tags) <= cfg.max_hashtags):
        raise CaptionValidationError(
            f"{result.account}: hashtag count {len(tags)} must be in 1..{cfg.max_hashtags}"
        )
    if "credit:" not in summary.lower() and "source:" not in summary.lower() and "via " not in summary.lower():
        raise CaptionValidationError(f"{result.account}: missing streamer credit line")

    if cfg.platform == Platform.YOUTUBE:
        if not result.youtube_title or not result.youtube_title.strip():
            raise CaptionValidationError(f"{result.account}: youtube_title is required")
        if len(result.youtube_title) > (cfg.max_title_chars or 100):
            raise CaptionValidationError(
                f"{result.account}: youtube_title length {len(result.youtube_title)} exceeds {cfg.max_title_chars}"
            )
        for forbidden in ("$file:", "/workspace/"):
            if forbidden in result.youtube_title:
                raise CaptionValidationError(f"{result.account}: forbidden token in youtube_title")


def generate_caption(filename_or_stem: str, account: str) -> CaptionResult:
    """Viral-shape caption: hook (streamer first), one engagement line, credit, hashtags."""
    cfg = get_account(account)
    ident = parse_clip_stem(filename_or_stem)
    credit_line = f"Credit: {ident.credit}"
    built = viral.build(
        account, name=ident.creator_name, credit_line=credit_line, seed_key=ident.stem,
        media_name=ident.stem, creator_tag=ident.creator_tag,
    )
    res = CaptionResult(
        account=account,
        platform=cfg.platform,
        clip_stem=ident.stem,
        hook=built["hook"],
        cta=built["engagement"],
        hashtags=tuple(built["hashtags"]),
        summary=built["summary"],
        youtube_title=built["title"],
    )
    validate_caption(res, cfg)
    return res


def generate_all_captions(filename_or_stem: str) -> dict[str, CaptionResult]:
    out = {acc: generate_caption(filename_or_stem, acc) for acc in ACCOUNT_ORDER}
    summaries = [r.summary for r in out.values()]
    if len(set(summaries)) != len(summaries):
        raise CaptionValidationError("Duplicate caption generated across accounts")
    return out
