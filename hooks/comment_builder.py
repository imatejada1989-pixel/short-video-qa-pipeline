# caption_guard: read-only
"""Comment and follow-up comment generator used by hook plans.

Extracted from the hooks plan builder. Planning text only: it does not call any
scheduling tool and does not edit posts. Every candidate is checked by caption_guard.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import caption_guard as g  # noqa: E402

ACCOUNT_PLATFORM = {
    "sample_clips_ig": "instagram", "sample_vault_ig": "instagram",
    "@sample_clips_tt": "tiktok", "@sample_vault_tt": "tiktok",
    "@sample_shorts_yt": "youtube", "@sample_replay_yt": "youtube",
}

BANNED_CONTENT = re.compile(
    r"flower\s+in\s+a\s+hurricane|jason\s*(?:and|&)?\s*lucia['’]?s?\s+son|"
    r"lucia['’]?s?\s+son|pirated\s+(?:pc|ios)|ios\s+port|pc\s+port\b",
    re.I,
)
NOCREDIT = re.compile(r"(^|[^a-z0-9])nocredit([^a-z0-9]|$)", re.I)

THIS_STREAMER = re.compile(r"\bthis streamer\b|@gta6clips", re.I)

def clean_text(text: str | None) -> str:
    if not text:
        return ""
    s = g.strip_numbers(text)
    s = THIS_STREAMER.sub("", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" -–—\n\t")
    return s



def _fmt_quote(quote: str) -> str:
    q = g.soften_for_moderation(clean_text(quote).strip().strip("'\""))
    if not q:
        return ""
    if q[-1] not in ".!?":
        q += "."
    return q


def fact_line(streamer: str | None, scene: str, quote: str, moment: str) -> str:
    """A complete sentence from established facts only. Never splices with an em dash."""
    streamer = clean_text(streamer)
    scene = clean_text(scene)
    quote = clean_text(quote).strip(" \"'")
    moment = clean_text(moment)
    if streamer and scene and quote:
        return f'{streamer} in the {scene}, saying "{_fmt_quote(quote)}"'
    if streamer and quote:
        return f'{streamer} saying "{_fmt_quote(quote)}"'
    if quote:
        return f'The line in this clip is, "{_fmt_quote(quote)}"'
    if streamer and scene:
        return f"{streamer} in the {scene}."
    if scene:
        return f"This clip is in the {scene}."
    if streamer:
        return f"{streamer} in this GTA 6 clip."
    if moment and not g.caption_quality_problems(moment):
        line = clean_text(moment).rstrip(" .")
        return line + ("." if line and line[-1] not in ".!?" else "")
    return "This GTA 6 clip is on screen, but the notes do not establish a cleaner beat."



def _stable_seed(*parts: str) -> int:
    s = "|".join(parts)
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h


def _finish_sentence(text: str) -> str:
    line = clean_text(text).rstrip()
    if not line:
        return ""
    if line[-1] in ".!?":
        return line
    if len(line) > 1 and line[-1] in ['"', "'"] and line[-2] in ".!?":
        return line
    return line + "."


def _comment_candidates(streamer: str, scene: str, quote: str, moment: str, hook: str) -> list[str]:
    """Complete, specific sentences from facts we actually have. No invented events."""
    streamer = clean_text(streamer)
    scene = clean_text(scene)
    quote = g.soften_for_moderation(clean_text(quote).strip().strip("'\""))
    moment = g.soften_for_moderation(clean_text(moment))
    hook = g.soften_for_moderation(clean_text(hook))
    out: list[str] = []
    q = _fmt_quote(quote) if quote else ""
    if streamer and scene and q:
        out.append(f'{streamer} at the {scene} goes, "{q}"')
        out.append(f'{streamer} in the {scene}: "{q}"')
    if streamer and q:
        out.append(f'{streamer} comes out with, "{q}"')
        out.append(f'The line from {streamer} is, "{q}"')
    if q:
        out.append(f'The line in this clip is, "{q}"')
    if streamer and scene:
        out.append(f"{streamer} is in the {scene} in this clip.")
        out.append(f"This one is {streamer} in the {scene}.")
    if scene:
        out.append(f"What's on screen is the {scene}.")
    if streamer:
        out.append(f"{streamer} is in this GTA 6 clip, and the notes do not establish a cleaner beat than that.")
        out.append(f"This is {streamer} on screen. Anything more specific would be a guess.")
    if moment and not g.caption_quality_problems(moment) and "wait for" not in moment.lower():
        out.append(_finish_sentence(moment))
    # Do not recycle a generic "Wait for X in GTA 6" hook as the caption body.
    if hook and not g.caption_quality_problems(hook) and not hook.lower().startswith("wait for "):
        out.append(_finish_sentence(hook))
    out.append("The footage is on screen, but the exact beat is not clear from the notes we have.")
    # De-dupe while keeping order.
    seen = set()
    clean = []
    for item in out:
        item = _finish_sentence(item)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        clean.append(item)
    return clean


def _comment_usable(text: str, account: str) -> bool:
    if not text or not text.strip():
        return False
    if (g.find_violations(text) or g.numbered_line_problems(text)
            or g.caption_quality_problems(text) or g.moderation_problems(text)):
        return False
    if "$file:" in text or "/workspace/" in text or BANNED_CONTENT.search(text) or THIS_STREAMER.search(text):
        return False
    plat = ACCOUNT_PLATFORM.get(account)
    if plat == "tiktok" and len(text) > g.TT_COMMENT_MAX:
        return False
    return True


def make_comment(account: str, fact: str, hook: str, post_key: str, used: set[str], step0: int = 0,
                 *, streamer: str = "", scene: str = "", quote: str = "", moment: str = "") -> str:
    """Natural complete-sentence comment from established clip facts only.

    Does not invent events, does not splice stock openers with an em dash, and
    does not clip a sentence mid-thought to make it unique.
    """
    candidates = _comment_candidates(streamer, scene, quote, moment or fact, hook)
    n = len(candidates)
    start = 0 if n == 0 else (step0 % n)
    for step in range(n):
        text = candidates[(start + step) % n]
        if not _comment_usable(text, account):
            continue
        norm = g.normalize_for_similarity(text)
        if not norm or norm in used:
            continue
        used.add(norm)
        return text
    # Last honest fallback, still a complete sentence, still quality-checked.
    text = "The footage is on screen, but the exact beat is not clear from the notes we have."
    if _comment_usable(text, account):
        used.add(g.normalize_for_similarity(text))
        return text
    raise RuntimeError(f"make_comment could not build a clean comment for {post_key}")


_FOLLOWUP_STEMS = [
    "What would you have done here?",
    "Are you staying or bailing on this one?",
    "Would you make the same move?",
    "Be honest, are you trying this yourself?",
    "Do you ride this out or back off?",
    "What's your first move in this spot?",
    "You hopping in or watching from the sidewalk?",
    "Would you have called that the same way?",
    "Are you rewinding this one or keeping it moving?",
    "What do you think happens next?",
]


def make_follow_up_comment(account: str, post_key: str, caption_comment: str, used: set[str],
                           *, streamer: str = "", scene: str = "", quote: str = "",
                           step0: int = 0) -> str:
    """A short conversation-starting line about the same clip, never a copy of the caption."""
    streamer = clean_text(streamer)
    scene = clean_text(scene)
    quote = clean_text(quote).strip(" \"'")
    options = list(_FOLLOWUP_STEMS)
    if scene:
        options.append(f"Would you walk into this {scene}?")
        options.append(f"You taking this {scene} or sitting it out?")
    if streamer:
        options.append(f"Would you have done that the way {streamer} did?")
        options.append(f"You riding with {streamer} on this one?")
    if quote:
        options.append("Would you have said that out loud too?")
    seed = _stable_seed(post_key, account, "fuc", caption_comment) + step0
    n = len(options)
    for step in range(n * 3):
        text = options[(seed + step) % n]
        if not _comment_usable(text, account):
            continue
        if g.followup_comment_problems(caption_comment, text):
            continue
        norm = g.normalize_for_similarity(text)
        if not norm or norm in used:
            continue
        used.add(norm)
        return text
    raise RuntimeError(f"make_follow_up_comment could not build a clean follow-up for {post_key}")


