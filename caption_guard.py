"""caption_guard: the ONE final chokepoint for every caption, title and post text.

HARD CONSTRAINT (Ymairis, Nov 26 2026): no clip numbers, no sequence numbers and no file
references in any caption, title or post text on any gaming account.

Everything that finalizes a caption or builds a HighLevel create-post / edit-post payload
MUST go through this module:

    guard_text(...)            check loose text fields, raise CaptionBlocked on a match
    guard_post_body(...)       check a create-post / edit-post body (summary, titles, comments)
    write_guarded_payload(...) the only way to write a create-post / edit-post payload file
    guard_hl_call(...)         check a full execute_operation call before it is sent

On a violation the item is appended to caption_fixes/blocked_captions.json and
CaptionBlocked is raised. Nothing is ever sent from a blocked item.

Real hashtags (#GTA6, #PS5, #GTA6Clips) and "GTA 6" are never flagged.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT = Path(__file__).resolve().parent
BLOCKED_PATH = PROJECT / "caption_fixes" / "blocked_captions.json"

# The user's required pattern, verbatim.
USER_PATTERN = re.compile(r"clip\s*#?\d+|#\d+\b|\(\s*#?\d+\s*\)", re.I)

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_pattern", USER_PATTERN),
    ("clip_number", re.compile(r"\bclip\s*[#.:\-]?\s*\d+", re.I)),
    ("clip_glued", re.compile(r"clip\d+", re.I)),
    ("hash_number", re.compile(r"(?<![A-Za-z0-9_])#\s?\d+\b")),
    ("paren_number", re.compile(r"\(\s*#?\d+\s*\)")),
    ("episode", re.compile(r"\b(?:ep|episode)\.?\s*#?\d+\b", re.I)),
    ("part", re.compile(r"\b(?:part|pt)\.?\s*#?\d+\b", re.I)),
    ("volume", re.compile(r"\b(?:vol|volume)\.?\s*#?\d+\b", re.I)),
    ("split", re.compile(r"\bsplit\s*#?\d+\b", re.I)),
    ("ranking", re.compile(r"\b(?:top\s*\d+|no\.\s*\d+|number\s+\d+|nr\.?\s*\d+)\b", re.I)),
    ("timestamp_name", re.compile(r"\b\d{1,3}h\d{1,2}m\d{1,2}s\b", re.I)),
    ("vod_timestamp", re.compile(r"\b(?:vod|stream|video|clip)?\s*(?:mark|timestamp|time\s*stamp|timecode)\b\s*[:\-@]?\s*\d{1,3}:\d{2}(?::\d{2})?", re.I)),
    ("clock_timestamp", re.compile(r"(?<![\d:])\d{1,3}:\d{2}:\d{2}(?![\d:])")),
    ("at_timestamp", re.compile(r"\b(?:at|@)\s*\d{1,3}:\d{2}(?::\d{2})?\s*(?:in|into|of|on)\b", re.I)),
    # Stream-position phrases (Ymairis, Nov 28 2026 10:57 PM ET): "59 min into the stream", "3h 19m in",
    # "Timestamp: 28 min into the VOD", "At 25 min into the stream", "Found 21 min into the stream".
    ("min_into", re.compile(r"\b\d{1,3}\s*(?:m|min|mins|minutes?)\s+(?:in|into)\b", re.I)),
    ("hm_in", re.compile(r"\b\d{1,2}\s*h(?:rs?|ours?)?\s*\d{1,2}\s*m(?:in|ins|inutes?)?\s+(?:in|into)\b", re.I)),
    ("into_stream", re.compile(r"\binto\s+(?:the\s+|his\s+|her\s+|their\s+)?(?:live\s*)?(?:stream|vod|broadcast|livestream)\b", re.I)),
    ("timestamp_label", re.compile(r"\btime\s*-?\s*stamp\s*:", re.I)),
    ("file_extension", re.compile(r"\.(?:mp4|mov|m4v|webm|mkv|avi|png|jpe?g|gif|json|csv)\b", re.I)),
    ("file_token", re.compile(r"\$file:", re.I)),
    ("workspace_path", re.compile(r"/workspace/|/home/box/|/cursor/stores/", re.I)),
    ("file_url", re.compile(r"files\.leadconnectorhq\.com|\bfile/[0-9a-f]{20,}", re.I)),
)

# Per-platform hashtag caps (Ymairis, Nov 26 2026): YouTube 3-8, Instagram 5-10, TikTok 3-6.
HASHTAG_CAPS: dict[str, tuple[int, int]] = {
    "youtube": (3, 8),
    "instagram": (5, 10),
    "tiktok": (3, 6),
}
YT_TITLE_MAX = 69  # "under 70 characters"
IG_HASHTAG_MAX = 10
IG_ACCOUNTS = {"sample_clips_ig", "sample_vault_ig"}

_HASHTAG = re.compile(r"(?<![A-Za-z0-9_])#[A-Za-z][A-Za-z0-9_]*")
_PLATFORM_OF_ACCOUNT = {
    "sample_clips_ig": "instagram", "sample_vault_ig": "instagram", "@sample_clips_tt": "tiktok",
    "@sample_vault_tt": "tiktok", "@sample_shorts_yt": "youtube", "@sample_replay_yt": "youtube",
}


class CaptionBlocked(ValueError):
    """A caption, title or post text broke the hard constraint. Never send it."""

    def __init__(self, message: str, violations: list[dict[str, str]]):
        super().__init__(message)
        self.violations = violations


def find_violations(text: str | None) -> list[dict[str, str]]:
    """Every rule that matches text. Empty list means clean."""
    if text is None:
        return []
    out: list[dict[str, str]] = []
    for name, pat in RULES:
        for m in pat.finditer(text):
            out.append({"rule": name, "match": m.group(0)})
    return out


def is_clean(text: str | None) -> bool:
    return not find_violations(text)


def hashtags(text: str) -> list[str]:
    return _HASHTAG.findall(text or "")


def platform_for(account: str) -> str | None:
    return _PLATFORM_OF_ACCOUNT.get(account)


def shape_problems(platform: str, summary: str, title: str | None = None) -> list[str]:
    """Viral-shape checks: a hook line exists, hashtag count within cap, YT title shape."""
    problems: list[str] = []
    if not summary or not summary.strip():
        return ["empty summary"]
    lines = [ln for ln in summary.split("\n")]
    body = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if len(body) < 2:
        problems.append("needs a hook line plus an engagement line")
    elif len(body[0].strip()) < 8:
        problems.append("hook line too short")
    tags = hashtags(summary)
    lo, hi = HASHTAG_CAPS[platform]
    if not lo <= len(tags) <= hi:
        problems.append(f"{len(tags)} hashtags, {platform} wants {lo}-{hi}")
    if len({t.lower() for t in tags}) != len(tags):
        problems.append("duplicate hashtags")
    if lines and lines[-1].strip() and not lines[-1].strip().startswith("#"):
        problems.append("hashtags must be the last line")
    if platform == "youtube":
        if not title or not title.strip():
            problems.append("youtube title missing")
        else:
            if len(title) > YT_TITLE_MAX:
                problems.append(f"youtube title {len(title)} chars, max {YT_TITLE_MAX}")
            if not title.rstrip().endswith("| GTA 6"):
                problems.append("youtube title must end with '| GTA 6'")
    return problems


def _record_blocked(item: dict[str, Any]) -> None:
    BLOCKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(BLOCKED_PATH.read_text())
        if not isinstance(data, list):
            data = []
    except (FileNotFoundError, json.JSONDecodeError):
        data = []
    item = dict(item, blocked_at=datetime.now(timezone.utc).isoformat())
    data.append(item)
    fd, tmp = tempfile.mkstemp(dir=str(BLOCKED_PATH.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, BLOCKED_PATH)


def guard_text(fields: dict[str, str | None], *, post_id: str = "", account: str = "",
               context: str = "", record: bool = True) -> None:
    """Raise CaptionBlocked if any named field is empty, has numbers, file references, or flag-prone wording."""
    violations: list[dict[str, str]] = []
    for name, text in fields.items():
        if text is None:
            continue
        if name in ("summary", "title") and not text.strip():
            violations.append({"field": name, "rule": "empty", "match": ""})
        for v in find_violations(text):
            violations.append({"field": name, **v})
        for m in moderation_problems(text):
            violations.append({"field": name, "rule": "moderation", "match": m})
    if violations:
        if record:
            _record_blocked({"post_id": post_id, "account": account, "context": context,
                             "fields": {k: v for k, v in fields.items() if v is not None},
                             "violations": violations})
        raise CaptionBlocked(f"blocked caption {post_id or ''}: {violations[:4]}", violations)


def text_fields_of_body(body: dict[str, Any]) -> dict[str, str | None]:
    """Every caption-like text in a create-post / edit-post body."""
    fields: dict[str, str | None] = {"summary": body.get("summary")}
    yt = body.get("youtubePostDetails") or {}
    tt = body.get("tiktokPostDetails") or {}
    fields["youtube_title"] = yt.get("title") if isinstance(yt, dict) else None
    fields["tiktok_photoTitle"] = tt.get("photoTitle") if isinstance(tt, dict) else None
    fields["followUpComment"] = body.get("followUpComment")
    for i, m in enumerate(body.get("media") or []):
        if isinstance(m, dict) and m.get("caption"):
            fields[f"media[{i}].caption"] = m["caption"]
    return fields


def nudity_problems(body: dict[str, Any], *, operation_id: str = "edit-post") -> list[str]:
    """Nudity / suggestive-content preflight (gates/nudity_gate.py, added Dec 3 2026).

    Always: suggestive caption words, and any media whose registry verdict is BLOCK or REVIEW.
    create-post (new content): media that was never scanned is also a problem (fail closed) -
    run `python3 gates/nudity_gate.py scan <url-or-file>` first. NUDITY_GATE_STRICT=1 makes
    edit-post strict too. Human-cleared files live in gates/nudity_cleared.json."""
    import sys as _sys
    gates_dir = str(PROJECT / "gates")
    if gates_dir not in _sys.path:
        _sys.path.insert(0, gates_dir)
    import nudity_gate  # noqa: WPS433  (lazy: keeps caption_guard importable without the gate deps)
    return nudity_gate.check_payload_static(body, strict=(operation_id == "create-post"))


def is_status_to_draft(body: dict[str, Any], *, operation_id: str = "edit-post") -> bool:
    """Safe-direction exception (Dec 3 2026): an edit-post that only moves a post off the schedule into draft.

    Allowed only when status is set to draft and caption/time fields are omitted, so they stay unchanged.
    Does not apply to create-post, to scheduled/published edits, or to a draft edit that also sends a new
    caption, comment or scheduleDate. Media may be re-sent unchanged. Nudity-blocked media is otherwise
    still refused — this is the one way to pull a flagged post without deleting it."""
    if operation_id != "edit-post":
        return False
    if (body.get("status") or "") != "draft":
        return False
    if "summary" in body or "followUpComment" in body or "scheduleDate" in body:
        return False
    return True


def guard_post_body(body: dict[str, Any], *, post_id: str = "", account: str = "",
                    context: str = "", operation_id: str = "edit-post") -> None:
    if is_status_to_draft(body, operation_id=operation_id):
        fields = {k: v for k, v in text_fields_of_body(body).items() if v}
        if fields:
            guard_text(fields, post_id=post_id, account=account, context=context)
        return
    if "summary" not in body and "youtubePostDetails" not in body:
        raise CaptionBlocked("post body has no caption fields to check", [{"rule": "no_caption_fields"}])
    fields = text_fields_of_body(body)
    if body.get("instagramPostDetails") or str(account) in IG_ACCOUNTS:
        n = len(hashtags(body.get("summary") or ""))
        if n > IG_HASHTAG_MAX:
            v = [{"field": "summary", "rule": "ig_hashtags_over_10", "match": f"{n} hashtags"}]
            _record_blocked({"post_id": post_id, "account": account, "context": context,
                             "fields": {"summary": body.get("summary")}, "violations": v})
            raise CaptionBlocked(f"blocked caption {post_id or ''}: {v}", v)
    if not (body.get("summary") or "").strip():
        guard_text({"summary": body.get("summary") or ""}, post_id=post_id, account=account, context=context)
    guard_text(fields, post_id=post_id, account=account, context=context)
    nud = nudity_problems(body, operation_id=operation_id)
    if nud:
        v = [{"field": "media/summary", "rule": "nudity_gate", "match": m} for m in nud]
        _record_blocked({"post_id": post_id, "account": account, "context": context,
                         "fields": {"summary": body.get("summary")}, "violations": v})
        raise CaptionBlocked(f"blocked by nudity gate {post_id or ''}: {nud[:3]}", v)


def guard_hl_call(operation_id: str, params: dict[str, Any], *, context: str = "") -> None:
    """Check a whole execute_operation call. Only create-post / edit-post carry captions."""
    if operation_id not in ("create-post", "edit-post"):
        return
    body = params.get("body", params)
    pid = (params.get("path") or {}).get("id", "") if isinstance(params.get("path"), dict) else ""
    guard_post_body(body, post_id=pid, context=context or operation_id, operation_id=operation_id)


def write_guarded_payload(path: str | os.PathLike[str], params: dict[str, Any], *,
                          operation_id: str = "edit-post", post_id: str = "", account: str = "",
                          context: str = "") -> Path:
    """THE only way to write a create-post / edit-post payload file. Writes only if clean."""
    body = params.get("body", params)
    pid = post_id or ((params.get("path") or {}).get("id", "") if isinstance(params.get("path"), dict) else "")
    guard_post_body(body, post_id=pid, account=account, context=context or operation_id, operation_id=operation_id)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(params, ensure_ascii=False))
    return p


def check_payload_file(path: str | os.PathLike[str]) -> None:
    """Re-check a payload file right before it is sent (belt and braces)."""
    params = json.loads(Path(path).read_text())
    guard_post_body(params.get("body", params), post_id=Path(path).stem, context="pre-send recheck")


def strip_numbers(text: str) -> str:
    """Deterministically remove clip / sequence numbers and file references, then tidy."""
    s = text
    s = re.sub(r"\s*[—–-]\s*(?:clip\s*#?\s*\d+|(?:top\s*\d+|split|highlight|part)\s*#?\s*\d*)\s*(?=\||$|\n)", " ", s, flags=re.I | re.M)
    s = re.sub(r"\s*\(\s*(?:clip|part|ep|episode|top\s*\d*|split)?\s*#?\s*\d+\s*\)", "", s, flags=re.I)
    s = re.sub(r"\s*[—–-]\s*(?:clip|part|ep|episode|split)\s*#?\s*\d+", "", s, flags=re.I)
    for name, pat in RULES:
        if name in ("user_pattern", "clip_number", "clip_glued", "hash_number", "paren_number",
                    "episode", "part", "volume", "split", "timestamp_name", "vod_timestamp", "clock_timestamp", "at_timestamp", "file_extension",
                    "timestamp_label",
                    "file_token", "workspace_path", "file_url"):
            s = pat.sub("", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\s+\|", " |", s)
    s = re.sub(r"\|\s*\|", "|", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# --- GTA 6 hashtag focus and comment uniqueness (Ymairis, Nov 29 2026, 12:37 AM ET) ---
# Every hashtag on upcoming gaming posts must be GTA 6 specific. Generic gaming tags
# (#gaming, #gamer, #ps5, #fyp, #shorts, #reels, #gta) are not allowed on new hook/hashtag
# plans. These helpers are opt-in: they are NOT wired into guard_post_body, so the in-flight
# fix1128 caption job is not blocked. Apply-time and plan validation must call them.

# A tag is GTA 6-focused only if its body names the game or a GTA 6 setting.
_GTA6_FOCUS_NEEDLES = (
    "gta6", "gtavi", "grandtheftauto6", "grandtheftautovi", "vicecity", "leonida",
)
# Extra denylist (case-insensitive, without '#'). Kept even if a needle is accidentally added.
GENERIC_HASHTAGS = frozenset({
    "gaming", "gamer", "ps5", "xbox", "gameplay", "reels", "shorts", "fyp", "foryou",
    "foryoupage", "twitchclips", "twitch", "videogames", "videogame", "instagaming",
    "gamingcommunity", "gamingclips", "gamingmoments", "gamingreels", "gameedit",
    "gamingedits", "streamerclips", "streamermoments", "streamhighlights",
    "twitchhighlights", "clipoftheday", "funnygaming", "nextgengaming", "rockstargames",
    "gta", "gameplayrj",
})

# Instagram's own post cap reported Nov 2026 is 5. Standing project cap stays 5-10 in
# HASHTAG_CAPS so existing generators keep passing; hook plans use this tighter ceiling.
IG_PLATFORM_HASHTAG_MAX = 5
TT_COMMENT_MAX = 150
NUMBERED_LINE = re.compile(r"^\s*(?:\d+\s*[\.\)\:\-]\s+|#\s*\d+\b)")
_NEAR_DUP_RATIO = 0.85
_NORM_KEEP = re.compile(r"[a-z0-9]+")


def normalize_for_similarity(text: str | None) -> str:
    """Lowercase alphanumeric tokens only, for duplicate / near-duplicate checks."""
    if not text:
        return ""
    return " ".join(_NORM_KEEP.findall(text.lower()))


def is_gta6_focused_hashtag(tag: str) -> bool:
    """True only when a hashtag is about GTA 6 (the game or a GTA 6 setting)."""
    body = (tag or "").strip().lstrip("#").lower()
    if not body or body in GENERIC_HASHTAGS:
        return False
    return any(needle in body for needle in _GTA6_FOCUS_NEEDLES)


def hashtag_focus_problems(text_or_tags: str | Iterable[str]) -> list[str]:
    """List generic or off-topic hashtags. Empty list means every tag is GTA 6 specific."""
    if isinstance(text_or_tags, str):
        tags = hashtags(text_or_tags)
    else:
        tags = [t if str(t).startswith("#") else f"#{t}" for t in text_or_tags]
    problems: list[str] = []
    for t in tags:
        if not is_gta6_focused_hashtag(t):
            problems.append(t)
    return problems


def numbered_line_problems(text: str | None) -> list[str]:
    """Flag lines that open with a list number (1. / 2) / #3)."""
    if not text:
        return []
    hits: list[str] = []
    for ln in text.splitlines():
        if NUMBERED_LINE.search(ln):
            hits.append(ln.strip())
    return hits


def _shingles(norm: str, size: int = 5) -> set[str]:
    toks = norm.split()
    if len(toks) < size:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + size]) for i in range(len(toks) - size + 1)}


def comment_uniqueness_problems(
    comments: Iterable[tuple[str, str]],
    *,
    ratio: float = _NEAR_DUP_RATIO,
) -> list[dict[str, str]]:
    """Find exact and near-duplicate comments.

    `comments` is an iterable of (id, text). A hit is returned for the later id.
    Near-duplicates use a SequenceMatcher ratio on normalized text, compared only
    when they share a 5-word shingle so a full queue stays tractable.
    """
    from difflib import SequenceMatcher

    rows: list[tuple[str, str, str]] = []
    seen_exact: dict[str, str] = {}
    problems: list[dict[str, str]] = []
    for cid, raw in comments:
        norm = normalize_for_similarity(raw)
        if not norm:
            problems.append({"id": cid, "kind": "empty", "other": "", "score": "0"})
            continue
        if norm in seen_exact:
            problems.append({"id": cid, "kind": "exact", "other": seen_exact[norm], "score": "1"})
            continue
        seen_exact[norm] = cid
        rows.append((cid, raw, norm))

    shingle_index: dict[str, list[tuple[str, str]]] = {}
    for cid, _raw, norm in rows:
        for sh in _shingles(norm):
            shingle_index.setdefault(sh, []).append((cid, norm))
    # Common boilerplate shingles ("in this gta 6") would otherwise force a
    # quadratic compare across the whole queue. Near-dups still share rarer shingles.
    rare = {sh: posts for sh, posts in shingle_index.items() if len(posts) <= 12}

    checked: set[tuple[str, str]] = set()
    flagged: set[str] = set()
    for sh, posts in rare.items():
        for i, (cid, norm) in enumerate(posts):
            if cid in flagged:
                continue
            for oid, onorm in posts[:i]:
                if oid in flagged:
                    continue
                pair = (cid, oid) if cid < oid else (oid, cid)
                if pair in checked:
                    continue
                checked.add(pair)
                score = SequenceMatcher(None, norm, onorm).ratio()
                if score >= ratio:
                    problems.append({
                        "id": cid, "kind": "near", "other": oid, "score": f"{score:.3f}",
                    })
                    flagged.add(cid)
                    break
    return problems

# Phrases the 2026-11-29 hook generator used as comment openers / splices.
# These produce templated, vague captions and must not be generated again.
CAPTION_TEMPLATE_PHRASES = (
    "the vault note is",
    "vault viewing:",
    "the frame to watch is",
    "the play lands on",
    "the play is already over",
    "the spectacle is",
    "the moment is",
    "the viral beat is",
    "real talk it's",
    "real talk its",
    "the point of this one is",
    "the moment that matters is",
    "the sendable beat is",
    "the punch of this one is",
    "the drop is the line",
    "the filed beat is",
    "the shelf pick is",
    "the cut to watch is",
    "the beat i keep is",
    "i keep rewatching the reaction at the turn",
    "held onto the follow-through",
    "watch the play on",
    "the shot that matters is",
    "don't blink on",
    "the face here is",
    "leonida shows the silence",
    "logged this around",
)

_TRAILING_FUNCTION_WORD = re.compile(
    r"\b(the|a|an|and|or|of|to|in|for|with|on|at|by|from|into|than|then|"
    r"this|that|its|it's|is|are|was|were|be|as|if|but|so)\.\s*$",
    re.I,
)
_EM_DASH_TRAILER = re.compile(r"[—–]\s*\.?$")
_EM_DASH_SPLICE = re.compile(r"\s[—–]\s")


def caption_quality_problems(text: str | None) -> list[str]:
    """Reject em-dash trailers, clipped endings, and the old template phrases.

    These checks are for generated hooks / comments. They are opt-in and are not
    wired into guard_post_body, so older in-flight caption jobs are unchanged.
    """
    if text is None or not str(text).strip():
        return ["empty"]
    raw = str(text)
    problems: list[str] = []
    if _EM_DASH_TRAILER.search(raw.strip()) or raw.strip().endswith(("—", "–", "—.", "–.")):
        problems.append("em-dash trailer")
    if _EM_DASH_SPLICE.search(raw) or ("—" in raw) or ("–" in raw):
        if "em-dash trailer" not in problems:
            problems.append("em-dash splice")
    if _TRAILING_FUNCTION_WORD.search(raw.strip()):
        problems.append("truncated ending")
    # A hanging hyphen or dash after a word, with little or nothing after it.
    if re.search(r"\s[-—–]\s*\.?$", raw.strip()):
        problems.append("truncated ending")
    low = raw.lower()
    for phrase in CAPTION_TEMPLATE_PHRASES:
        if phrase in low:
            problems.append(f"template phrase: {phrase}")
            break
    if "this streamer" in low:
        problems.append("this streamer")
    return problems


def followup_comment_problems(caption_comment: str | None, follow_up: str | None) -> list[str]:
    """The first comment must be a different, short line, not a copy of the caption."""
    problems: list[str] = []
    if follow_up is None or not str(follow_up).strip():
        return ["empty follow-up"]
    fu = str(follow_up).strip()
    cap = (caption_comment or "").strip()
    problems.extend(caption_quality_problems(fu))
    if not cap:
        return problems
    if normalize_for_similarity(fu) == normalize_for_similarity(cap):
        problems.append("follow-up copies the caption comment")
    elif cap.lower() in fu.lower() or fu.lower() in cap.lower():
        # Exact containment of a long caption body is still a copy.
        if len(normalize_for_similarity(fu).split()) >= 8:
            problems.append("follow-up copies the caption comment")
    return problems

# Moderation-safety list (Ymairis, Nov 29 2026): keep scheduled GTA 6 captions
# accurate but advertiser-safe. Applied to captions, titles, and comments.
# "shooting range" is allowed so a range scene can be named; bare "shoot" is not.
MODERATION_WORDS = frozenset({
    # profanity
    "shit", "shits", "shitty", "bullshit", "fuck", "fucking", "fucked", "fucker",
    "fucks", "bitch", "bitches", "asshole", "assholes", "ass", "bastard",
    "bastards", "crap", "piss", "pissed", "dick", "dicks", "cock", "cocks",
    "pussy", "slut", "sluts", "whore", "whores", "cunt", "cunts",
    "motherfucker", "motherfuckers",
    # slurs
    "nigger", "niggers", "nigga", "niggas", "fag", "fags", "faggot", "faggots",
    "retard", "retarded", "retards", "tranny",
    # crime / weapon words likely to trip platform filters
    "gun", "guns", "pistol", "pistols", "smg", "rifle", "rifles", "shotgun",
    "shotguns", "rob", "robs", "robbed", "robbing", "robbery", "robber",
    "robbers", "steal", "steals", "stole", "stolen", "stealing", "jacking",
    "carjack", "carjacking", "carjacked", "murder", "murdered", "murdering",
    "murderer", "shoot",
})

MODERATION_PHRASES = (
    "dumping rounds",
    "dump rounds",
    "dumped rounds",
    "gun out",
    "opens fire",
    "open fire",
    "opening fire",
    "opened fire",
)

# Phrases that may contain a flagged token but are acceptable scene names.
MODERATION_ALLOWED_PHRASES = (
    "shooting range",
)

_MOD_WORD_RE = re.compile(r"[A-Za-z']+")


def _mask_allowed_moderation_phrases(text: str) -> str:
    masked = text
    for phrase in MODERATION_ALLOWED_PHRASES:
        masked = re.sub(re.escape(phrase), lambda m: " " * len(m.group(0)), masked, flags=re.I)
    return masked


def moderation_problems(text: str | None) -> list[str]:
    """Flag profanity, slurs, and wording likely to trip platform moderation.

    Returns human-readable matches. An empty list means the text is clear.
    """
    if text is None or not str(text).strip():
        return []
    raw = str(text)
    masked = _mask_allowed_moderation_phrases(raw)
    problems: list[str] = []
    low = masked.lower()
    for phrase in MODERATION_PHRASES:
        if phrase in low:
            problems.append(f"moderation phrase: {phrase}")
    seen = set()
    for m in _MOD_WORD_RE.finditer(masked):
        word = m.group(0).lower().strip("'")
        if word in MODERATION_WORDS and word not in seen:
            seen.add(word)
            problems.append(f"moderation word: {word}")
    return problems


def soften_for_moderation(text: str | None) -> str:
    """Keep only already-safe sentences. If a quote is all flagged, drop it rather than leaving a hole."""
    if not text:
        return ""
    raw = str(text).strip()
    if not moderation_problems(raw):
        return raw
    parts = re.split(r"(?<=[.!?])\s+", raw)
    kept = [p.strip() for p in parts if p.strip() and not moderation_problems(p)]
    out = " ".join(kept).strip()
    if out and not moderation_problems(out):
        return out
    return ""
