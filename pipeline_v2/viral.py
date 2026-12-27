"""Viral caption shape shared by every generator and by the HighLevel caption fixer.

Shape (Ymairis, Nov 26 2026):
    <hook: streamer or scene name first>
    <one engagement line: question / reaction / comment prompt>

    <credit line, kept>

    <hashtags: high-volume + niche, varied per account, capped per platform>

YouTube titles: hook + streamer name + "| GTA 6", under 70 characters.
No clip numbers, sequence numbers or file references anywhere (see caption_guard).
Everything is deterministic: the same (seed, account) always gives the same text.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))
import caption_guard as guard  # noqa: E402  (single chokepoint module)

SCENE_NOTES_PATH = Path(__file__).resolve().parent.parent / "scene_notes.json"

PLATFORM = {
    "sample_clips_ig": "instagram", "sample_vault_ig": "instagram", "@sample_clips_tt": "tiktok",
    "@sample_vault_tt": "tiktok", "@sample_shorts_yt": "youtube", "@sample_replay_yt": "youtube",
}

# --- hashtags: (always-on high volume, always-on niche, rotating pool, how many rotating) -----------
TAGS = {
    "sample_clips_ig": (("#GTA6", "#GTAVI", "#Reels"), ("#GTA6Clips", "#ViceCity"),
                   ("#GamingReels", "#StreamerMoments", "#TwitchClips", "#Leonida", "#GamingClips"), 2),
    "sample_vault_ig": (("#GTA6", "#GTAVI", "#Reels"), ("#GTAVault", "#Leonida", "#GTA6Archive"),
                   ("#GTA6Lore", "#ViceCityVibes", "#GTA6Theories", "#GTA6Moments", "#VaultClips"), 2),
    "@sample_clips_tt": (("#GTA6", "#fyp"), ("#GTA6Clips",),
                     ("#StreamerReactions", "#GamingTok", "#ViceCity", "#GTAVI", "#TwitchClips"), 2),
    "@sample_vault_tt": (("#GTA6", "#fyp"), ("#Leonida", "#GTA6Vault"),
                  ("#ViceCity", "#GTA6Discoveries", "#GrandTheftAuto6", "#StreamClips"), 1),
    "@sample_shorts_yt": (("#GTA6", "#Shorts", "#PS5"), ("#GTA6Clips",),
                    ("#NextGenGaming", "#GTAVI", "#GamingShorts", "#GTA6Reactions"), 2),
    "@sample_replay_yt": (("#GTA6", "#shorts", "#ViceCity"), ("#Leonida",),
                      ("#GTA6Launch", "#StreamerMoments", "#YTShorts", "#GTA6Highlights"), 2),
}

# --- hooks (streamer name is the hook). {n} = streamer name. No digits in any pool. ---------------
HOOKS = {
    "sample_clips_ig": ("{n} just lost it in Vice City 💀", "Nobody was ready for {n} in GTA 6 😭",
                   "{n} broke the lobby in Leonida 🔥", "Wait for {n}'s reaction 💀",
                   "{n} in GTA 6 is WILD 💥", "{n} really pulled this off 🤯"),
    "sample_vault_ig": ("From the Vault: {n} in Vice City 📼", "Vault cut: {n} in Leonida 🗂️",
                   "Inside the GTA 6 Vault: {n} 🌴", "Vault pick: {n} caught this 📼",
                   "Archived Leonida moment: {n} 🌃", "Filed under favorites: {n} in GTA 6 💾"),
    "@sample_clips_tt": ("{n} couldn't believe this in GTA 6 😳", "Wait for {n}'s face 😭",
                     "POV: {n} finds the wildest spot in Leonida 🎮", "{n} caught the wildest GTA moment ⚡",
                     "{n} lost it right here 😳", "{n} did NOT expect this in GTA 6 💀"),
    "@sample_vault_tt": ("Vault find: {n} in Vice City 📼", "Rare stream clip: {n} in Leonida 🎥",
                  "Saved to the vault: {n} in GTA 6 💾", "Leonida log: {n} spots something wild 🌴",
                  "Vault archive: {n} in Vice City 🗂️", "Found in the stream vault: {n} 👀"),
    "@sample_shorts_yt": ("{n} went crazy in GTA 6 🎮", "How did {n} survive this? 😳",
                    "{n} locked in for this one 🏆", "{n} on next-gen hype 🔥",
                    "{n} just broke Vice City 💥", "Wait for it: {n} in GTA 6 👀"),
    "@sample_replay_yt": ("{n} in Leonida hits different 🔁", "You have to watch {n} twice 🔁",
                      "{n} turned this into a movie 🎬", "Peak {n} energy ⚡",
                      "{n}'s wildest GTA moment 🔁", "Replay this {n} moment 🔁"),
}
HOOKS_NAMELESS = {
    "sample_clips_ig": ("This Vice City moment came out of nowhere 😳", "Leonida never looked this good 🌴",
                   "Nobody was ready for this GTA 6 moment 💀"),
    "sample_vault_ig": ("From the Vault: a Vice City moment worth saving 📼", "Vault cut: Leonida after dark 🌃",
                   "Archived Leonida moment 🗂️"),
    "@sample_clips_tt": ("POV: you find the wildest spot in Leonida 🎮", "This GTA 6 moment came out of nowhere 😳",
                     "Wait for the end of this one 😭"),
    "@sample_vault_tt": ("Vault find: Vice City after dark 📼", "Rare stream clip from Leonida 🎥",
                  "Saved to the vault: a wild Leonida moment 💾"),
    "@sample_shorts_yt": ("This GTA 6 moment went crazy 🎮", "How did this even happen? 😳", "Wait for it: Vice City chaos 👀"),
    "@sample_replay_yt": ("This Leonida moment hits different 🔁", "You have to watch this twice 🔁",
                      "A Vice City moment worth replaying 🎬"),
}

# --- one engagement line (question / reaction / comment prompt). Streamer-specific, never invented
#     events. A scene note (real transcript / OCR text) overrides these. -----------------------------
ENGAGE = {
    "sample_clips_ig": ("Real or fake reaction? Tell me below 💬", "Would you survive this in Vice City? 👇",
                   "Send this to your duo 👇", "Rate {n}'s reaction out of ten 👇",
                   "Did you see that coming? 💬", "What would you have done here? 👇"),
    "sample_vault_ig": ("What's your Vice City favorite so far? 👇", "Which clip belongs in the vault next? 👇",
                   "Save this one for launch day 🔖", "Tell us what you spotted 👇",
                   "Comment the next streamer to archive 👇", "Would this make your top picks? 💬"),
    "@sample_clips_tt": ("Drop who we should clip next 👇", "Tag someone who plays like this 👇",
                     "Rate {n}'s reaction out of ten 👀", "Wait till the end, then comment your reaction 👀",
                     "Real or staged? Fight in the comments 💬", "Would you pull this off? 👇"),
    "@sample_vault_tt": ("Follow for more Leonida vault clips 📼", "Save this for launch hype and drop your take 👇",
                  "Which streamer should we vault next? 👇", "Comment your favorite Vice City find 👇",
                  "More Vice City stream finds every day, follow along 🌴", "What did you spot first? 👀"),
    "@sample_shorts_yt": ("Comment your rating out of ten 👇", "Would you pull this off or fold? 👇",
                    "Sub if you're grinding day one 🎮", "Real or fake reaction? Tell me below 💬",
                    "What do you think happens next? 👇", "Who wins this one? 👇"),
    "@sample_replay_yt": ("Comment if you replayed it 🔁", "Drop the moment that got you 👇",
                      "Subscribe for daily Leonida drops 🔔", "Did you watch it twice? 🔁",
                      "Who should we clip next? 👇", "Rewind it and tell me what you saw 👇"),
}
ENGAGE_NAMELESS = {
    a: tuple(x for x in v if "{n}" not in x) for a, v in ENGAGE.items()
}

# --- YouTube titles: hook, then streamer name, then | GTA 6. Under 70 chars, no numbers. ---------------
YT_TITLES = {
    "@sample_shorts_yt": ("Wait For It… {n} 😳 | GTA 6", "{n} Lost It In Vice City 💀 | GTA 6",
                    "Nobody Saw This Coming: {n} 😭 | GTA 6", "{n} Just Did THIS In Leonida 🔥 | GTA 6",
                    "How Did {n} Survive This? 😳 | GTA 6", "{n} Broke Vice City 💥 | GTA 6"),
    "@sample_replay_yt": ("Watch {n} Twice 🔁 | GTA 6", "{n} In Leonida Hits Different 🔁 | GTA 6",
                      "{n} Turned This Into A Movie 🎬 | GTA 6", "Peak {n} Energy ⚡ | GTA 6",
                      "{n}'s Wildest GTA Moment 🔁 | GTA 6", "Replay This {n} Moment 🔁 | GTA 6"),
}
YT_TITLES_NAMELESS = {
    "@sample_shorts_yt": ("Wait For It: Vice City Chaos 😳 | GTA 6", "How Did This Even Happen? 😳 | GTA 6",
                    "This Vice City Moment Went Crazy 🔥 | GTA 6"),
    "@sample_replay_yt": ("Watch This Leonida Moment Twice 🔁 | GTA 6", "Vice City After Dark Hits Different 🔁 | GTA 6",
                      "A Vice City Moment Worth Replaying 🎬 | GTA 6"),
}


def seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("::".join(parts).encode()).digest()[:8], "big")


def _pick(options: tuple[str, ...], s: int) -> str:
    return options[s % len(options)]


def tag_for_name(name: str | None, creator_tag: str | None = None) -> str | None:
    if creator_tag:
        return "#" + re.sub(r"[^A-Za-z0-9_]", "", creator_tag)
    if not name:
        return None
    t = re.sub(r"[^A-Za-z0-9_]", "", name)
    return f"#{t}" if t and not t.isdigit() and not t[0].isdigit() else None


def build_hashtags(account: str, name: str | None, seed_key: str, creator_tag: str | None = None) -> list[str]:
    high, niche, rotating, k = TAGS[account]
    plat = PLATFORM[account]
    lo, hi = guard.HASHTAG_CAPS[plat]
    s = seed(seed_key, account, "tags")
    pool = list(rotating)
    chosen = [pool[(s + i * 3) % len(pool)] for i in range(len(pool))]
    out: list[str] = []

    def add(t: str | None) -> None:
        if t and t.lower() not in {x.lower() for x in out}:
            out.append(t)

    for t in high:
        add(t)
    add(tag_for_name(name, creator_tag))
    for t in niche:
        add(t)
    for t in chosen:
        if len(out) >= min(hi, len(high) + len(niche) + 1 + k + (0 if name else 1)):
            break
        add(t)
    for t in chosen:  # always reach the minimum
        if len(out) >= lo:
            break
        add(t)
    return out[:hi]


def load_scene_notes() -> list[dict]:
    try:
        return json.loads(SCENE_NOTES_PATH.read_text())["clips"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return []


def scene_for(media_name: str | None) -> dict | None:
    """Real transcript / OCR based notes for a clip, matched by media file name."""
    if not media_name:
        return None
    for note in load_scene_notes():
        if re.search(note["match"], media_name, re.I):
            return note
    return None


# --- auto scenes: derived from the clip's own audio (ASR quote) and file name kind. Never invented. ----
SCENE_AUTO_PATH = Path(__file__).resolve().parent.parent / "scene_auto.json"
_AUTO_CACHE: dict | None = None

QUOTE_HOOKS = {
    "sample_clips_ig": ('{n}: "{q}" 😳', '{n} says "{q}" and the clip turns 💀', 'Wait for it, {n}: "{q}" 🔥'),
    "sample_vault_ig": ('From the Vault: {n} says "{q}" 📼', 'Vault cut: {n}, "{q}" 🗂️', 'Archived: {n} saying "{q}" 🌴'),
    "@sample_clips_tt": ('{n} said "{q}" 😳', 'POV: {n} goes "{q}" 💀', '"{q}" is all {n} needed to say 😭'),
    "@sample_vault_tt": ('Vault find: {n} says "{q}" 📼', 'Stream vault: {n}, "{q}" 🎥', 'Saved to the vault: "{q}" 💾'),
    "@sample_shorts_yt": ('{n}: "{q}" 👀', '{n} said "{q}" 😳', 'Hear {n} say "{q}" 🎮'),
    "@sample_replay_yt": ('{n}: "{q}" 🔁', 'Replay: {n} says "{q}" 🔁', '"{q}" hits different 🔁'),
}
QUOTE_ENG = {
    "sample_clips_ig": ('Did {n} really just say "{q}"? 💬', 'Who else caught "{q}"? Tell me below 👇',
                   'Rate that "{q}" moment out of ten 👇'),
    "sample_vault_ig": ('Does "{q}" earn a spot in the vault? 👇', 'Save this one: "{q}" 🔖', 'What did you catch in this one? 👇'),
    "@sample_clips_tt": ('Did you hear "{q}"? Comment your reaction 👇', 'Rate that "{q}" moment out of ten 👀',
                     'Tag someone who says "{q}" 👇'),
    "@sample_vault_tt": ('Did you catch "{q}"? Drop your take 👇', 'Which line from this clip stuck with you? 👀',
                  'Save this for launch hype, then tell us what you heard 👇'),
    "@sample_shorts_yt": ('What would you say after "{q}"? 👇', 'Did {n} just say "{q}"? Tell me below 💬',
                    'Rate that "{q}" moment out of ten 👇'),
    "@sample_replay_yt": ('Did you replay "{q}"? 🔁', 'Rewind it and tell me what you heard 👇',
                      'Comment if "{q}" got you 🔁'),
}
COMP_HOOKS = {
    "sample_clips_ig": ("{n}'s best GTA 6 moments in one run 🔥", "Every {n} moment you needed in one clip 💀"),
    "sample_vault_ig": ("From the Vault: {n}'s best moments, all in one 📼", "Vault compilation: {n} in Vice City 🗂️"),
    "@sample_clips_tt": ("{n}'s best GTA 6 moments, back to back 😳", "All the {n} moments you missed ⚡"),
    "@sample_vault_tt": ("Vault compilation: {n} in Leonida 📼", "Stream vault: {n}'s best moments together 🎥"),
    "@sample_shorts_yt": ("{n}'s best moments, back to back 🎮", "All the {n} highlights in one watch 🔥"),
    "@sample_replay_yt": ("{n}'s best moments, all in one 🔁", "Every {n} highlight, one replay 🔁"),
}
COMP_ENG = {
    "sample_clips_ig": ("Which moment was the best? Tell me below 💬", "Pick your favorite moment 👇"),
    "sample_vault_ig": ("Which moment belongs in the vault forever? 👇", "Pick your favorite and save this one 🔖"),
    "@sample_clips_tt": ("Which moment was the wildest? Comment below 👇", "Rank them in the comments 👀"),
    "@sample_vault_tt": ("Which moment would you vault first? 👇", "Comment your favorite moment 👇"),
    "@sample_shorts_yt": ("Which moment wins? Comment below 👇", "Pick your favorite moment 🏆"),
    "@sample_replay_yt": ("Which moment did you replay? 🔁", "Comment your favorite moment 👇"),
}


# Scenes named by the clip's own file name (real descriptors), no streamer name needed.
DESC = {
    "weapon-wheel": {"hooks": ("The GTA 6 weapon wheel in action 🔫", "GTA 6 weapon wheel, in action 🎮"),
                     "eng": ("Which weapon are you picking first? 👇", "Rate this loadout out of ten 👇"),
                     "title": "The GTA 6 Weapon Wheel In Action 🔫 | GTA 6"},
    "lucia-free-roam": {"hooks": ("Lucia free roam in Vice City 🌴", "Free roaming as Lucia in GTA 6 🌴"),
                        "eng": ("Where would you take Lucia first? 👇", "Rate this free roam out of ten 👇"),
                        "title": "Lucia Free Roam In Vice City 🌴 | GTA 6"},
    "lucia-warehouse": {"hooks": ("Lucia in the warehouse 🎬", "Lucia walks into the GTA 6 warehouse 🎬"),
                        "eng": ("How would you play this warehouse scene? 👇", "Rate this scene out of ten 👇"),
                        "title": "Lucia In The Warehouse 🎬 | GTA 6"},
    "dunk-ride-home": {"hooks": ("This GTA 6 character is already a problem 😳", "The ride home in GTA 6 gets heated 😳"),
                       "eng": ("Is he really the problem here? Tell me below 💬", "Rate this ride home out of ten 👇"),
                       "title": "This GTA 6 Character Is Already A Problem 😳 | GTA 6"},
    "offroad-atv": {"hooks": ("Off-road in GTA 6 hits different 🏍️", "GTA 6 off-road ATV run 🏍️"),
                    "eng": ("Rate this off-road run out of ten 👇", "Would you ride it or drive it? 👇"),
                    "title": "Off-Road In GTA 6 Hits Different 🏍️ | GTA 6"},
    "road-crash": {"hooks": ("A road crash in GTA 6 😳", "GTA 6 road crash in Vice City 💥"),
                   "eng": ("Could you have avoided this one? 👇", "Rate this crash out of ten 👇"),
                   "title": "A Road Crash In GTA 6 😳 | GTA 6"},
}


def load_scene_auto() -> dict:
    global _AUTO_CACHE
    if _AUTO_CACHE is None:
        try:
            _AUTO_CACHE = json.loads(SCENE_AUTO_PATH.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            _AUTO_CACHE = {}
    return _AUTO_CACHE


def auto_scene(account: str, media_name: str | None, n: str | None, s_hook: int, s_eng: int) -> dict | None:
    """hook / engagement / optional title built from the clip's own audio or file-name kind."""
    if not media_name:
        return None
    info = load_scene_auto().get(media_name)
    if not info:
        return None
    if info.get("kind") == "desc":
        d = DESC[info["desc"]]
        title = d["title"] if PLATFORM[account] == "youtube" else None
        return {"hook": _pick(d["hooks"], s_hook), "engagement": _pick(d["eng"], s_eng), "title": title, "kind": "desc"}
    if not n:
        return None
    q = info.get("quote")
    if q:
        hook = _pick(QUOTE_HOOKS[account], s_hook).format(n=n, q=q)
        eng = _pick(QUOTE_ENG[account], s_eng).format(n=n, q=q)
        title = None
        if PLATFORM[account] == "youtube":
            for t in (f'{n}: "{q}" | GTA 6', f'"{q}" {n} | GTA 6', f'{n} says "{q}" | GTA 6'):
                if len(t) <= guard.YT_TITLE_MAX:
                    title = t
                    break
            if title is None:
                return None
        return {"hook": hook, "engagement": eng, "title": title, "kind": "quote"}
    if info.get("kind") == "comp":
        hook = _pick(COMP_HOOKS[account], s_hook).format(n=n)
        eng = _pick(COMP_ENG[account], s_eng)
        title = None
        if PLATFORM[account] == "youtube":
            title = f"{n}'s Best Moments | GTA 6" if len(f"{n}'s Best Moments | GTA 6") <= guard.YT_TITLE_MAX else None
        return {"hook": hook, "engagement": eng, "title": title, "kind": "comp"}
    return None


def clean_credit(line: str | None) -> str | None:
    if not line:
        return None
    line = guard.strip_numbers(line).strip()
    return line or None


def build(account: str, *, name: str | None, credit_line: str | None, seed_key: str,
          media_name: str | None = None, creator_tag: str | None = None) -> dict:
    """Return {'summary', 'title', 'hook', 'engagement', 'hashtags'} in the viral shape."""
    plat = PLATFORM[account]
    note = scene_for(media_name)
    scene = (note or {}).get("accounts", {}).get(account) if note else None
    s_hook, s_eng = seed(seed_key, account, "hook"), seed(seed_key, account, "eng")
    n = name

    title = None
    auto = None
    if scene:
        hook = scene["hook"]
        title = scene.get("title")
        engagement = scene["engagement"]
    else:
        auto = auto_scene(account, media_name, n, s_hook, s_eng)
        if auto:
            hook, engagement, title = auto["hook"], auto["engagement"], auto.get("title")
        else:
            hook = (_pick(HOOKS[account], s_hook).format(n=n) if n else _pick(HOOKS_NAMELESS[account], s_hook))
            engagement = (_pick(ENGAGE[account], s_eng).format(n=n) if n else _pick(ENGAGE_NAMELESS[account], s_eng))
    if plat == "youtube" and not title:
        title = (_pick(YT_TITLES[account], s_hook).format(n=n) if n
                 else _pick(YT_TITLES_NAMELESS[account], s_hook))
        if len(title) > guard.YT_TITLE_MAX:  # long names: drop the emoji
            title = re.sub(r"\s*[^\w\s|:.…'?!]+\s*(?=\|)", " ", title).strip()
        if len(title) > guard.YT_TITLE_MAX:
            title = re.sub(r"^(.*?) \| GTA 6$", lambda m: m.group(1)[: guard.YT_TITLE_MAX - 9].rstrip() + " | GTA 6", title)
    if plat == "youtube":
        hook = hook if (scene or auto) else re.sub(r"\s*\|\s*GTA 6$", "", title)
    tags = build_hashtags(account, n, seed_key, creator_tag)
    lines = [hook, engagement, ""]
    credit = clean_credit(credit_line)
    if credit:
        lines += [credit, ""]
    lines.append(" ".join(tags))
    summary = "\n".join(lines)
    guard.guard_text({"summary": summary, "title": title}, account=account, context="viral.build", record=False)
    problems = guard.shape_problems(plat, summary, title)
    if problems:
        raise guard.CaptionBlocked(f"shape: {problems}", [{"rule": "shape", "match": p} for p in problems])
    return {"summary": summary, "title": title, "hook": hook, "engagement": engagement, "hashtags": tags}
