"""Maintained profanity matcher for audio bleeps.

Matching is on a letters-only, case-insensitive token after light normalization
(3+ repeated letters squeezed, punctuation removed). Masked spellings that still
contain * or # (f***ing) are matched against the exact list with a bounded wildcard.

Exact tokens and known compounds are listed below, plus conjugations of a small
set of roots (fuck, shit, bitch, ...). Safe words that merely contain those
letters (assassin, class, pass, helicopter, ...) are excluded.

Common Whisper mis-hearings of the same words are included. Ordinary words that
are sometimes confused with swears (shoot, shirt, ninja, fork) are not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .transcribe import WordToken

# Exact letters-only tokens (after normalize_token). Keep this list in sync
# when a new variant or mis-transcription shows up in transcripts.
EXACT_PROFANITY: frozenset[str] = frozenset({
    # fuck family
    "fuck", "fucks", "fucker", "fuckers", "fucking", "fuckin", "fucked", "fucka",
    "motherfucker", "motherfuckers", "motherfucking", "motherfuckin", "motherfucked",
    "mfucker", "mfucking", "mfer",
    # mis-transcriptions / typography
    "fuk", "fukin", "fuking", "fuked", "fuker", "fck", "fckin", "fcking", "fcked",
    "fock", "focking", "phuck", "phucking", "fckr", "fking", "fk", "afuckin",
    "motherfker", "motherfcker", "mothafucka", "mothafucker",
    # shit family
    "shit", "shits", "shitty", "shittier", "shittiest", "shitting", "shitted",
    "bullshit", "bullshitting", "horseshit", "shitass", "shithead", "shitheads",
    "shite", "sht", "shyt", "bullsht", "bullshiet",
    # bitch family
    "bitch", "bitches", "bitching", "bitchy", "bitchin",
    "biatch", "betch", "beyotch", "beotch",
    # ass compounds (bare "ass" is also exact; longer innocent words are excluded)
    "ass", "asses", "asshole", "assholes", "dumbass", "dumbasses", "jackass",
    "jackasses", "smartass", "badass", "fatass", "lazyass", "kickass", "asswipe",
    "asshat", "asshats", "assclown", "assface",
    "azz", "azzhole", "ashole", "ahole",
    # others
    "damn", "damned", "goddamn", "goddamned", "goddammit", "goddamnit", "dammit",
    "dick", "dicks", "dik", "pussy", "pussies", "bastard", "bastards",
    "cunt", "cunts", "cnt", "slut", "sluts", "whore", "whores",
    "hoe", "hoes", "cock", "cocks",
    # slurs (including common transcript spellings)
    "nigga", "niggas", "nigger", "niggers", "niga", "niggas", "niqqa", "niqqas",
    "faggot", "faggots", "fag", "fags",
})

# If a token starts with one of these roots and the remainder is a short
# conjugation-like suffix, treat it as profanity. This covers fuckkkked etc.
_ROOTS: tuple[str, ...] = (
    "fuck", "fuk", "fck", "phuck",
    "shit", "shyt",
    "bitch", "biatch",
    "cunt",
    "motherfuck", "motherfck",
)

# Never bleep these, even if a root appears as a substring.
FALSE_POSITIVES: frozenset[str] = frozenset({
    "assassin", "assassins", "assassination", "assassinated", "assassinate",
    "class", "classes", "classic", "classical", "classify", "classified",
    "pass", "passed", "passes", "passing", "password", "passage", "passenger",
    "passengers", "passionate", "passion",
    "mass", "masses", "massive", "massachusetts",
    "bass", "compass", "bypass", "surpass",
    "assume", "assumes", "assumed", "assuming", "assumption",
    "assemble", "assembled", "assembly", "assemblies",
    "asset", "assets", "assign", "assigned", "assignment", "assignments",
    "assist", "assisted", "assistance", "assistant", "assistants",
    "associate", "associated", "association",
    "assess", "assessed", "assessment", "assessments",
    "washington", "cassette", "grass", "grasshopper",
    "helicopter", "helicopters",
    "british", "scottish", "fetish",
    "shoot", "shoots", "shooting", "shooter", "shot",
    "shirt", "shirts", "sheet", "sheets",
    "ninja", "ninjas",
    "fork", "forks", "forking",
    "duck", "ducks", "ducking",
    "ship", "ships", "shipping",
    "sit", "sits", "sitting",
    "bit", "bits", "bitchute",
    "cockpit", "cockpits", "peacock",
    "dickens", "dickinson",
    "pussycat",
    "hoe" + "down",  # hoedown; "hoe" alone stays in EXACT
    "hoedown", "horse", "horses",
    "when", "where", "what", "who",
})

_SUFFIX = re.compile(r"^(?:s|es|ed|er|ers|ing|in|y|ier|iest|a|as|ers?)$")
_REPEAT = re.compile(r"(.)\1{2,}")
_LETTERS = re.compile(r"[^a-z]+")


def normalize_token(word: str) -> str:
    """Lowercase letters only, strip * and punctuation, squeeze 3+ letter repeats."""
    w = word.lower().replace("*", "").replace("'", "")
    w = _REPEAT.sub(r"\1", w)
    return _LETTERS.sub("", w)


@dataclass(frozen=True)
class ProfanityHit:
    start: float
    end: float
    # The raw token is kept in memory for tests only. Never write it to a sidecar
    # or a caption.
    token: str


_MASKED = re.compile(r"[^a-z*#]+")


def _masked_pattern(word: str) -> re.Pattern[str] | None:
    """Turn masked spellings into a regex over the exact-word list."""
    masked = _MASKED.sub("", word.lower())
    if "*" not in masked and "#" not in masked:
        return None
    if not re.search(r"[a-z]", masked):
        return None
    parts = re.split(r"[*#]+", masked)
    body = ".{1,8}".join(re.escape(part) for part in parts)
    return re.compile(r"^" + body + r"$")


def is_profanity(word: str) -> bool:
    letters = normalize_token(word)
    if letters and letters not in FALSE_POSITIVES:
        if letters in EXACT_PROFANITY:
            return True
        for root in _ROOTS:
            if letters == root:
                return True
            if letters.startswith(root):
                rest = letters[len(root):]
                if rest == "" or _SUFFIX.match(rest):
                    return True
    # Fully masked tokens (****, ***!) are treated as a censored swear.
    if not letters:
        if len(re.sub(r"[^#*]", "", word)) >= 3:
            return True
        return False
    pat = _masked_pattern(word)
    if pat is not None:
        if any(pat.fullmatch(w) for w in EXACT_PROFANITY):
            return True
        if any(pat.fullmatch(r) or pat.fullmatch(r + "ing") or pat.fullmatch(r + "ed") for r in _ROOTS):
            return True
    return False


def find_profanity(words: list[WordToken] | tuple[WordToken, ...]) -> list[ProfanityHit]:
    hits: list[ProfanityHit] = []
    for w in words:
        if is_profanity(w.word):
            start, end = float(w.start), float(w.end)
            if end < start:
                start, end = end, start
            # Whisper sometimes emits a zero-width stamp; keep a blippable span
            # before the 50 ms pad is applied.
            if end < start + 0.08:
                mid = (start + end) / 2.0
                start, end = mid - 0.04, mid + 0.04
            hits.append(ProfanityHit(start=start, end=end, token=w.word))
    return hits


def merge_spans(hits: list[ProfanityHit], pad_s: float = 0.05) -> list[tuple[float, float]]:
    """Padded, merged (start, end) spans. No tokens included."""
    raw = sorted((max(0.0, h.start - pad_s), h.end + pad_s) for h in hits)
    if not raw:
        return []
    out = [raw[0]]
    for a, b in raw[1:]:
        pa, pb = out[-1]
        if a <= pb:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out
