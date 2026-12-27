"""Example-style reaction captions + hook overlay ASS for template v3.

Phrase-level (not karaoke): ALL CAPS, white words with one cyan key word, thick black stroke,
slight shadow, no box, lower third. Profanity is asterisked like the reference (F*CK, SH*T).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .burned_text import TextBox
from .template_v3 import HookOverlayStyle, ReactionCaptionStyle, hex_to_ass
from .transcribe import WordToken


@dataclass(frozen=True)
class Phrase:
    words: tuple[str, ...]      # display words, already upper-cased and masked
    key_index: int | None       # which word is cyan
    start: float
    end: float

    @property
    def text(self) -> str:
        return " ".join(self.words)


# Root -> masked form. Matching is on the letters-only upper-case word.
_PROFANITY: dict[str, str] = {
    "FUCK": "F*CK", "FUCKING": "F*CKING", "FUCKIN": "F*CKIN", "FUCKED": "F*CKED", "MOTHERFUCKER": "MOTHERF*CKER",
    "SHIT": "SH*T", "SHITS": "SH*TS", "BULLSHIT": "BULLSH*T",
    "BITCH": "B*TCH", "BITCHES": "B*TCHES",
    "ASS": "*SS", "DUMBASS": "DUMB*SS", "ASSHOLE": "*SSHOLE",
    "DAMN": "D*MN", "DICK": "D*CK", "PUSSY": "P*SSY", "BASTARD": "B*STARD",
    "NIGGA": "N***A", "NIGGAS": "N***AS", "NIGGER": "N****R",
    "HOE": "H*E", "HOES": "H*ES", "SLUT": "SL*T", "CUNT": "C*NT",
}

_STOP = {
    "A", "AN", "THE", "AND", "OR", "BUT", "TO", "OF", "IN", "ON", "AT", "FOR", "IS", "IT", "IM", "I",
    "YOU", "WE", "HE", "SHE", "THEY", "ME", "MY", "BE", "SO", "JUST", "LIKE", "THAT", "THIS", "WITH",
    "ARE", "WAS", "DO", "DONT", "CAN", "CANT", "WHY", "WHAT", "UH", "UM", "YEAH", "OH", "AH", "BRO", "WELL",
}
_HYPE = {"NO", "WAY", "BRO", "CHAT", "WHAT", "GOD", "BANNED", "CRAZY", "INSANE", "STOP", "LOOK", "HELL", "RUN"}


def mask_profanity(word: str) -> str:
    """Upper-case and asterisk profanity, keeping surrounding punctuation."""
    up = word.upper()
    m = re.match(r"^([^A-Z0-9']*)([A-Z0-9']+)([^A-Z0-9']*)$", up)
    if not m:
        return up
    pre, core, post = m.groups()
    letters = core.replace("'", "")
    if letters in _PROFANITY:
        return pre + _PROFANITY[letters] + post
    return up


def _clean_display(word: str) -> str:
    w = mask_profanity(word.strip())
    # Drop commas/periods (the reference shows bare words); keep ?, !, apostrophes, *, and trailing dash.
    w = re.sub(r"[.,;:\"]", "", w)
    return w


def _key_word_index(words: list[str]) -> int | None:
    if not words:
        return None
    scored: list[tuple[int, int, int]] = []
    for i, w in enumerate(words):
        core = re.sub(r"[^A-Z0-9*]", "", w)
        if not core:
            continue
        s = 0
        if "*" in core:
            s += 5
        if core in _HYPE:
            s += 3
        if core not in _STOP:
            s += 2
        s += min(len(core), 8) // 3
        scored.append((s, i, len(core)))
    if not scored:
        return None
    best = max(scored, key=lambda t: (t[0], t[2], t[1]))
    return best[1]  # example: every caption has one cyan word


_NUM = {"ONE": "1", "TWO": "2", "THREE": "3", "FOUR": "4", "FIVE": "5"}


def normalize_tokens(tokens) -> list[WordToken]:
    """Merge spoken 'one v one' / '1 v 1' into a single '1v1' token so a phrase never splits it."""
    toks = [t for t in tokens if t.word.strip()]
    out: list[WordToken] = []
    i = 0
    while i < len(toks):
        if i + 2 < len(toks):
            a, v, b = (re.sub(r"[^A-Za-z0-9]", "", toks[i + k].word).upper() for k in range(3))
            if v in {"V", "VS"} and (a in _NUM or a.isdigit()) and (b in _NUM or b.isdigit()):
                trail = re.sub(r"^.*?([.,?!]*)$", r"\1", toks[i + 2].word.strip())
                out.append(WordToken(f"{_NUM.get(a, a)}v{_NUM.get(b, b)}{trail}", toks[i].start, toks[i + 2].end))
                i += 3
                continue
        w = toks[i].word.strip()
        if out and re.fullmatch(r"[-\u2014.?!,]+", w):
            prev = out[-1]
            out[-1] = WordToken(prev.word.strip() + w, prev.start, toks[i].end)
        else:
            out.append(toks[i])
        i += 1
    return out


def build_phrases(tokens: tuple[WordToken, ...] | list[WordToken], style: ReactionCaptionStyle) -> list[Phrase]:
    """Group word timestamps into short phrases (<= max_words / max_chars, split on pauses/punctuation)."""
    tokens = normalize_tokens(tokens)
    phrases: list[Phrase] = []
    cur: list[WordToken] = []

    def flush() -> None:
        if not cur:
            return
        disp = [_clean_display(t.word) for t in cur]
        disp = [d for d in disp if d]
        if disp:
            phrases.append(Phrase(tuple(disp), _key_word_index(disp), cur[0].start, cur[-1].end))
        cur.clear()

    for tok in tokens:
        w = tok.word.strip()
        if not w:
            continue
        if cur:
            gap = tok.start - cur[-1].end
            chars = len(" ".join(t.word.strip() for t in cur)) + 1 + len(w)
            if gap > style.pause_split_s or len(cur) >= style.max_words or chars > style.max_chars:
                flush()
        cur.append(tok)
        if re.search(r"[.?!]$|[-\u2014]$", w):
            flush()
    flush()

    # Minimum on-screen time without overlapping the next phrase.
    out: list[Phrase] = []
    for i, p in enumerate(phrases):
        nxt = phrases[i + 1].start if i + 1 < len(phrases) else p.end + 10
        end = min(max(p.end, p.start + style.min_dur_s), nxt - 0.02) if nxt > p.start else p.end
        out.append(Phrase(p.words, p.key_index, p.start, max(end, p.start + 0.2)))
    return out


def _ass_time(s: float) -> str:
    s = max(0.0, s)
    cs_total = int(round(s * 100))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    sec, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{sec:02d}.{cs:02d}"


def phrase_ass_text(p: Phrase, style: ReactionCaptionStyle) -> str:
    key = hex_to_ass(style.key_hex)
    base = hex_to_ass(style.base_hex)
    parts = []
    for i, w in enumerate(p.words):
        safe = w.replace("{", "(").replace("}", ")")
        parts.append(f"{{\\c{key}}}{safe}{{\\c{base}}}" if i == p.key_index else safe)
    return " ".join(parts)


def estimate_caption_box(p: Phrase, style: ReactionCaptionStyle, center_y: int, frame_w: int) -> TextBox:
    # Anton is condensed: ~0.46 em per glyph, plus stroke.
    w = int(len(p.text) * style.font_size * 0.30 + 2 * style.outline + 24)
    h = int(style.font_size * 0.80 + 2 * style.outline)
    w = min(w, frame_w - 40)
    return TextBox((frame_w - w) // 2, center_y - h // 2, w, h)


@dataclass(frozen=True)
class PlacedPhrase:
    phrase: Phrase
    center_y: int | None        # None -> skipped
    note: str


def place_phrases(
    phrases: list[Phrase],
    style: ReactionCaptionStyle,
    frame_w: int,
    frame_h: int,
    burned_boxes_for,           # callable(t0, t1) -> list[TextBox] in output coords
    reserved: list[TextBox] | None = None,
) -> list[PlacedPhrase]:
    """Put each phrase in the first slot that doesn't collide with burned text or reserved boxes."""
    reserved = reserved or []
    slots = [style.center_y_frac, *style.alt_center_y_fracs]
    out: list[PlacedPhrase] = []
    for p in phrases:
        burned = burned_boxes_for(p.start, p.end)
        if burned and style.burned_caption_policy == "skip_if_burned":
            out.append(PlacedPhrase(p, None, "skipped: source already shows burned text"))
            continue
        chosen = None
        for frac in slots:
            cy = int(frame_h * frac)
            box = estimate_caption_box(p, style, cy, frame_w)
            if any(box.intersects(b, pad=12) for b in burned) or any(box.intersects(b, pad=12) for b in reserved):
                continue
            chosen = cy
            break
        if chosen is None:
            out.append(PlacedPhrase(p, None, "skipped: every caption slot collides with burned text"))
        else:
            note = "primary lower third" if chosen == int(frame_h * style.center_y_frac) else (
                f"moved to y={chosen} to avoid burned text")
            if burned:
                note += f"; {len(burned)} burned text box(es) on screen"
            out.append(PlacedPhrase(p, chosen, note))
    return out


def build_v3_ass(
    out_ass: Path,
    frame_w: int,
    frame_h: int,
    hook_text: str | None,
    hook_windows: list[tuple[float, float]],
    placed: list[PlacedPhrase],
    hook_style: HookOverlayStyle,
    cap_style: ReactionCaptionStyle,
    scale: float = 1.0,
) -> Path:
    """One ASS file: hook overlay (top, no band) + reaction captions. `scale` = frame_w / 1080."""
    hs, cs = hook_style, cap_style
    fs = lambda v: max(1, int(round(v * scale)))  # noqa: E731
    shadow_h = f"&H{hs.shadow_alpha:02X}000000"
    shadow_c = f"&H{cs.shadow_alpha:02X}000000"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {frame_w}
PlayResY: {frame_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{hs.font_name},{fs(hs.font_size)},{hex_to_ass(hs.fill_hex)},{hex_to_ass(hs.fill_hex)},{hex_to_ass(hs.stroke_hex)},{shadow_h},0,0,0,0,100,100,1,0,1,{fs(hs.outline)},{fs(hs.shadow)},8,{fs(40)},{fs(40)},{fs(hs.top_margin)},1
Style: Pill,{hs.font_name},{fs(hs.font_size * 0.8)},&H00FFFFFF,&H00FFFFFF,{hex_to_ass(hs.pill_hex)},&H00000000,0,0,0,0,100,100,1,0,3,{fs(14)},0,7,{fs(40)},{fs(40)},{fs(hs.top_margin)},1
Style: React,{cs.font_name},{fs(cs.font_size)},{hex_to_ass(cs.base_hex)},{hex_to_ass(cs.base_hex)},{hex_to_ass(cs.stroke_hex)},{shadow_c},0,0,0,0,100,100,1,0,1,{fs(cs.outline)},{fs(cs.shadow)},5,{fs(40)},{fs(40)},0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev: list[str] = []
    if hook_text:
        prefix = "this GTA 6 moment got "
        if hook_text.startswith(prefix):
            name = hook_text[len(prefix):].replace("{", "").replace("}", "")
            body = r"{\fad(120,0)}this GTA 6 moment got\N" + f"{{\\fs{fs(hs.name_font_size)}}}{name}"
        else:
            body = hook_text.replace("{", "").replace("}", "")
        for a, b in hook_windows:
            if b - a < 0.2:
                continue
            ev.append(f"Dialogue: 2,{_ass_time(a)},{_ass_time(b)},Hook,,0,0,0,,{body}")
            if hs.red_pill and hs.pill_text:
                ev.append(f"Dialogue: 2,{_ass_time(a)},{_ass_time(b)},Pill,,0,0,0,,{hs.pill_text}")
    for pp in placed:
        if pp.center_y is None:
            continue
        p = pp.phrase
        pop = (
            f"{{\\pos({frame_w // 2},{pp.center_y})\\fscx112\\fscy112"
            f"\\t(0,{cs.pop_ms},\\fscx100\\fscy100)}}"
        )
        ev.append(f"Dialogue: 3,{_ass_time(p.start)},{_ass_time(p.end)},React,,0,0,0,,{pop}{phrase_ass_text(p, cs)}")
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(ev) + "\n", encoding="utf-8")
    return out_ass
