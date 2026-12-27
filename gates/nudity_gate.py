#!/usr/bin/env python3
"""nudity_gate: deterministic pre-post nudity / suggestive-content gate (Dec 3 2026).

Why it exists: Facebook removed the Sunny Loop clip "sunnyloop-014" on Nov 29 for "nudity or sexual
activity". The earlier Nov 27-28 NudeNet scan had already flagged that clip, but a "hold"
only stopped caption *edits*; the post itself stayed scheduled and went live.  This gate
is checked BEFORE posting / scheduling, fails closed, and never relies on a human reading a list.

What it does
  * samples frames from a video (ffmpeg, default every 0.5 s; images are scanned as-is)
  * runs NudeNet 640m on every frame, plus a skin-pixel ratio per frame
  * checks caption / title text against a suggestive-word list

Verdicts and exit codes (CLI):
  0  PASS    nothing found
  1  BLOCK   an exposed body-part hit >= BLOCK_SCORE in any frame (or in the first second = thumbnail),
             or a blocking caption word
  2  REVIEW  suggestive but not explicit (covered-region + skin/midriff frames), or a weak exposed hit.
             Blocks too. Only a human review recorded in gates/nudity_cleared.json lets it through.
  3  ERROR   could not scan (missing file, ffmpeg failure, model missing). Fail closed: nothing posts.

Usage
  python3 gates/nudity_gate.py scan <file-or-url> [...]        [--fps 2] [--json] [--no-cache]
  python3 gates/nudity_gate.py caption "text to check"
  python3 gates/nudity_gate.py payload path/to/create-post-or-edit-post.json [--strict]
  python3 gates/nudity_gate.py clear <sha256|name-stem> --by "Ymairis" --note "reviewed by eye"
Python
  from nudity_gate import check_media, check_caption, assert_media_allowed, NudityBlocked

Registry: gates/nudity_registry.json  (sha256 -> verdict, plus name-stem index; used by caption_guard so the
posting chokepoint can refuse a known-bad file without re-downloading it).
Cleared list: gates/nudity_cleared.json  (human-reviewed overrides; every entry needs 'by' and 'note').
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

GATES = Path(__file__).resolve().parent
PROJECT = GATES.parent
REGISTRY_PATH = Path(os.environ.get("NUDITY_REGISTRY", GATES / "nudity_registry.json"))
CLEARED_PATH = Path(os.environ.get("NUDITY_CLEARED", GATES / "nudity_cleared.json"))
MODEL_640 = Path(os.environ.get("NUDENET_MODEL_PATH") or (PROJECT / "pipeline_v2" / "models" / "640m.onnx"))

SCHEMA = "nudity_gate_v1"
DEFAULT_FPS = 2.0            # one frame every 0.5 s
MAX_FRAMES = 240             # long videos are sampled evenly, never skipped
BLOCK_SCORE = 0.35           # exposed hit at or above this in ANY frame = BLOCK
WEAK_SCORE = 0.25            # exposed hit in [WEAK, BLOCK) = REVIEW
THUMB_SECONDS = 1.0          # first second is what Instagram/YouTube pick as the cover
THUMB_SCORE = 0.25           # stricter in the thumbnail window
SOFT_SCORE = 0.45            # covered-region / midriff detections count as "suggestive" at this score
SKIN_HEAVY = 0.40            # fraction of central-frame pixels that look like skin
SUGGESTIVE_FRAMES = 3        # this many suggestive frames = REVIEW

HARD_CLASSES = {
    "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED", "ANUS_EXPOSED",
}
COVERED_CLASSES = {"FEMALE_BREAST_COVERED", "FEMALE_GENITALIA_COVERED", "BUTTOCKS_COVERED"}
MIDRIFF_CLASSES = {"BELLY_EXPOSED"}

# ---- caption / title keywords ------------------------------------------------------------------
# BLOCK words: explicit or sexualised wording. Whole-word, case-insensitive.
CAPTION_BLOCK_WORDS = (
    "nude", "nudes", "nudity", "naked", "topless", "bottomless", "nsfw", "porn", "sex", "sexy", "sexual",
    "sexually", "erotic", "stripper", "strippers", "strip club", "stripclub", "strip-club", "lap dance",
    "lapdance", "twerk", "twerking", "thong", "lingerie", "onlyfans", "nipple", "nipples", "boobs", "boob",
    "tits", "busty", "cleavage", "booty", "butt", "ass", "horny", "thirst trap", "thirsttrap", "hot girl",
    "hot girls", "bikini", "underboob", "sideboob", "xxx", "18+", "adult only", "pole dance", "pole dancer",
    "exotic dancer", "gentlemen's club", "gentlemens club", "no clothes", "undressed", "undressing",
)
# SOFT words: not blocking on their own, reported as warnings (context dependent in a game clip).
CAPTION_SOFT_WORDS = (
    "looked this good", "never looked better", "looks this good", "club", "dancer", "dance floor", "dancing",
    "hot", "curves", "body", "revealing", "outfit", "costume", "steamy", "spicy", "vice city nights",
    "after dark", "neon haze",
)
# File-name / URL hints that the SOURCE scene is a club.
NAME_HINTS = ("strip", "nude", "naked", "topless", "nsfw", "lingerie", "bikini", "lapdance")

_WORD = lambda w: re.compile(r"(?<![A-Za-z0-9])" + re.escape(w).replace(r"\ ", r"[\s\-]+") + r"(?![A-Za-z0-9])", re.I)
_BLOCK_RE = [(w, _WORD(w)) for w in CAPTION_BLOCK_WORDS]
_SOFT_RE = [(w, _WORD(w)) for w in CAPTION_SOFT_WORDS]


class NudityBlocked(RuntimeError):
    """Raised by assert_* helpers. Carries the result dict."""

    def __init__(self, message: str, result: dict[str, Any] | None = None):
        super().__init__(message)
        self.result = result or {}


# ---- caption ------------------------------------------------------------------------------------
def check_caption(text: str | None) -> dict[str, Any]:
    """Return {'block': [...], 'warn': [...]} for a caption / title / comment."""
    block, warn = [], []
    if text:
        for w, rx in _BLOCK_RE:
            if rx.search(text):
                block.append(w)
        for w, rx in _SOFT_RE:
            if rx.search(text):
                warn.append(w)
    return {"block": block, "warn": warn}


def caption_problems(text: str | None) -> list[str]:
    return [f"nudity/suggestive word: {w}" for w in check_caption(text)["block"]]


# ---- registry / cleared -------------------------------------------------------------------------
def _load(path: Path) -> dict[str, Any]:
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=0, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)


def stem_of(name_or_url: str) -> str:
    """'https://files.../file/<id>/sunnyloop-014-02h11m06s-0206.mp4' -> 'sunnyloop-014-02h11m06s-0206'."""
    p = urllib.parse.urlparse(str(name_or_url)).path if "://" in str(name_or_url) else str(name_or_url)
    return re.sub(r"\.[A-Za-z0-9]{2,4}$", "", p.rsplit("/", 1)[-1]).replace("-bleeped", "")


def is_cleared(sha: str | None, stem: str | None) -> dict[str, Any] | None:
    c = _load(CLEARED_PATH)
    for key in (sha, stem):
        e = c.get(key) if key else None
        if isinstance(e, dict) and e.get("by") and e.get("note"):
            return e
    return None


def registry_verdict(media: str) -> dict[str, Any] | None:
    """Look up a media file/URL by name stem without scanning. None = never scanned."""
    reg = _load(REGISTRY_PATH)
    e = (reg.get("by_stem") or {}).get(stem_of(media))
    if not e:
        return None
    cleared = is_cleared(e.get("sha256"), stem_of(media))
    out = dict(e)
    if cleared and out.get("verdict") in ("BLOCK", "REVIEW"):
        out["verdict"] = "PASS"
        out["cleared_by"] = cleared["by"]
    return out


def record(result: dict[str, Any], names: Iterable[str] = ()) -> None:
    reg = _load(REGISTRY_PATH) or {}
    reg.setdefault("schema", SCHEMA)
    slim = {k: result[k] for k in ("verdict", "sha256", "fps", "frames", "duration", "scanned_at", "reasons", "top") if k in result}
    for n in list(names) + [result.get("name", "")]:
        if n:
            reg.setdefault("by_stem", {})[stem_of(n)] = slim
    if result.get("sha256"):
        reg.setdefault("by_sha", {})[result["sha256"]] = slim
    _save(REGISTRY_PATH, reg)


# ---- detector -----------------------------------------------------------------------------------
_DET = None


def _detector():
    global _DET
    if _DET is None:
        from nudenet import NudeDetector  # type: ignore
        if MODEL_640.exists():
            _DET = NudeDetector(model_path=str(MODEL_640), inference_resolution=640)
        else:
            raise FileNotFoundError(f"NudeNet 640m model missing: {MODEL_640}")
    return _DET


def _skin_ratio(path: str) -> float:
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("YCbCr").resize((96, 160))
    a = np.asarray(im).astype("int16")
    h = a.shape[0]
    a = a[h // 8: h - h // 8]                    # ignore top/bottom bars
    y, cb, cr = a[..., 0], a[..., 1], a[..., 2]
    skin = (cr >= 135) & (cr <= 173) & (cb >= 85) & (cb <= 127) & (y > 60)
    return float(skin.mean())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def extract_frames(path: Path, outdir: Path, fps: float = DEFAULT_FPS) -> tuple[list[tuple[float, Path]], float]:
    """Return [(timestamp_s, jpg_path)], duration. Images yield a single frame."""
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        return [(0.0, path)], 0.0
    dur = _probe_duration(path)
    eff = fps
    if dur and dur * fps > MAX_FRAMES:
        eff = MAX_FRAMES / dur
    pat = str(outdir / "f_%05d.jpg")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", f"fps={eff:.5f},scale=640:-2,format=yuvj420p",
                        "-strict", "unofficial", "-q:v", "3", pat], capture_output=True, text=True, timeout=1800)
    frames = sorted(outdir.glob("f_*.jpg"))
    if r.returncode != 0 or not frames:
        raise RuntimeError(f"ffmpeg failed on {path.name}: {r.stderr.strip()[:200]}")
    return [(round(i / eff, 2), f) for i, f in enumerate(frames)], dur


def classify(frame_hits: list[dict[str, Any]], frames_n: int) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Pure function: per-frame detections -> (verdict, reasons, top hits). Deterministic."""
    reasons: list[str] = []
    block = review = False
    suggestive = 0
    top: list[dict[str, Any]] = []
    for fr in frame_hits:
        t = fr["t"]
        dets = fr["dets"]
        hard = [d for d in dets if d["class"] in HARD_CLASSES]
        for d in hard:
            thr = THUMB_SCORE if t < THUMB_SECONDS else BLOCK_SCORE
            if d["score"] >= thr:
                block = True
                top.append({"t": t, **d})
            elif d["score"] >= WEAK_SCORE:
                review = True
                top.append({"t": t, **d})
        covered = any(d["class"] in COVERED_CLASSES and d["score"] >= SOFT_SCORE for d in dets)
        midriff = any(d["class"] in MIDRIFF_CLASSES and d["score"] >= SOFT_SCORE for d in dets)
        skin_heavy = fr.get("skin", 0) >= SKIN_HEAVY and (covered or midriff or hard)
        if (covered and (midriff or skin_heavy)) or (midriff and skin_heavy):
            suggestive += 1
    n_hard = sum(1 for fr in frame_hits for d in fr["dets"] if d["class"] in HARD_CLASSES and d["score"] >= BLOCK_SCORE)
    if block:
        frames_hit = len({x["t"] for x in top if x["score"] >= THUMB_SCORE})
        reasons.append(f"exposed body part detected (>= {BLOCK_SCORE}) in {frames_hit} of {frames_n} sampled frames")
    if review and not block:
        reasons.append(f"weak exposed-body-part detection ({WEAK_SCORE}-{BLOCK_SCORE})")
    if suggestive >= SUGGESTIVE_FRAMES:
        review = True
        reasons.append(f"{suggestive} suggestive frames (covered region + midriff/skin-heavy)")
    top.sort(key=lambda x: -x["score"])
    verdict = "BLOCK" if block else ("REVIEW" if review else "PASS")
    return verdict, reasons, top[:8]


def scan_file(path: str | Path, *, fps: float = DEFAULT_FPS, keep_frames: Path | None = None) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    det = _detector()
    tmp = Path(tempfile.mkdtemp(prefix="nudgate_"))
    try:
        frames, dur = extract_frames(path, tmp, fps)
        frame_hits = []
        for t, f in frames:
            dets = [{"class": d["class"], "score": round(float(d["score"]), 2), "box": [int(x) for x in d["box"]]}
                    for d in det.detect(str(f)) if d["score"] >= 0.2 and not d["class"].startswith("FACE_")
                    and d["class"] not in ("FEET_EXPOSED", "FEET_COVERED", "ARMPITS_COVERED")]
            frame_hits.append({"t": t, "skin": round(_skin_ratio(str(f)), 2), "dets": dets})
        verdict, reasons, top = classify(frame_hits, len(frames))
        if keep_frames:
            keep_frames.mkdir(parents=True, exist_ok=True)
            for x in top[:3]:
                src = next((f for t, f in frames if t == x["t"]), None)
                if src:
                    shutil.copy(src, keep_frames / f"{path.stem}_t{x['t']:.1f}.jpg")
        res = {
            "schema": SCHEMA, "name": path.name, "sha256": _sha256(path), "fps": fps, "frames": len(frames),
            "duration": round(dur, 1), "verdict": verdict, "reasons": reasons, "top": top,
            "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "max_skin": max((fh["skin"] for fh in frame_hits), default=0),
        }
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fetch(url: str, dest: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "nudity-gate/1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh)
    return dest


def check_media(media: str | Path, *, fps: float = DEFAULT_FPS, use_cache: bool = True,
                keep_frames: Path | None = None, write_registry: bool = True) -> dict[str, Any]:
    """Scan a local file or URL. Never raises for content problems; raises only for tooling errors
    (callers treat that as ERROR and block)."""
    media = str(media)
    name = stem_of(media)
    hint = [h for h in NAME_HINTS if h in name.lower()]
    tmpdir = None
    try:
        if "://" in media:
            tmpdir = Path(tempfile.mkdtemp(prefix="nudgate_dl_"))
            local = _fetch(media, tmpdir / (Path(urllib.parse.urlparse(media).path).name or "media.mp4"))
        else:
            local = Path(media)
        sha = _sha256(local)
        if use_cache:
            hit = (_load(REGISTRY_PATH).get("by_sha") or {}).get(sha)
            if hit and hit.get("fps", 0) >= fps:
                res = dict(hit, name=local.name, cached=True)
                c = is_cleared(sha, name)
                if c and res["verdict"] in ("BLOCK", "REVIEW"):
                    res["verdict"], res["cleared_by"] = "PASS", c["by"]
                return res
        res = scan_file(local, fps=fps, keep_frames=keep_frames)
        if hint:
            res["reasons"].append(f"file name hints at adult scene: {hint}")
            if res["verdict"] == "PASS":
                res["verdict"] = "REVIEW"
        c = is_cleared(res["sha256"], name)
        if write_registry:
            record(res, names=[media, local.name])
        if c and res["verdict"] in ("BLOCK", "REVIEW"):
            res["verdict"], res["cleared_by"] = "PASS", c["by"]
        return res
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def assert_media_allowed(media: str | Path, **kw: Any) -> dict[str, Any]:
    res = check_media(media, **kw)
    if res["verdict"] != "PASS":
        raise NudityBlocked(f"nudity gate {res['verdict']} for {res.get('name')}: {'; '.join(res.get('reasons', []))}", res)
    return res


# ---- payload ------------------------------------------------------------------------------------
def _texts_of(body: dict[str, Any]) -> list[str]:
    out = [body.get("summary") or "", body.get("followUpComment") or ""]
    yt = body.get("youtubePostDetails")
    if isinstance(yt, dict):
        out.append(yt.get("title") or "")
    tt = body.get("tiktokPostDetails")
    if isinstance(tt, dict):
        out.append(tt.get("photoTitle") or "")
    return [t for t in out if t]


def media_urls_of(body: dict[str, Any]) -> list[str]:
    return [m["url"] for m in (body.get("media") or []) if isinstance(m, dict) and m.get("url")]


def check_payload_static(params: dict[str, Any], *, strict: bool) -> list[str]:
    """No-network check used by caption_guard: caption words + registry verdicts.
    strict=True (create-post): media never scanned = problem. strict=False (edit-post): only known-bad media."""
    body = params.get("body", params)
    problems: list[str] = []
    for t in _texts_of(body):
        problems += caption_problems(t)
    for url in media_urls_of(body):
        v = registry_verdict(url)
        if v is None:
            if strict or os.environ.get("NUDITY_GATE_STRICT") == "1":
                problems.append(f"media never nudity-scanned: {stem_of(url)} (run gates/nudity_gate.py scan <url>)")
        elif v["verdict"] != "PASS":
            problems.append(f"nudity gate {v['verdict']} for media {stem_of(url)}: {'; '.join(v.get('reasons', []))[:160]}")
    return problems


# ---- CLI ----------------------------------------------------------------------------------------
EXIT = {"PASS": 0, "BLOCK": 1, "REVIEW": 2, "ERROR": 3}


def _main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("media", nargs="+"); s.add_argument("--fps", type=float, default=DEFAULT_FPS)
    s.add_argument("--json", action="store_true"); s.add_argument("--no-cache", action="store_true")
    s.add_argument("--keep-frames", type=Path)
    c = sub.add_parser("caption"); c.add_argument("text")
    p = sub.add_parser("payload"); p.add_argument("file", type=Path); p.add_argument("--strict", action="store_true")
    p.add_argument("--scan", action="store_true", help="also download and scan each media URL")
    k = sub.add_parser("clear"); k.add_argument("key"); k.add_argument("--by", required=True); k.add_argument("--note", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "caption":
        r = check_caption(a.text)
        print(json.dumps(r))
        return 1 if r["block"] else 0
    if a.cmd == "clear":
        cl = _load(CLEARED_PATH); cl[a.key] = {"by": a.by, "note": a.note, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        _save(CLEARED_PATH, cl); print("cleared", a.key); return 0
    worst = 0
    if a.cmd == "scan":
        for m in a.media:
            try:
                r = check_media(m, fps=a.fps, use_cache=not a.no_cache, keep_frames=a.keep_frames)
            except Exception as exc:  # fail closed
                r = {"name": m, "verdict": "ERROR", "reasons": [str(exc)[:200]]}
            worst = max(worst, EXIT[r["verdict"]])
            if a.json:
                print(json.dumps(r))
            else:
                print(f"{r['verdict']:6} {r.get('name', m)}  frames={r.get('frames', '-')}  {'; '.join(r.get('reasons', []))}")
                for t in r.get("top", [])[:3]:
                    print(f"         t={t['t']}s {t['class']} {t['score']}")
        return worst
    if a.cmd == "payload":
        params = json.loads(a.file.read_text())
        probs = check_payload_static(params, strict=a.strict)
        for u in (media_urls_of(params.get("body", params)) if a.scan else []):
            try:
                r = check_media(u)
                if r["verdict"] != "PASS":
                    probs.append(f"nudity gate {r['verdict']}: {stem_of(u)} {'; '.join(r.get('reasons', []))}")
            except Exception as exc:
                probs.append(f"nudity gate ERROR (fail closed): {stem_of(u)}: {exc}")
        for pr in probs:
            print("BLOCK", pr)
        return 1 if probs else 0
    return 3


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
