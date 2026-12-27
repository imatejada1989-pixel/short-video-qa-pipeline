"""Bleep profanity in clip audio before loudness normalization.

A 1 kHz tone replaces each matched word, with 50 ms padding on each side, at a
level matched to the RMS of that span. Overlapping spans are merged. A sidecar
next to the output lists only the bleeped timestamps (never the words).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .profanity import ProfanityHit, find_profanity, merge_spans
from .transcribe import (TranscriptResult, TranscribeError, WordToken,
                         transcribe_candidates, transcribe_words, transcript_quality_score)

BLEEP_SCHEMA = "bleep_v1"
BLEEP_HZ = 1000.0
BLEEP_PAD_S = 0.05
BLEEP_FADE_S = 0.005
SIDECAR_SUFFIX = ".bleep.json"
SAMPLE_RATE = 48000


class BleepError(RuntimeError):
    """Raised when audio extract, bleep, or a required transcript fails."""


@dataclass
class BleepResult:
    wav_path: Path
    sidecar_path: Path | None
    report: dict
    hits: list[ProfanityHit] = field(default_factory=list)
    transcript: TranscriptResult | None = None
    transcribe_s: float = 0.0
    bleep_s: float = 0.0
    changed: bool = False
    loudness: dict | None = None


def bleep_sidecar_path(media: Path) -> Path:
    return Path(str(media) + SIDECAR_SUFFIX)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)


def extract_wav(source: Path, dest: Path, *, ss: float | None = None, duration_s: float | None = None,
                sample_rate: int = SAMPLE_RATE) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if ss:
        cmd += ["-ss", f"{float(ss):.4f}"]
    if duration_s is not None:
        cmd += ["-t", f"{float(duration_s):.4f}"]
    cmd += ["-i", str(source), "-vn", "-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_f32le", str(dest)]
    r = _run(cmd)
    if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 100:
        raise BleepError(f"audio extract failed for {source}: {r.stderr[-400:]}")
    return dest


def _read_f32_wav(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return float32 array shaped (n_samples, n_channels)."""
    raw = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le",
         "-ac", "2", "-ar", str(sample_rate), "pipe:1"],
        capture_output=True,
    )
    if raw.returncode != 0 or not raw.stdout:
        err = raw.stderr[-400:].decode("utf-8", "replace") if raw.stderr else "empty"
        raise BleepError(f"wav decode failed for {path}: {err}")
    data = np.frombuffer(raw.stdout, dtype=np.float32)
    if data.size % 2:
        data = data[: data.size // 2 * 2]
    return data.reshape(-1, 2).copy()


def _write_f32_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = np.ascontiguousarray(samples.astype(np.float32))
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "f32le", "-ar", str(sample_rate), "-ac", "2",
         "-i", "pipe:0", "-c:a", "pcm_f32le", str(path)],
        input=raw.tobytes(),
        capture_output=True,
    )
    if proc.returncode != 0 or not path.exists():
        err = proc.stderr[-400:].decode("utf-8", "replace") if proc.stderr else ""
        raise BleepError(f"wav write failed for {path}: {err}")
    return path


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def apply_bleeps_to_samples(
    samples: np.ndarray,
    spans: list[tuple[float, float]],
    *,
    sample_rate: int = SAMPLE_RATE,
    hz: float = BLEEP_HZ,
    fade_s: float = BLEEP_FADE_S,
) -> np.ndarray:
    """Replace each (start, end) span with a level-matched 1 kHz sine."""
    out = samples.copy()
    n = out.shape[0]
    fade_n = max(1, int(round(fade_s * sample_rate)))
    for start, end in spans:
        i0 = max(0, int(round(start * sample_rate)))
        i1 = min(n, int(round(end * sample_rate)))
        if i1 - i0 < 2:
            continue
        seg = out[i0:i1]
        level = _rms(seg)
        if level < 1e-5:
            # Almost silent span: match nearby context so the bleep is still audible
            # but not louder than the clip.
            ctx0 = max(0, i0 - sample_rate // 5)
            ctx1 = min(n, i1 + sample_rate // 5)
            level = max(_rms(out[ctx0:ctx1]), 0.02)
        t = np.arange(i1 - i0, dtype=np.float64) / sample_rate
        # sine RMS is amp/sqrt(2); scale so tone RMS ~= original span RMS.
        amp = level * np.sqrt(2.0)
        tone = (amp * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)
        fn = min(fade_n, (i1 - i0) // 4)
        if fn > 0:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            tone[:fn] *= ramp
            tone[-fn:] *= ramp[::-1]
        out[i0:i1, 0] = tone
        out[i0:i1, 1] = tone
    return out


def write_bleep_sidecar(dest_media: Path, report: dict) -> Path:
    path = bleep_sidecar_path(dest_media)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def load_bleep_sidecar(media: Path) -> dict | None:
    path = bleep_sidecar_path(media)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _public_report(*, source: Path, wav: Path, spans: list[tuple[float, float]],
                   model_size: str, mode: str, transcribe_s: float, bleep_s: float,
                   hit_count: int, changed: bool, pad_s: float) -> dict:
    return {
        "schema": BLEEP_SCHEMA,
        "source": str(source),
        "wav": str(wav),
        "sha256": sha256_file(wav) if wav.exists() else "",
        "preset_note": "timestamps only; words are never written to this sidecar or to captions",
        "model": model_size,
        "transcript_mode": mode,
        "pad_s": pad_s,
        "bleep_hz": BLEEP_HZ,
        "count": hit_count,
        "spans": [{"start": round(a, 3), "end": round(b, 3)} for a, b in spans],
        "changed": changed,
        "transcribe_s": round(transcribe_s, 3),
        "bleep_s": round(bleep_s, 3),
    }


def bleep_wav(
    wav_path: Path,
    out_wav: Path,
    *,
    words: list[WordToken] | tuple[WordToken, ...] | None = None,
    transcript: TranscriptResult | None = None,
    source_path: Path | None = None,
    clip_stem: str | None = None,
    duration_s: float | None = None,
    model_size: str = "medium",
    pad_s: float = BLEEP_PAD_S,
    required_transcript: bool = True,
    sidecar_for: Path | None = None,
) -> BleepResult:
    """Bleep profanity in a wav. If words/transcript are omitted, transcribe the wav."""
    t0 = time.monotonic()
    tx = transcript
    extra_hits = []
    if words is None and tx is None:
        stem = clip_stem or wav_path.stem
        # Probe duration if needed.
        dur = duration_s
        if dur is None:
            probe = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav_path)])
            try:
                dur = float(probe.stdout.strip())
            except ValueError:
                dur = 0.0
        cands = transcribe_candidates(
            wav_path, stem, dur or 0.0, model_size=model_size, vad=False,
            required=required_transcript, n_enhance=2,
        )
        nonempty = [c for c in cands if c.words] or cands
        tx = max(nonempty, key=lambda c: transcript_quality_score(c.words, dur or 0.0))
        word_list = list(tx.words)
        good = [c for c in cands if transcript_quality_score(c.words, dur or 0.0) >= 8.0] or [tx]
        for c in good:
            extra_hits.extend(find_profanity(c.words))
    elif words is not None:
        word_list = list(words)
        tx = transcript or TranscriptResult(mode="provided", words=tuple(words))
    else:
        word_list = list(tx.words)
    transcribe_s = time.monotonic() - t0

    hits = find_profanity(word_list)
    if extra_hits:
        # Union swear spans from every good ASR pass, then unique-by-time+token.
        seen = {(round(h.start, 3), round(h.end, 3), h.token) for h in hits}
        for h in extra_hits:
            key = (round(h.start, 3), round(h.end, 3), h.token)
            if key not in seen:
                hits.append(h)
                seen.add(key)
    spans = merge_spans(hits, pad_s=pad_s)
    t1 = time.monotonic()
    samples = _read_f32_wav(wav_path)
    if spans:
        samples = apply_bleeps_to_samples(samples, spans)
        changed = True
    else:
        changed = False
    _write_f32_wav(out_wav, samples)
    bleep_s = time.monotonic() - t1
    report = _public_report(
        source=source_path or wav_path, wav=out_wav, spans=spans,
        model_size=model_size, mode=tx.mode if tx else "provided",
        transcribe_s=transcribe_s, bleep_s=bleep_s,
        hit_count=len(hits), changed=changed, pad_s=pad_s,
    )
    side = write_bleep_sidecar(sidecar_for, report) if sidecar_for is not None else None
    return BleepResult(
        wav_path=out_wav, sidecar_path=side, report=report, hits=hits,
        transcript=tx, transcribe_s=transcribe_s, bleep_s=bleep_s, changed=changed,
    )


def bleep_media(
    source: Path,
    dest: Path,
    *,
    ss: float | None = None,
    duration_s: float | None = None,
    work_dir: Path | None = None,
    model_size: str = "medium",
    words: list[WordToken] | tuple[WordToken, ...] | None = None,
    required_transcript: bool = True,
    loudnorm: bool = False,
    target_lufs: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    copy_video: bool = True,
) -> BleepResult:
    """Create a new media file with bleeped audio. Never overwrites `source`."""
    source = Path(source)
    dest = Path(dest)
    if dest.resolve() == source.resolve():
        raise BleepError(f"refusing to overwrite source file: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else dest.parent / (dest.stem + "_bleep_work")
    work.mkdir(parents=True, exist_ok=True)
    raw_wav = work / "source.wav"
    bleeped_wav = work / "bleeped.wav"
    extract_wav(source, raw_wav, ss=ss, duration_s=duration_s)
    result = bleep_wav(
        raw_wav, bleeped_wav, words=words, source_path=source,
        clip_stem=source.stem, duration_s=duration_s, model_size=model_size,
        required_transcript=required_transcript, sidecar_for=dest,
    )
    audio = bleeped_wav
    if loudnorm:
        from .render import measure_loudness
        stats = measure_loudness(bleeped_wav, target_lufs=target_lufs, target_tp=target_tp, target_lra=target_lra)
        ln_wav = work / "loudnorm.wav"
        af = (
            f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true"
        )
        r = _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                  "-i", str(bleeped_wav), "-af", af, "-ar", "48000", "-ac", "2",
                  "-c:a", "pcm_f32le", str(ln_wav)])
        if r.returncode != 0:
            raise BleepError(f"loudnorm failed: {r.stderr[-400:]}")
        audio = ln_wav

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if ss:
        cmd += ["-ss", f"{float(ss):.4f}"]
    if duration_s is not None:
        cmd += ["-t", f"{float(duration_s):.4f}"]
    cmd += ["-i", str(source), "-i", str(audio)]
    if copy_video:
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", str(dest)]
    r = _run(cmd)
    if r.returncode != 0 or not dest.exists():
        raise BleepError(f"mux failed for {dest}: {r.stderr[-800:]}")
    # Refresh sidecar sha256 to the finished media file (audio wav sha stays in "wav" report).
    result.report["output"] = str(dest)
    result.report["output_sha256"] = sha256_file(dest)
    write_bleep_sidecar(dest, result.report)
    result.sidecar_path = bleep_sidecar_path(dest)
    return result


# In-process cache so six account renders of the same source only transcribe once.
_BLEEP_CACHE: dict[tuple, BleepResult] = {}


def prepare_bleeped_wav(
    source: Path,
    out_wav: Path,
    *,
    ss: float = 0.0,
    duration_s: float | None = None,
    model_size: str = "medium",
    sidecar_for: Path | None = None,
) -> BleepResult:
    """Extract, transcribe, and bleep. Cached per (source, ss, duration, mtime, size)."""
    st = source.stat()
    key = (str(source.resolve()), round(float(ss), 4), None if duration_s is None else round(float(duration_s), 4),
           int(st.st_mtime_ns), int(st.st_size))
    cached = _BLEEP_CACHE.get(key)
    if cached and cached.wav_path.exists():
        if sidecar_for is not None:
            write_bleep_sidecar(sidecar_for, cached.report)
            cached = BleepResult(**{**cached.__dict__, "sidecar_path": bleep_sidecar_path(sidecar_for)})
        if out_wav.resolve() != cached.wav_path.resolve():
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            if not out_wav.exists() or sha256_file(out_wav) != sha256_file(cached.wav_path):
                out_wav.write_bytes(cached.wav_path.read_bytes())
        return cached
    work_wav = out_wav.parent / (out_wav.stem + "_src.wav")
    extract_wav(source, work_wav, ss=ss or None, duration_s=duration_s)
    result = bleep_wav(
        work_wav, out_wav, source_path=source, clip_stem=source.stem,
        duration_s=duration_s, model_size=model_size, required_transcript=True,
        sidecar_for=sidecar_for,
    )
    _BLEEP_CACHE[key] = result
    return result


def uncovered_profanity_spans(
    words: list[WordToken] | tuple[WordToken, ...],
    bleep_spans: list[tuple[float, float]] | None,
    *,
    overlap_slack_s: float = 0.04,
) -> list[ProfanityHit]:
    """Hits whose time range is not covered by a recorded bleep span."""
    hits = find_profanity(words)
    if not hits:
        return []
    spans = bleep_spans or []
    uncovered: list[ProfanityHit] = []
    for h in hits:
        covered = False
        for a, b in spans:
            # The word is covered if it mostly sits inside a padded bleep span.
            lo, hi = max(h.start, a), min(h.end, b)
            if hi - lo >= max(0.0, (h.end - h.start) * 0.5 - overlap_slack_s):
                covered = True
                break
            if a - overlap_slack_s <= h.start and h.end <= b + overlap_slack_s:
                covered = True
                break
        if not covered:
            uncovered.append(h)
    return uncovered


def assert_no_unbleeped_profanity(
    path: Path,
    *,
    transcript: TranscriptResult | None = None,
    model_size: str = "medium",
) -> dict:
    """Refuse a delivery file whose transcript still has uncovered profanity.

    If a matching bleep sidecar exists, words that fall inside its spans are
    treated as already bleeped (Whisper may still guess the word from context).
    Raises BleepError when uncovered hits remain or a required transcript fails.
    """
    path = Path(path)
    if not path.exists():
        raise BleepError(f"cannot check profanity: file does not exist: {path}")
    side = load_bleep_sidecar(path)
    spans: list[tuple[float, float]] = []
    if side and side.get("schema") == BLEEP_SCHEMA:
        # Prefer the sidecar for the current bytes. If sha does not match, still
        # use the timestamps as a hint but re-transcribe the current file.
        for sp in side.get("spans") or []:
            try:
                spans.append((float(sp["start"]), float(sp["end"])))
            except (KeyError, TypeError, ValueError):
                continue
    if transcript is None:
        probe = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", str(path)])
        try:
            dur = float(probe.stdout.strip())
        except ValueError:
            dur = 0.0
        try:
            transcript = transcribe_words(path, path.stem, dur, model_size=model_size,
                                          vad=False, required=True)
        except TranscribeError as exc:
            raise BleepError(f"cannot verify bleeps on {path}: {exc}") from exc
    uncovered = uncovered_profanity_spans(transcript.words, spans)
    report = {
        "ok": not uncovered,
        "unbleeped": len(uncovered),
        "bleep_spans": len(spans),
        "transcript_mode": transcript.mode,
        "word_count": len(transcript.words),
    }
    if uncovered:
        raise BleepError(
            f"{path} still has {len(uncovered)} unbleeped profanity span(s); "
            "run the bleep step before upload or schedule"
        )
    return report
