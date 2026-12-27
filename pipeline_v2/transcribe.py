"""Word-level speech transcription boundary with faster-whisper support and stub fallback."""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .captions import parse_clip_stem


@dataclass(frozen=True)
class WordToken:
    word: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptResult:
    mode: str  # "faster_whisper" or "stub_todo"
    words: tuple[WordToken, ...]
    note: str = ""


def _stub_words(clip_stem: str, duration_s: float) -> TranscriptResult:
    # TODO: install faster-whisper (`pip install faster-whisper`) and cache a local
    # Whisper model (e.g. `small.en`) for real speech-aligned word timestamps.
    ident = parse_clip_stem(clip_stem)
    script = [
        ident.creator_name.upper(),
        "IN",
        "VICE",
        "CITY",
        "WAIT",
        "FOR",
        "THIS",
        "MOMENT",
        "RIGHT",
        "HERE",
        "NO",
        "WAY",
    ]
    usable_start = 1.35
    usable_end = max(usable_start + 1.5, min(duration_s - 0.5, 16.0))
    step = (usable_end - usable_start) / len(script)
    words: list[WordToken] = []
    for idx, w in enumerate(script):
        st = round(usable_start + idx * step, 2)
        en = round(min(usable_end, st + max(0.28, step * 0.92)), 2)
        words.append(WordToken(word=w, start=st, end=en))
    return TranscriptResult(
        mode="stub_todo",
        words=tuple(words),
        note="TODO: faster-whisper not installed; using deterministic timed word stub",
    )


_WHISPER_MODELS: dict[str, object] = {}


class TranscribeError(RuntimeError):
    """Raised when a real transcript is required but Whisper is unavailable."""


def get_whisper_model(model_size: str = "small"):
    """Process-level cache so a 15-clip batch does not reload the model each time."""
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    key = str(model_size)
    model = _WHISPER_MODELS.get(key)
    if model is None:
        model = WhisperModel(key, device="auto", compute_type="int8")
        _WHISPER_MODELS[key] = model
    return model



_HALLUCINATION_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
)

_ASR_ENHANCE_AF = (
    "highpass=f=200,lowpass=f=6000,"
    "acompressor=threshold=-20dB:ratio=4:attack=5:release=80,"
    "loudnorm=I=-16:TP=-1.5:LRA=11"
)
_ASR_LIGHT_AF = (
    "highpass=f=200,lowpass=f=6000,"
    "acompressor=threshold=-20dB:ratio=4:attack=5:release=80"
)


def transcript_quality_score(words: list[WordToken] | tuple[WordToken, ...], duration_s: float) -> float:
    """Higher is better. Penalize empty, truncated, looping, or outro-hallucinated transcripts."""
    if not words:
        return -100.0
    tokens = [w.word.strip() for w in words if w.word.strip()]
    if not tokens:
        return -100.0
    last = max(float(w.end) for w in words)
    lowered = [t.lower() for t in tokens]
    unique = len(set(lowered))
    ratio = unique / len(lowered)
    text = " ".join(lowered)
    score = last + 2.0 * unique + 10.0 * ratio
    if any(p in text for p in _HALLUCINATION_PHRASES):
        score -= 20.0
    if ratio < 0.35 and len(lowered) >= 8:
        score -= 30.0
    if duration_s and last < 0.4 * float(duration_s) and float(duration_s) > 8:
        score -= 10.0
    return score


def _extract_asr_wav(source: Path, dest: Path, af: str | None) -> bool:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
    ]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "wav", str(dest)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and dest.exists() and dest.stat().st_size > 100


def _decode_words(model, wav_path: Path, vad: bool) -> list[WordToken]:
    segments, _ = model.transcribe(
        str(wav_path),
        word_timestamps=True,
        vad_filter=vad,
        language="en",
        condition_on_previous_text=False,
        beam_size=5,
        temperature=0.0,
    )
    tokens: list[WordToken] = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            txt = (w.word or "").strip()
            if txt:
                tokens.append(WordToken(word=txt, start=float(w.start), end=float(w.end)))
    return tokens


def transcribe_candidates(
    video_path: Path,
    clip_stem: str,
    duration_s: float,
    model_size: str = "small",
    vad: bool = False,
    required: bool = False,
    n_enhance: int = 2,
) -> list[TranscriptResult]:
    """Return one or more word-level transcripts for the same clip.

    Noisy stream audio is decoded more than once on a speech-enhanced copy so a
    single drop-out does not miss a swear. Callers should union profanity hits
    across candidates that pass transcript_quality_score.
    """
    if os.environ.get("PIPELINE_V2_FORCE_STUB_STT") == "1":
        if required:
            raise TranscribeError("PIPELINE_V2_FORCE_STUB_STT is set; a real transcript is required")
        return [_stub_words(clip_stem, duration_s)]

    try:
        model = get_whisper_model(model_size)
    except ImportError:
        if required:
            raise TranscribeError("faster-whisper is not installed")
        return [_stub_words(clip_stem, duration_s)]

    results: list[TranscriptResult] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        enh = tmp / "enhance.wav"
        if not _extract_asr_wav(video_path, enh, _ASR_ENHANCE_AF):
            if required:
                raise TranscribeError(f"audio extract failed for {video_path}")
            return [_stub_words(clip_stem, duration_s)]
        words_lists: list[list[WordToken]] = []
        for _ in range(max(1, int(n_enhance))):
            words_lists.append(_decode_words(model, enh, vad))
        if not any(transcript_quality_score(w, duration_s) >= 8.0 for w in words_lists):
            for name, af in (("light", _ASR_LIGHT_AF), ("raw", None)):
                wav = tmp / f"{name}.wav"
                if _extract_asr_wav(video_path, wav, af):
                    words_lists.append(_decode_words(model, wav, vad))
        for words in words_lists:
            results.append(TranscriptResult(mode="faster_whisper", words=tuple(words)))
    if not results:
        if required:
            return [TranscriptResult(mode="faster_whisper", words=tuple(), note="no words detected")]
        return [_stub_words(clip_stem, duration_s)]
    return results


def transcribe_words(
    video_path: Path,
    clip_stem: str,
    duration_s: float,
    model_size: str = "small",
    vad: bool = False,
    required: bool = False,
) -> TranscriptResult:
    """Return word-level timestamps using faster-whisper if installed, else deterministic stub.

    Default model is `small` (already cached on this box). VAD is off by default so
    short reactions are not dropped. Set required=True to fail instead of stubbing
    (upload-gate and production bleeps). Picks the highest-scoring candidate from
    transcribe_candidates.
    """
    cands = transcribe_candidates(
        video_path, clip_stem, duration_s,
        model_size=model_size, vad=vad, required=required, n_enhance=2,
    )
    nonempty = [c for c in cands if c.words] or cands
    return max(nonempty, key=lambda c: transcript_quality_score(c.words, duration_s))
