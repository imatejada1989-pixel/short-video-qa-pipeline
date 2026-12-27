"""Profanity bleeps: synthetic dirty audio is toned, clean audio is untouched."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline_v2.bleep import (
    BLEEP_HZ,
    BLEEP_SCHEMA,
    BleepError,
    _read_f32_wav,
    _write_f32_wav,
    apply_bleeps_to_samples,
    assert_no_unbleeped_profanity,
    bleep_media,
    bleep_sidecar_path,
    bleep_wav,
    sha256_file,
)
from pipeline_v2.profanity import FALSE_POSITIVES, find_profanity, is_profanity, merge_spans, normalize_token
from pipeline_v2.quality_gate import QualityGateError, assert_upload_allowed
from pipeline_v2.transcribe import WordToken, transcript_quality_score

OUT = ROOT / "tests" / "outputs" / "bleep"
SR = 48000


def _tone(seconds: float, hz: float, amp: float = 0.1) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    sig = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return np.stack([sig, sig], axis=1)


def _peak_hz(samples: np.ndarray) -> float:
    mono = samples.mean(axis=1)
    n = mono.size
    spec = np.abs(np.fft.rfft(mono * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    return float(freqs[int(np.argmax(spec[1:])) + 1])


def _mux_color(wav: Path, dest: Path, seconds: float = 2.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", f"color=c=0x1a1a2e:s=1080x1920:r=30:d={seconds}",
         "-i", str(wav), "-shortest",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
         "-movflags", "+faststart", str(dest)],
        capture_output=True, text=True,
    )
    if r.returncode or not dest.exists():
        raise RuntimeError(r.stderr[-800:])
    return dest


class TestProfanityList(unittest.TestCase):
    def test_hits_variants_and_mishearings(self) -> None:
        for w in ("fuck", "FUCKING", "f*ck", "fuuuck", "fcking", "shit", "shiiit",
                  "bullshit", "bitch", "dumbass", "asshole", "goddamn", "nigger"):
            self.assertTrue(is_profanity(w), w)
        for w in ("f***ing", "f***", "s***", "A*****e", "a**", "****", "***!"):
            self.assertTrue(is_profanity(w), w)

    def test_false_positives_are_safe(self) -> None:
        for w in ("assassin", "class", "classic", "pass", "helicopter", "shoot",
                  "shirt", "ninja", "fork", "duck", "washington", "asset", "grass"):
            self.assertFalse(is_profanity(w), w)
            self.assertIn(normalize_token(w), FALSE_POSITIVES | {normalize_token(w)})

    def test_find_and_merge_pads(self) -> None:
        words = [
            WordToken("hello", 0.0, 0.3),
            WordToken("fuck", 1.00, 1.20),
            WordToken("shit", 1.22, 1.40),
            WordToken("there", 2.0, 2.3),
        ]
        hits = find_profanity(words)
        self.assertEqual(len(hits), 2)
        spans = merge_spans(hits, pad_s=0.05)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 0.95, places=2)
        self.assertAlmostEqual(spans[0][1], 1.45, places=2)


class TestBleepAudio(unittest.TestCase):
    def setUp(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        self.tmpdir = tempfile.TemporaryDirectory(prefix="bleep_t_")
        self.dir = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_dirty_span_becomes_1khz_and_neighbors_stay(self) -> None:
        # 2 s of 400 Hz, with a louder 400 Hz burst we will label as the swear.
        samples = _tone(2.0, 400.0, 0.08)
        src = self.dir / "dirty.wav"
        out = self.dir / "dirty_bleeped.wav"
        _write_f32_wav(src, samples)
        before = samples.copy()
        result = bleep_wav(
            src, out,
            words=[WordToken("hello", 0.1, 0.4), WordToken("fuck", 0.80, 1.20), WordToken("ok", 1.6, 1.9)],
            required_transcript=False,
            sidecar_for=out,
        )
        self.assertTrue(result.changed)
        self.assertEqual(result.report["schema"], BLEEP_SCHEMA)
        self.assertEqual(result.report["count"], 1)
        self.assertNotIn("fuck", json.dumps(result.report))
        self.assertTrue(bleep_sidecar_path(out).exists())
        after = _read_f32_wav(out)
        # Outside the padded span (~0.75–1.25) the 400 Hz bed is unchanged.
        mid0, mid1 = int(0.80 * SR), int(1.20 * SR)
        self.assertLess(np.max(np.abs(after[: int(0.70 * SR)] - before[: int(0.70 * SR)])), 1e-6)
        self.assertLess(np.max(np.abs(after[int(1.30 * SR):] - before[int(1.30 * SR):])), 1e-6)
        peak = _peak_hz(after[mid0:mid1])
        self.assertAlmostEqual(peak, BLEEP_HZ, delta=30)

    def test_clean_clip_is_untouched(self) -> None:
        samples = _tone(2.0, 400.0, 0.08)
        src = self.dir / "clean.wav"
        out = self.dir / "clean_out.wav"
        _write_f32_wav(src, samples)
        src_hash = sha256_file(src)
        result = bleep_wav(
            src, out,
            words=[WordToken("hello", 0.2, 0.5), WordToken("there", 0.8, 1.1), WordToken("helicopter", 1.3, 1.7)],
            required_transcript=False,
            sidecar_for=out,
        )
        self.assertFalse(result.changed)
        self.assertEqual(result.report["count"], 0)
        self.assertEqual(sha256_file(out), src_hash)

    def test_gate_refuses_unbleeped_and_accepts_bleeped_or_clean(self) -> None:
        dirty_wav = self.dir / "gate_dirty.wav"
        clean_wav = self.dir / "gate_clean.wav"
        _write_f32_wav(dirty_wav, _tone(2.0, 400.0, 0.1))
        _write_f32_wav(clean_wav, _tone(2.0, 400.0, 0.1))
        dirty_words = (WordToken("oh", 0.2, 0.4), WordToken("shit", 0.9, 1.2))
        clean_words = (WordToken("oh", 0.2, 0.4), WordToken("wow", 0.9, 1.2))

        with self.assertRaises(BleepError):
            assert_no_unbleeped_profanity(
                dirty_wav, transcript=__import__("pipeline_v2.transcribe", fromlist=["TranscriptResult"]).TranscriptResult(
                    mode="provided", words=dirty_words
                )
            )

        bleeped = self.dir / "gate_bleeped.wav"
        result = bleep_wav(dirty_wav, bleeped, words=list(dirty_words), required_transcript=False, sidecar_for=bleeped)
        self.assertTrue(result.changed)
        # Even if a transcriber still emits the word, the sidecar span covers it.
        from pipeline_v2.transcribe import TranscriptResult
        report = assert_no_unbleeped_profanity(bleeped, transcript=TranscriptResult(mode="provided", words=dirty_words))
        self.assertTrue(report["ok"])
        report_clean = assert_no_unbleeped_profanity(
            clean_wav, transcript=TranscriptResult(mode="provided", words=clean_words)
        )
        self.assertTrue(report_clean["ok"])
        self.assertEqual(report_clean["unbleeped"], 0)


class TestBleepOnMuxedClip(unittest.TestCase):
    def test_bleep_media_copies_video_and_writes_sidecar_without_words(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bleep_m_") as tmp:
            tmpp = Path(tmp)
            wav = tmpp / "in.wav"
            _write_f32_wav(wav, _tone(2.0, 400.0, 0.1))
            src = tmpp / "in.mp4"
            dest = tmpp / "out.mp4"
            _mux_color(wav, src, 2.0)
            src_hash = sha256_file(src)
            result = bleep_media(
                src, dest,
                words=[WordToken("fuck", 0.8, 1.2)],
                required_transcript=False,
                copy_video=True,
            )
            self.assertTrue(dest.exists())
            self.assertNotEqual(sha256_file(dest), src_hash)
            self.assertTrue(src.exists())  # source was not replaced
            side = json.loads(bleep_sidecar_path(dest).read_text(encoding="utf-8"))
            self.assertEqual(side["count"], 1)
            self.assertEqual(len(side["spans"]), 1)
            self.assertNotIn("fuck", json.dumps(side).lower())
            self.assertEqual(result.report["count"], 1)


if __name__ == "__main__":
    unittest.main()


class TestTranscriptScore(unittest.TestCase):
    def test_loop_scores_worse_than_varied_speech(self) -> None:
        loop = [WordToken("Fuck!", i * 0.6, i * 0.6 + 0.3) for i in range(14)]
        good = [
            WordToken(w, i * 0.4, i * 0.4 + 0.3)
            for i, w in enumerate("Fuck this, hey how are you this is what you like huh".split())
        ]
        self.assertLess(transcript_quality_score(loop, 22.0), transcript_quality_score(good, 22.0))
        self.assertLess(transcript_quality_score(loop, 22.0), 8.0)

    def test_outro_hallucination_is_penalized(self) -> None:
        words = [WordToken("Thanks", 6.0, 6.3), WordToken("for", 6.3, 6.5), WordToken("watching!", 6.5, 7.0)]
        speech = [WordToken("hello", 0.2, 0.5), WordToken("there", 0.6, 0.9), WordToken("everyone", 8.0, 8.4)]
        self.assertLess(transcript_quality_score(words, 22.0), transcript_quality_score(speech, 22.0))
