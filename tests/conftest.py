import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SR = 16000


def voice(seconds: float, f0: float, formants: tuple[float, ...], seed: int = 0) -> np.ndarray:
    """A crude synthetic 'voice': harmonics of f0 shaped by formant bumps, with syllable-rate modulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0_t = f0 * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(f0_t) / SR
    out = np.zeros_like(t)
    for h in range(1, int(4000 / f0)):
        amp = sum(np.exp(-((h * f0 - f) / 160.0) ** 2) for f in formants) + 0.02
        out += amp * np.sin(h * phase)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6)) ** 2
    out = out * env
    return (0.1 * out / (np.abs(out).max() + 1e-9)).astype(np.float32)


VOICES = {"A": (110.0, (500.0, 1500.0, 2500.0)), "B": (220.0, (800.0, 1200.0, 3000.0)),
          "C": (160.0, (350.0, 2200.0, 3200.0))}


@pytest.fixture()
def conversation():
    """Alternating synthetic speakers with short pauses: returns audio and reference turns."""
    order = ["A", "B", "A", "C", "B", "A", "C", "B"]
    pieces, turns, t = [], [], 0.0
    for i, spk in enumerate(order):
        gap = np.zeros(int(0.4 * SR), np.float32)
        f0, fm = VOICES[spk]
        v = voice(2.5 + (i % 3) * 0.7, f0, fm, seed=i)
        pieces += [gap, v]
        t += 0.4
        turns.append((round(t, 3), round(t + len(v) / SR, 3), spk))
        t += len(v) / SR
    audio = np.concatenate(pieces + [np.zeros(SR // 2, np.float32)])
    audio += np.random.default_rng(1).normal(0, 1e-3, len(audio)).astype(np.float32)
    return audio, turns


class FakeTranscriber:
    """Returns fixed segments (used instead of Whisper in tests)."""

    name = "fake"

    def __init__(self, segments):
        self.segments = segments

    def transcribe(self, audio, progress=None, stop=None, prompt="", offset=0.0, vad=True):
        if progress:
            progress(1.0)
        from meetnote.core.audio import Segment

        segs = [Segment(s.start + offset, s.end + offset, s.text, "", list(s.words)) for s in self.segments]
        return segs, {"language": "en", "engine": "fake", "seconds": 0.0}


@pytest.fixture()
def home(tmp_path):
    return tmp_path / "home"
