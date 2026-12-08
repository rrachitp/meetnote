"""Speech features from scratch in NumPy: Kaldi-style log-mel filterbanks, MFCCs and an energy VAD.

The filterbank follows Kaldi's ``compute-fbank`` defaults (25 ms Povey window, 10 ms hop, DC removal,
0.97 pre-emphasis, 512-point FFT, triangular mel filters from 20 Hz to Nyquist), which is what the
WeSpeaker speaker-embedding models were trained on.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .audio import SR

FRAME = 400   # 25 ms at 16 kHz
HOP = 160     # 10 ms
NFFT = 512


def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)


@lru_cache(maxsize=8)
def mel_banks(n_mels: int = 80, sr: int = SR, nfft: int = NFFT, low: float = 20.0, high: float = 0.0) -> np.ndarray:
    """Kaldi-style triangular filters, shape (n_mels, nfft // 2 + 1)."""
    high = high if high > 0 else sr / 2 + high
    m_lo, m_hi = _mel(low), _mel(high)
    centers = np.linspace(m_lo, m_hi, n_mels + 2)
    fft_mel = _mel(np.arange(nfft // 2 + 1) * sr / nfft)
    banks = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = centers[m], centers[m + 1], centers[m + 2]
        up = (fft_mel - left) / (center - left)
        down = (right - fft_mel) / (right - center)
        banks[m] = np.maximum(0.0, np.minimum(up, down))
    return banks


@lru_cache(maxsize=2)
def _povey(n: int = FRAME) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))) ** 0.85


def frames(audio: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    """Slice into overlapping frames (Kaldi ``snip_edges=true``): shape (n_frames, frame)."""
    a = np.asarray(audio, dtype=np.float32)
    if len(a) < frame:
        return np.zeros((0, frame), dtype=np.float32)
    n = 1 + (len(a) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return a[idx]


def power_spectrum(audio: np.ndarray, scale: float = 32768.0) -> np.ndarray:
    fr = frames(audio) * scale  # Kaldi works on int16-range samples
    if len(fr) == 0:
        return np.zeros((0, NFFT // 2 + 1), dtype=np.float32)
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    fr = fr * _povey()
    spec = np.fft.rfft(fr, n=NFFT, axis=1)
    return (spec.real ** 2 + spec.imag ** 2).astype(np.float32)


def fbank(audio: np.ndarray, n_mels: int = 80) -> np.ndarray:
    """Log-mel filterbank energies, shape (n_frames, n_mels)."""
    p = power_spectrum(audio)
    return np.log(np.maximum(p @ mel_banks(n_mels).T, np.finfo(np.float32).eps)).astype(np.float32)


@lru_cache(maxsize=4)
def _dct(n_in: int, n_out: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    m = np.cos(np.pi / n_in * (n + 0.5) * k) * np.sqrt(2.0 / n_in)
    m[0] /= np.sqrt(2.0)
    return m.astype(np.float32)


def mfcc(audio: np.ndarray, n_mfcc: int = 20, n_mels: int = 40) -> np.ndarray:
    """MFCCs (DCT-II of 40 log-mel energies), shape (n_frames, n_mfcc)."""
    return fbank(audio, n_mels) @ _dct(n_mels, n_mfcc).T


def deltas(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Regression deltas over +-``width`` frames (HTK formula)."""
    if len(feat) == 0:
        return feat
    pad = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    num = sum(k * (pad[width + k:len(feat) + width + k] - pad[width - k:len(feat) + width - k])
              for k in range(1, width + 1))
    return num / (2 * sum(k * k for k in range(1, width + 1)))


def frame_energy_db(audio: np.ndarray) -> np.ndarray:
    fr = frames(audio)
    return 10 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-10)


def vad(audio: np.ndarray, min_speech: float = 0.25, min_gap: float = 0.3) -> list[tuple[float, float]]:
    """Energy voice-activity detection with an adaptive threshold.

    Threshold sits 30% of the way from the noise floor (10th percentile) to loud speech (95th percentile),
    and never below -55 dBFS. Short gaps are bridged and very short bursts dropped. Returns (start, end) seconds.
    """
    e = frame_energy_db(audio)
    if len(e) == 0:
        return []
    lo, hi = np.percentile(e, 10), np.percentile(e, 95)
    thr = max(lo + 0.3 * (hi - lo), -55.0)
    if hi - lo < 6:  # no dynamics: all speech or all silence
        return [(0.0, len(audio) / SR)] if hi > -45 else []
    on = e > thr
    regions, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append([start, i])
            start = None
    if start is not None:
        regions.append([start, len(on)])
    t = lambda f: f * HOP / SR
    merged: list[list[float]] = []
    for s, e_ in regions:
        s_t, e_t = t(s), t(e_) + FRAME / SR
        if merged and s_t - merged[-1][1] < min_gap:
            merged[-1][1] = e_t
        else:
            merged.append([s_t, e_t])
    return [(round(s, 3), round(e_, 3)) for s, e_ in merged if e_ - s >= min_speech]
