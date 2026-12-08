import numpy as np

from conftest import SR, voice
from meetnote.core.audio import (
    Segment, fmt_time, merge_turns, parse_transcript, read_wav, resample, to_srt, to_vtt, write_wav,
)
from meetnote.core.features import deltas, fbank, mel_banks, mfcc, vad


def test_wav_roundtrip(tmp_path):
    a = (np.sin(np.linspace(0, 100, SR)) * 0.5).astype(np.float32)
    write_wav(tmp_path / "x.wav", a)
    b, sr = read_wav(tmp_path / "x.wav")
    assert sr == SR and len(b) == len(a) and np.abs(a - b).max() < 1e-3


def test_resample_keeps_duration_and_tone():
    sr_in = 48000
    t = np.arange(sr_in) / sr_in
    a = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    b = resample(a, sr_in, SR)
    assert len(b) == SR
    peak = np.argmax(np.abs(np.fft.rfft(b))) * SR / len(b)
    assert abs(peak - 440) < 2


def test_vtt_srt_roundtrip():
    segs = [Segment(1.0, 3.5, "Hello there.", "S1"), Segment(4.0, 6.25, "Hi Priya!", "S2")]
    names = {"S1": "Priya", "S2": "Rahul"}
    for fmt in (to_vtt, to_srt):
        back = parse_transcript(fmt(segs, names))
        assert [(s.start, s.end, s.speaker, s.text) for s in back] == [
            (1.0, 3.5, "Priya", "Hello there."), (4.0, 6.25, "Rahul", "Hi Priya!")]
    assert fmt_time(3725) == "1:02:05" and fmt_time(65) == "01:05"


def test_merge_turns_joins_same_speaker():
    segs = [Segment(0, 1, "a", "S1"), Segment(1.2, 2, "b", "S1"), Segment(2.5, 3, "c", "S2")]
    turns = merge_turns(segs)
    assert [(t.speaker, t.text) for t in turns] == [("S1", "a b"), ("S2", "c")]


def test_features_shapes():
    a = voice(1.0, 150, (500, 1500))
    f = fbank(a)
    assert f.shape == (98, 80) and np.isfinite(f).all()
    m = mfcc(a)
    assert m.shape == (98, 20)
    assert deltas(m).shape == m.shape
    banks = mel_banks(80)
    assert banks.shape == (80, 257) and (banks.sum(axis=1) > 0).all()


def test_vad_finds_speech_regions():
    sil = np.zeros(SR, np.float32)
    a = np.concatenate([sil, voice(1.5, 150, (500, 1500)), sil, voice(1.0, 200, (700, 1200)), sil])
    a += np.random.default_rng(0).normal(0, 1e-4, len(a)).astype(np.float32)
    regions = vad(a)
    assert len(regions) == 2
    assert abs(regions[0][0] - 1.0) < 0.1 and abs(regions[1][1] - 4.5) < 0.1
