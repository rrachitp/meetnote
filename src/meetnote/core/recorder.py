"""Recording the microphone and the PC's own output (WASAPI loopback) at the same time.

Each source runs in its own thread, is converted to 16 kHz mono and written to its own WAV file, so
diarization can later tell *your* voice (microphone) from everyone else (system audio). On Windows the
loopback device is the default speaker opened as a microphone, which captures Zoom, Teams, Meet or any
browser call without extra drivers.

Sources are pluggable: tests use :class:`ArraySource` instead of real devices.
"""
from __future__ import annotations

import sys
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import SR, resample, rms_db


@dataclass
class Device:
    id: str
    name: str
    loopback: bool = False


def _soundcard():
    import warnings

    warnings.filterwarnings("ignore", module="soundcard")
    import soundcard as sc  # imported lazily: fails on Linux machines without PulseAudio

    return sc


def list_devices() -> tuple[list[Device], list[Device]]:
    """(microphones, speakers usable for loopback). Empty lists if no audio system is available."""
    try:
        sc = _soundcard()
        mics = [Device(str(m.id), m.name) for m in sc.all_microphones(include_loopback=False)]
        spk = [Device(str(s.id), s.name, True) for s in sc.all_speakers()]
        return mics, spk
    except Exception:
        return [], []


class _Com:
    """WASAPI needs COM initialised in every thread that touches audio devices."""

    def __enter__(self):
        self.ok = False
        if sys.platform == "win32":
            import ctypes

            self.ok = ctypes.windll.ole32.CoInitializeEx(None, 0) in (0, 1)  # S_OK, S_FALSE
        return self

    def __exit__(self, *exc):
        if self.ok:
            import ctypes

            ctypes.windll.ole32.CoUninitialize()


class SoundcardSource:
    """A microphone or (``loopback=True``) a speaker captured with the ``soundcard`` package."""

    def __init__(self, device_id: str = "", loopback: bool = False, rate: int = 48_000):
        self.device_id, self.loopback, self.rate = device_id, loopback, rate

    def frames(self, stop: threading.Event, block: float = 0.1):
        with _Com():
            sc = _soundcard()
            if self.loopback:
                spk = sc.get_speaker(self.device_id) if self.device_id else sc.default_speaker()
                dev = sc.get_microphone(str(spk.name), include_loopback=True)
            else:
                dev = sc.get_microphone(self.device_id) if self.device_id else sc.default_microphone()
            with dev.recorder(samplerate=self.rate, blocksize=int(self.rate * block)) as rec:
                while not stop.is_set():
                    data = rec.record(numframes=int(self.rate * block))
                    mono = data.mean(axis=1) if data.ndim == 2 else data
                    yield resample(mono.astype(np.float32), self.rate, SR)


class ArraySource:
    """Plays back a NumPy array in real time (or faster) - used by tests and demos."""

    def __init__(self, audio: np.ndarray, speed: float = 1.0):
        self.audio, self.speed = audio.astype(np.float32), speed

    def frames(self, stop: threading.Event, block: float = 0.1):
        n = int(SR * block)
        for i in range(0, len(self.audio), n):
            if stop.is_set():
                return
            if self.speed:
                time.sleep(block / self.speed)
            yield self.audio[i:i + n]
        while not stop.is_set():  # source ran out: keep the clock going with silence
            if self.speed:
                time.sleep(block / self.speed)
            yield np.zeros(n, np.float32)


class Recorder:
    """Record several sources to ``<name>.wav`` files in ``folder``.

    ``on_level(name, dbfs)`` is called ~10x per second per source, ``on_audio(mixed_chunk)`` whenever all
    sources delivered the next 0.1 s (used for live captions)."""

    def __init__(self, folder: Path, sources: dict, on_level: Callable[[str, float], None] | None = None,
                 on_audio: Callable[[np.ndarray], None] | None = None):
        self.folder = Path(folder)
        self.sources = sources
        self.on_level, self.on_audio = on_level, on_audio
        self.stop_event = threading.Event()
        self.threads: list[threading.Thread] = []
        self.errors: dict[str, str] = {}
        self.samples: dict[str, int] = {k: 0 for k in sources}
        self._pending: dict[str, list[np.ndarray]] = {k: [] for k in sources}
        self._lock = threading.Lock()
        self.started = 0.0

    @property
    def elapsed(self) -> float:
        return time.time() - self.started if self.started else 0.0

    def start(self) -> None:
        self.started = time.time()
        for name, src in self.sources.items():
            t = threading.Thread(target=self._run, args=(name, src), daemon=True, name=f"rec-{name}")
            self.threads.append(t)
            t.start()

    def _run(self, name: str, src) -> None:
        path = self.folder / f"{name}.wav"
        try:
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                for chunk in src.frames(self.stop_event):
                    w.writeframes((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())
                    self.samples[name] += len(chunk)
                    if self.on_level:
                        self.on_level(name, rms_db(chunk))
                    if self.on_audio:
                        self._push(name, chunk)
        except Exception as e:  # device unplugged, no permission, no loopback support...
            self.errors[name] = f"{type(e).__name__}: {e}"

    def _push(self, name: str, chunk: np.ndarray) -> None:
        with self._lock:
            self._pending[name].append(chunk)
            live = [k for k in self._pending if k not in self.errors]
            if all(self._pending[k] for k in live):
                parts = [self._pending[k].pop(0) for k in live]
                n = min(len(p) for p in parts)
                mixed = np.sum([p[:n] for p in parts], axis=0) / max(1, len(parts)) * (1.5 if len(parts) > 1 else 1)
                self.on_audio(np.clip(mixed, -1, 1).astype(np.float32))

    def stop(self) -> dict[str, Path]:
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=3)
        return {k: self.folder / f"{k}.wav" for k in self.sources if (self.folder / f"{k}.wav").exists()
                and self.samples[k] > 0}


def mix_files(paths: dict[str, Path], out: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Mix the recorded channels into one mono file (each channel peak-normalised so a quiet mic is still heard)."""
    from .audio import read_wav, write_wav

    chans = {}
    for k, p in paths.items():
        a, _sr = read_wav(p)
        chans[k] = a
    n = max((len(a) for a in chans.values()), default=0)
    mix = np.zeros(n, np.float32)
    for a in chans.values():
        peak = float(np.percentile(np.abs(a), 99.9)) if len(a) else 0.0
        gain = min(8.0, 0.5 / peak) if peak > 1e-4 else 1.0
        mix[:len(a)] += a * gain
    if len(chans) > 1:
        mix /= len(chans)
    mix = np.clip(mix, -1, 1)
    write_wav(out, mix)
    padded = {k: np.pad(a, (0, n - len(a))) for k, a in chans.items()}
    return mix, padded
