"""Speech-to-text with faster-whisper (CTranslate2), word timestamps, and word error rate scoring."""
from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from .audio import SR, Segment, Word

MODELS = ["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"]


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_device(device: str) -> tuple[str, str]:
    if device == "cpu":
        return "cpu", "int8"
    if device in ("cuda", "auto"):
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "float16"
        except Exception:
            pass
    return "cpu", "int8"


@lru_cache(maxsize=2)
def load_model(size: str, device: str = "auto"):
    from faster_whisper import WhisperModel

    dev, ctype = _resolve_device(device)
    return WhisperModel(size, device=dev, compute_type=ctype)


class WhisperTranscriber:
    def __init__(self, model: str = "base", language: str = "auto", device: str = "auto"):
        if not whisper_available():
            raise RuntimeError("Transcription needs faster-whisper: pip install faster-whisper")
        self.model_name, self.language, self.device = model, language, device

    @property
    def name(self) -> str:
        return f"whisper-{self.model_name}"

    def transcribe(self, audio: np.ndarray, progress: Callable[[float], None] | None = None,
                   stop: threading.Event | None = None, prompt: str = "", offset: float = 0.0,
                   vad: bool = True) -> tuple[list[Segment], dict]:
        model = load_model(self.model_name, self.device)
        lang = None if self.language in ("", "auto") else self.language
        t0 = time.perf_counter()
        it, info = model.transcribe(audio.astype(np.float32), language=lang, vad_filter=vad, word_timestamps=True,
                                    initial_prompt=prompt or None, condition_on_previous_text=False)
        dur = max(1e-6, len(audio) / SR)
        segs: list[Segment] = []
        for s in it:
            if stop is not None and stop.is_set():
                break
            words = [Word(w.start + offset, w.end + offset, w.word) for w in (s.words or [])]
            text = s.text.strip()
            if text:
                segs.append(Segment(s.start + offset, s.end + offset, text, "", words))
            if progress:
                progress(min(1.0, s.end / dur))
        secs = time.perf_counter() - t0
        return segs, {"language": info.language, "language_probability": round(info.language_probability, 3),
                      "seconds": round(secs, 2), "realtime_factor": round(secs / dur, 3), "engine": self.name}


class LiveCaptioner:
    """Transcribes a growing recording in ~15 s chunks cut at the quietest point, for live captions.

    ``feed`` audio as it arrives; ``poll`` returns new caption segments when a chunk is complete.
    The final transcript is re-done on the whole file after recording (better context, better quality).
    """

    def __init__(self, transcriber, chunk: float = 15.0):
        self.t = transcriber
        self.chunk = chunk
        self.buf = np.zeros(0, dtype=np.float32)
        self.offset = 0.0
        self.prompt = ""

    def feed(self, audio: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])

    def ready(self) -> bool:
        return len(self.buf) >= self.chunk * SR

    def poll(self, final: bool = False) -> list[Segment]:
        if not final and not self.ready():
            return []
        if len(self.buf) < SR // 2:
            return []
        cut = len(self.buf) if final else self._quiet_cut()
        chunk, self.buf = self.buf[:cut], self.buf[cut:]
        segs, _ = self.t.transcribe(chunk, prompt=self.prompt, offset=self.offset, vad=True)
        self.offset += cut / SR
        if segs:
            self.prompt = " ".join(s.text for s in segs)[-200:]
        return segs

    def _quiet_cut(self) -> int:
        """Cut in the quietest 100 ms of the last 3 s of the chunk, so words are not split."""
        end = int(self.chunk * SR)
        lo = max(0, end - 3 * SR)
        region = self.buf[lo:end]
        if len(region) < SR // 10:
            return end
        step = SR // 10
        energies = [float(np.mean(region[i:i + step] ** 2)) for i in range(0, len(region) - step, step)]
        return lo + int(np.argmin(energies)) * step + step // 2


# ---------------------------------------------------------------- WER

def normalize(text: str) -> list[str]:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def wer(reference: str, hypothesis: str) -> dict:
    """Word error rate with Levenshtein alignment: (substitutions + deletions + insertions) / reference words."""
    r, h = normalize(reference), normalize(hypothesis)
    n, m = len(r), len(h)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = r[i - 1]
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ri != h[j - 1]))
    return {"wer": d[n, m] / max(1, n), "errors": int(d[n, m]), "words": n}
