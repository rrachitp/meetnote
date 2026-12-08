"""Speaker embeddings for diarization.

* :class:`MfccEmbedder` - built in, no model: mean and standard deviation of MFCCs and their deltas over a
  window, after normalising the whole recording. Fast and dependency-free, but it also captures the
  room and the microphone, so it separates speakers best when they sound clearly different.
* :class:`NeuralEmbedder` - WeSpeaker ResNet34 (VoxCeleb, Apache-2.0) run with ONNX Runtime on 80-dim
  Kaldi filterbanks. Downloaded once (26 MB) into the app folder; no PyTorch needed.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from .audio import SR
from .features import deltas, fbank, mfcc

WESPEAKER_URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/main/voxceleb_resnet34.onnx"
WESPEAKER_FILE = "voxceleb_resnet34.onnx"


class MfccEmbedder:
    name = "mfcc"

    def prepare(self, audio: np.ndarray) -> None:
        """Compute features for the whole recording once and normalise them (CMVN)."""
        f = mfcc(audio, n_mfcc=20)[:, 1:]  # drop c0 (loudness)
        self._f = np.concatenate([f, deltas(f)], axis=1)
        mu, sd = self._f.mean(axis=0), self._f.std(axis=0) + 1e-6
        self._f = (self._f - mu) / sd

    def embed(self, windows: list[tuple[float, float]]) -> np.ndarray:
        out = []
        for s, e in windows:
            a, b = int(s * 100), max(int(s * 100) + 5, int(e * 100))
            x = self._f[a:b]
            if len(x) < 5:
                x = self._f[max(0, a - 5):a + 5]
            out.append(np.concatenate([x.mean(axis=0), x.std(axis=0)]))
        e = np.array(out, dtype=np.float64)
        if len(e) > 1:  # z-score every dimension across this recording's windows so cosine distance spreads out
            e = (e - e.mean(axis=0)) / (e.std(axis=0) + 1e-6)
        return e.astype(np.float32)


class NeuralEmbedder:
    name = "neural"

    def __init__(self, model_dir: Path, download: bool = True):
        path = Path(model_dir) / WESPEAKER_FILE
        if not path.exists():
            if not download:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(WESPEAKER_URL, tmp)  # noqa: S310 - fixed https URL
            tmp.replace(path)
        import onnxruntime as ort  # installed with faster-whisper

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def prepare(self, audio: np.ndarray) -> None:
        self._audio = audio

    def embed(self, windows: list[tuple[float, float]], batch: int = 32) -> np.ndarray:
        feats = []
        for s, e in windows:
            seg = self._audio[int(s * SR):int(e * SR)]
            if len(seg) < SR // 2:  # pad very short windows by repetition
                seg = np.tile(seg, int(np.ceil(SR / 2 / max(1, len(seg))))) if len(seg) else np.zeros(SR // 2)
            f = fbank(seg, 80)
            feats.append(f - f.mean(axis=0))  # cepstral mean normalisation, as in WeSpeaker
        out = []
        # batch windows of equal length together
        order = sorted(range(len(feats)), key=lambda i: len(feats[i]))
        res: dict[int, np.ndarray] = {}
        i = 0
        while i < len(order):
            n = len(feats[order[i]])
            group = [j for j in order[i:i + batch] if len(feats[j]) == n] or [order[i]]
            x = np.stack([feats[j] for j in group]).astype(np.float32)
            y = self.sess.run(None, {self.input: x})[0]
            for j, v in zip(group, y):
                res[j] = v
            i += len(group)
        out = [res[j] for j in range(len(feats))]
        return np.array(out, dtype=np.float32)


def make_embedder(kind: str, model_dir: Path):
    if kind == "neural":
        try:
            return NeuralEmbedder(model_dir)
        except Exception as e:  # offline and not downloaded yet, or no onnxruntime
            print(f"[meetnote] neural speaker model unavailable ({e}); using MFCC embeddings")
    return MfccEmbedder()
