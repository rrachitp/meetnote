"""Audio input/output, resampling and transcript formats (VTT / SRT / Markdown)."""
from __future__ import annotations

import re
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16_000  # everything inside MeetNote runs at 16 kHz mono float32
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".webm", ".mp4", ".mkv"}
TRANSCRIPT_EXTS = {".vtt", ".srt"}


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str = ""
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"start": round(self.start, 2), "end": round(self.end, 2), "text": self.text, "speaker": self.speaker}
        if self.words:
            d["words"] = [[round(w.start, 2), round(w.end, 2), w.text] for w in self.words]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Segment:
        return cls(d["start"], d["end"], d["text"], d.get("speaker", ""),
                   [Word(*w) for w in d.get("words", [])])


# ---------------------------------------------------------------- WAV

def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    """Write float32 audio (-1..1), mono or (n, channels), as 16-bit PCM."""
    a = np.asarray(audio, dtype=np.float32)
    ch = 1 if a.ndim == 1 else a.shape[1]
    pcm = (np.clip(a, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file. Returns float32 audio shaped (n,) or (n, channels) and the sample rate."""
    with wave.open(str(path), "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 4:
        a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width * 8} bit")
    if ch > 1:
        a = a.reshape(-1, ch)
    return a, sr


def to_mono(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1) if a.ndim == 2 else a


def resample(a: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Band-limited resampling with a windowed-sinc low-pass + linear interpolation.

    Good enough for speech (16 kHz target) and dependency-free. Works on mono audio.
    """
    a = np.asarray(a, dtype=np.float32)
    if sr_in == sr_out or a.size == 0:
        return a
    if sr_out < sr_in:  # anti-alias first
        cutoff = 0.5 * sr_out / sr_in * 0.95
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.blackman(taps)
        h /= h.sum()
        a = np.convolve(a, h.astype(np.float32), mode="same")
    n_out = int(round(len(a) * sr_out / sr_in))
    x_out = np.arange(n_out) * (sr_in / sr_out)
    return np.interp(x_out, np.arange(len(a)), a).astype(np.float32)


def load_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Any audio/video file -> mono float32 at ``sr``. WAV is read natively; other formats use PyAV
    (installed with faster-whisper)."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            a, rate = read_wav(path)
            return resample(to_mono(a), rate, sr)
        except (wave.Error, ValueError):
            pass  # e.g. float WAV - let FFmpeg handle it
    return decode(str(path), sr)


def decode(source, sr: int = SR) -> np.ndarray:
    """Decode any FFmpeg-readable file or file-like object to mono float32 with PyAV.

    Written against PyAV's stable API on purpose: ``faster_whisper.decode_audio`` passes an argument that
    newer PyAV releases removed, so we do not rely on it."""
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Reading compressed audio needs PyAV (installed with faster-whisper). WAV works without it.") from e
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks: list[np.ndarray] = []
    with av.open(source, mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("No audio stream found")
        for frame in container.decode(stream):
            frame.pts = None
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return (np.concatenate(chunks).astype(np.float32) / 32768.0)


def rms_db(a: np.ndarray) -> float:
    if a.size == 0:
        return -100.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(a, dtype=np.float64))) + 1e-9))


# ---------------------------------------------------------------- transcripts

_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _secs(m: re.Match) -> float:
    h, mnt, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def fmt_time(t: float) -> str:
    t = int(max(0, t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def _stamp(t: float, sep: str = ".") -> str:
    ms = int(round(max(0.0, t) * 1000))
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def parse_transcript(text: str) -> list[Segment]:
    """Parse WebVTT or SRT (Teams, Zoom, Meet, YouTube). Speakers come from ``<v Name>`` or ``Name: text``."""
    segs: list[Segment] = []
    for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = [x for x in b.split("\n") if x.strip()]
        ts_i = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if ts_i is None:
            continue
        times = list(_TS.finditer(lines[ts_i]))
        if len(times) < 2:
            continue
        body = " ".join(lines[ts_i + 1:]).strip()
        speaker = ""
        m = re.match(r"<v\s+([^>]+)>(.*)", body)
        if m:
            speaker, body = m.group(1).strip(), m.group(2)
        else:
            m = re.match(r"([A-Z][\w .'-]{0,30}):\s+(.*)", body)
            if m:
                speaker, body = m.group(1).strip(), m.group(2)
        body = re.sub(r"</?[^>]+>", "", body).strip()
        if body:
            segs.append(Segment(_secs(times[0]), _secs(times[1]), body, speaker))
    return segs


def to_vtt(segs: list[Segment], names: dict[str, str] | None = None) -> str:
    names = names or {}
    out = ["WEBVTT", ""]
    for s in segs:
        who = names.get(s.speaker, s.speaker)
        out += [f"{_stamp(s.start)} --> {_stamp(s.end)}", (f"<v {who}>" if who else "") + s.text, ""]
    return "\n".join(out)


def to_srt(segs: list[Segment], names: dict[str, str] | None = None) -> str:
    names = names or {}
    out = []
    for i, s in enumerate(segs, 1):
        who = names.get(s.speaker, s.speaker)
        out += [str(i), f"{_stamp(s.start, ',')} --> {_stamp(s.end, ',')}", (f"{who}: " if who else "") + s.text, ""]
    return "\n".join(out)


def merge_turns(segs: list[Segment], max_gap: float = 1.5) -> list[Segment]:
    """Join consecutive segments by the same speaker into speaker turns (for reading and summaries)."""
    out: list[Segment] = []
    for s in segs:
        if out and out[-1].speaker == s.speaker and s.start - out[-1].end <= max_gap:
            p = out[-1]
            out[-1] = Segment(p.start, s.end, f"{p.text} {s.text}".strip(), p.speaker, p.words + s.words)
        else:
            out.append(Segment(s.start, s.end, s.text, s.speaker, list(s.words)))
    return out
