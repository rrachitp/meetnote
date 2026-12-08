"""MeetNote engine: library + settings + the processing pipeline (transcribe -> speakers -> notes)."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..config import Settings, app_home
from .audio import SR, load_audio, read_wav
from .diarize import YOU, channel_split, diarize
from .embeddings import make_embedder
from .library import Library, Meeting
from .llm import make_client
from .summarize import make_notes

Progress = Callable[[int, int, str], None]


class MeetNote:
    def __init__(self, settings: Settings | None = None, home: Path | str | None = None):
        self.home = Path(home) if home else app_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.home / "settings.json"
        self.settings = settings or Settings.load(self.settings_path)
        self.library = Library(self.home / "meetings")
        self.models_dir = self.home / "models"
        self._transcriber = None

    def save_settings(self) -> None:
        self.settings.save(self.settings_path)
        t, s = self._transcriber, self.settings
        if t is not None and getattr(t, "model_name", None) is not None and \
                (t.model_name, t.language, t.device) != (s.whisper_model, s.language, s.device):
            self._transcriber = None  # Whisper settings changed: load the new model next time

    # ---------------------------------------------------------- components
    def transcriber(self):
        if self._transcriber is None:
            from .transcribe import WhisperTranscriber

            s = self.settings
            self._transcriber = WhisperTranscriber(s.whisper_model, s.language, s.device)
        return self._transcriber

    def set_transcriber(self, t) -> None:
        """Inject a transcriber (tests, or an alternative engine)."""
        self._transcriber = t

    def embedder(self):
        return make_embedder(self.settings.speaker_model, self.models_dir)

    def client(self):
        s = self.settings
        return make_client(s.provider, s.model, s.base_url, s.api_key, s.temperature)

    # ---------------------------------------------------------- pipeline
    def process(self, m: Meeting, progress: Progress | None = None, stop: threading.Event | None = None,
                retranscribe: bool = False, rediarize: bool = True) -> Meeting:
        p = progress or (lambda *_: None)
        stop = stop or threading.Event()
        s = self.settings
        t_all = time.perf_counter()
        m.status = "processing"
        self.library.save(m)
        audio = None
        chans: dict[str, np.ndarray] = {}
        if m.audio:
            p(0, 100, "Loading audio")
            audio = load_audio(m.audio_path)
            m.duration = len(audio) / SR
            for k, f in m.channels.items():
                a, _ = read_wav(m.folder / f)
                chans[k] = np.pad(a, (0, max(0, len(audio) - len(a))))[:len(audio)]
        # 1. transcript
        if audio is not None and (retranscribe or not m.segments):
            p(5, 100, "Transcribing")
            t0 = time.perf_counter()
            segs, info = self.transcriber().transcribe(
                audio, progress=lambda f: p(5 + int(f * 65), 100, f"Transcribing {int(f * 100)}%"), stop=stop)
            if stop.is_set():
                m.status = "new"
                self.library.save(m)
                return m
            m.segments = segs
            m.info["transcription"] = {**info, "seconds": round(time.perf_counter() - t0, 1)}
        # 2. speakers (skip for imported transcripts that already name speakers)
        has_names = bool(m.names) and m.info.get("source", "").startswith("transcript")
        if audio is not None and m.segments and rediarize and not has_names:
            p(72, 100, "Finding speakers")
            t0 = time.perf_counter()
            segs = [type(x)(x.start, x.end, x.text, "", x.words) for x in m.segments]
            if "mic" in chans and "system" in chans:
                segs = channel_split(segs, chans["mic"], chans["system"])
            emb = self.embedder()
            thr = s.neural_threshold if emb.name == "neural" else s.mfcc_threshold
            source = chans.get("system", audio) if "system" in chans else audio
            res = diarize(source, segs, emb, thr, s.num_speakers)
            m.segments = res.segments
            old = dict(m.names)
            m.names = {spk: old.get(spk, "You" if spk == YOU else f"Speaker {spk[1:]}") for spk in res.speakers}
            m.info["diarization"] = {"embedder": res.embedder, "windows": res.windows, "speakers": len(res.speakers),
                                     "seconds": round(time.perf_counter() - t0, 1)}
        # 3. notes
        if m.segments:
            p(85, 100, "Writing notes")
            m.notes = make_notes(m.segments, m.names, self.client(), progress=None)
        m.duration = m.duration or (m.segments[-1].end if m.segments else 0.0)
        m.status = "ready"
        m.info["total_seconds"] = round(time.perf_counter() - t_all, 1)
        self.library.save(m)
        p(100, 100, "Done")
        return m

    # ---------------------------------------------------------- recording
    def recorder(self, m: Meeting, sources: dict | None = None, on_level=None, on_audio=None):
        """Create a :class:`Recorder` for meeting ``m`` (real devices unless ``sources`` is given)."""
        from .recorder import Recorder, SoundcardSource

        s = self.settings
        if sources is None:
            sources = {}
            if s.record_mic:
                sources["mic"] = SoundcardSource(s.mic_device)
            if s.record_system:
                sources["system"] = SoundcardSource(s.speaker_device, loopback=True)
        return Recorder(m.folder, sources, on_level, on_audio)

    def finish_recording(self, m: Meeting, paths: dict[str, Path]) -> Meeting:
        """Mix the recorded channels into ``audio.wav`` and remember the separate tracks."""
        from .recorder import mix_files

        if not paths:
            raise RuntimeError("Nothing was recorded. Check the devices in Settings.")
        mix, _ = mix_files(paths, m.folder / "audio.wav")
        m.audio = "audio.wav"
        m.channels = {k: p.name for k, p in paths.items()} if len(paths) > 1 else {}
        m.duration = len(mix) / SR
        m.info["source"] = "recording (" + " + ".join(paths) + ")"
        self.library.save(m)
        return m

    def renotes(self, m: Meeting) -> Meeting:
        m.notes = make_notes(m.segments, m.names, self.client())
        self.library.save(m)
        return m

    def rename_speaker(self, m: Meeting, spk: str, name: str) -> None:
        m.names[spk] = name.strip() or spk
        self.library.save(m)

    def merge_speakers(self, m: Meeting, keep: str, drop: str) -> None:
        """Fix a diarization split: relabel every segment of ``drop`` as ``keep``."""
        for s in m.segments:
            if s.speaker == drop:
                s.speaker = keep
        m.names.pop(drop, None)
        self.library.save(m)
