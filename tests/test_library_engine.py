import json

import numpy as np

from conftest import SR, FakeTranscriber
from meetnote.config import Settings
from meetnote.core.audio import Segment, read_wav, write_wav
from meetnote.core.engine import MeetNote
from meetnote.core.recorder import ArraySource, Recorder


def _engine(home):
    return MeetNote(Settings(speaker_model="mfcc"), home)


def test_import_transcript_and_export(home):
    from pathlib import Path

    eng = _engine(home)
    m = eng.library.import_file(Path(__file__).resolve().parents[1] / "samples" / "product-sync.vtt")
    eng.process(m)
    m = eng.library.load(m.id)
    assert m.status == "ready" and m.names["S1"] == "Priya" and len(m.speakers) == 4
    assert m.notes.action_items
    md = m.export("md")
    assert "## Action items" in md and "**Priya**" in md
    assert "<v Priya>" in m.export("vtt") and "Priya:" in m.export("srt")
    assert json.loads(m.export("json"))["title"]
    assert eng.library.search("tablet")[0][0].id == m.id
    eng.rename_speaker(m, "S2", "Rahul K")
    assert eng.library.load(m.id).names["S2"] == "Rahul K"
    eng.library.delete(m.id)
    assert eng.library.all() == []


def test_process_audio_with_speakers(home, tmp_path, conversation):
    audio, turns = conversation
    wav = tmp_path / "call.wav"
    write_wav(wav, audio)
    eng = _engine(home)
    eng.set_transcriber(FakeTranscriber([Segment(s, e, f"Point number {i}. I'll send the report tomorrow.")
                                         for i, (s, e, _) in enumerate(turns)]))
    m = eng.library.import_file(wav)
    eng.process(m)
    assert len(m.speakers) == 3 and set(m.names.values()) == {"Speaker 1", "Speaker 2", "Speaker 3"}
    assert m.info["diarization"]["embedder"] == "mfcc"
    assert m.notes.action_items and m.notes.action_items[0].due == "tomorrow"
    eng.merge_speakers(m, "S1", "S2")
    assert "S2" not in m.speakers


def test_recorder_two_channels_and_you_label(home, conversation):
    audio, turns = conversation
    eng = _engine(home)
    m = eng.library.new("Call")
    mic = np.zeros_like(audio)
    sysa = audio.copy()
    s, e, _ = turns[0]
    mic[int(s * SR):int(e * SR)] = audio[int(s * SR):int(e * SR)] * 2   # first turn was "me"
    sysa[int(s * SR):int(e * SR)] = 0
    rec = Recorder(m.folder, {"mic": ArraySource(mic, speed=0), "system": ArraySource(sysa, speed=0)})
    rec.start()
    import time

    deadline = time.time() + 10
    while min(rec.samples.values()) < len(audio) and time.time() < deadline:
        time.sleep(0.01)
    paths = rec.stop()
    assert set(paths) == {"mic", "system"} and not rec.errors
    eng.finish_recording(m, paths)
    mix, sr = read_wav(m.audio_path)
    assert sr == SR and len(mix) >= len(audio)
    eng.set_transcriber(FakeTranscriber([Segment(s, e, f"turn {i}") for i, (s, e, _) in enumerate(turns)]))
    eng.process(m)
    assert m.segments[0].speaker == "You" and m.names["You"] == "You"
    assert len(m.speakers) >= 3


def test_settings_roundtrip(tmp_path):
    s = Settings(whisper_model="small", num_speakers=3)
    s.save(tmp_path / "s.json")
    assert Settings.load(tmp_path / "s.json").whisper_model == "small"
    (tmp_path / "bad.json").write_text("{not json")
    assert Settings.load(tmp_path / "bad.json").whisper_model == "base"
