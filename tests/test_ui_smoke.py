"""Opens the real window off-screen, loads the sample meeting, records a few seconds and visits every page."""
import time

import pytest

pytest.importorskip("PySide6")

from conftest import FakeTranscriber  # noqa: E402


def _wait(app, cond, secs=20):
    deadline = time.time() + secs
    while not cond() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(10):
        app.processEvents()


def test_main_window(home, conversation):
    from meetnote.config import Settings
    from meetnote.core.audio import Segment
    from meetnote.core.engine import MeetNote
    from meetnote.core.recorder import ArraySource
    from meetnote.ui.app import MainWindow
    from meetnote.ui.kit.shell import create_app

    app, tm = create_app("rrachitp", "MeetNoteTest")
    eng = MeetNote(Settings(speaker_model="mfcc", live_captions=False), home)
    win = MainWindow(eng)
    win.show()
    win.go("meetings")
    win.meetings.load_sample()
    _wait(app, lambda: not win.meetings.worker.isRunning())
    assert win.meetings.m.status == "ready" and win.meetings.list.count() == 1
    assert "Action items" in win.meetings.notes_view.toPlainText()
    assert "Priya" in win.meetings.transcript.toPlainText()

    audio, turns = conversation
    eng.set_transcriber(FakeTranscriber([Segment(s, e, f"turn {i}") for i, (s, e, _) in enumerate(turns)]))
    win.go("record")
    win.record.start({"system": ArraySource(audio, speed=20)})
    _wait(app, lambda: win.record.rec.samples["system"] >= len(audio), 10)
    win.record.stop()
    _wait(app, lambda: win.meetings.list.count() == 2 and not win.record.worker.isRunning())
    assert win.meetings.m is not None and len(win.meetings.m.speakers) >= 2

    win.evaluate.run_notes()
    _wait(app, lambda: win.evaluate.table.rowCount() == 4)
    assert win.evaluate.table.rowCount() == 4
    for key in ("evaluate", "settings", "meetings", "record"):
        win.go(key)
        app.processEvents()
    for mode in ("dark", "light"):
        tm.set_mode(mode)
        app.processEvents()
    win.close()
