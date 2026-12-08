"""Render the README screenshots off-screen.

    python tools/screenshots.py docs/screenshots [--audio eval/meetings/meeting_05.wav]

Builds a throw-away library with the sample transcript (and, if given, one real recording processed with
Whisper + WeSpeaker), then grabs pages in light and dark mode at 1440x900.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="docs/screenshots")
    ap.add_argument("--audio", default="")
    ap.add_argument("--size", default="1440x900")
    args = ap.parse_args()
    from PySide6.QtWidgets import QApplication

    from meetnote.config import Settings
    from meetnote.core.engine import MeetNote
    from meetnote.ui.app import MainWindow
    from meetnote.ui.kit.shell import create_app

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="meetnote-shots-"))
    eng = MeetNote(Settings(whisper_model="base", language="en", device="cpu", live_captions=False), home)
    if args.audio:
        m = eng.library.import_file(Path(args.audio), "Audiobook club (LibriSpeech demo)")
        m.created -= 3600
        eng.process(m)
    m = eng.library.import_file(ROOT / "samples" / "product-sync.vtt", "Product sync")
    eng.process(m)
    m.notes.action_items[0].done = True
    eng.library.save(m)

    app, tm = create_app("rrachitp", "MeetNoteShots")
    w, h = (int(x) for x in args.size.split("x"))
    win = MainWindow(eng)
    win.resize(w, h)
    win.show()

    def settle(n=40):
        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    def shot(name: str, mode: str, accent: str = "#0D9488"):
        tm.set_accent(accent)
        tm.set_mode(mode)
        settle()
        win.grab().save(str(out / f"{name}.png"))
        print("saved", out / f"{name}.png")

    win.go("meetings")
    win.meetings.refresh(select=m.id)
    settle()
    shot("notes", "light")
    if args.audio:
        win.meetings.list.setCurrentRow(1)
        win.meetings.tabs.setCurrentIndex(1)
        settle()
        shot("transcript", "dark")
        win.meetings.tabs.setCurrentIndex(2)
        settle()
        shot("speakers", "light", "#7C3AED")
    win.go("record")
    win.record.captions.setHtml("<p style='color:gray'>00:00&nbsp; Morning everyone, let's keep this quick.</p>"
                                "<p style='color:gray'>00:06&nbsp; Quick update from me: the payment retry bug "
                                "is fixed and merged.</p>")
    win.record.mic_meter.set_level(-18)
    win.record.sys_meter.set_level(-9)
    win.record.btn.set_recording(True)
    win.record.clock.setText("12:47")
    win.record.live.setChecked(True)
    win.record.step.setText("Product sync")
    win.record.state.setText("● Recording")
    win.record.state.set_kind("error")
    shot("record", "dark")
    win.record.btn.set_recording(False)
    win.go("evaluate")
    win.evaluate.run_notes()
    deadline = time.time() + 20
    while win.evaluate.table.rowCount() < 4 and time.time() < deadline:
        settle(5)
    shot("evaluate", "dark", "#0D9488")
    win.close()
    QApplication.processEvents()
    return 0


if __name__ == "__main__":
    sys.exit(main())
