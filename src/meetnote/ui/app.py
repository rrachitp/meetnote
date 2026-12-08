"""MeetNote desktop application."""
from __future__ import annotations

import sys

from PySide6.QtGui import QKeySequence, QShortcut

from ..core.engine import MeetNote
from .kit.shell import AppShell, create_app
from .pages.evaluate_page import EvaluatePage
from .pages.meetings_page import MeetingsPage
from .pages.record_page import RecordPage
from .pages.settings_page import SettingsPage


class MainWindow(AppShell):
    def __init__(self, engine: MeetNote):
        super().__init__("MeetNote - private meeting notes", "Meet\nNote", "M")
        self.engine = engine
        self.record = RecordPage(engine, self)
        self.meetings = MeetingsPage(engine, self)
        self.evaluate = EvaluatePage(engine, self)
        self.settings_page = SettingsPage(engine, self)
        self.add_page("record", "mic", "Record", self.record)
        self.add_page("meetings", "list", "Meetings", self.meetings)
        self.add_page("evaluate", "chart", "Evaluate", self.evaluate)
        self.add_page("settings", "settings", "Settings", self.settings_page, bottom=True)
        self.record.meeting_ready.connect(self._show_meeting)
        self.settings_page.saved.connect(self.record.load_settings)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.record.toggle)

    def _show_meeting(self, mid: str):
        self.meetings.open(mid)
        self.go("meetings")

    def closeEvent(self, e):
        if self.record.rec is not None:
            self.record.stop()
        super().closeEvent(e)


def main() -> int:
    app, _ = create_app("rrachitp", "MeetNote")
    win = MainWindow(MeetNote())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
