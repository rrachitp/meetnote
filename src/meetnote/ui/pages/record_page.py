"""Record page: pick devices, record mic + system audio with live levels and captions, then process."""
from __future__ import annotations

import html
import queue

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QProgressBar, QTextBrowser, QWidget,
)

from ...core.audio import fmt_time
from ...core.recorder import list_devices
from ..kit.theme import ThemeManager
from ..kit.widgets import Card, Chip, PageHeader, label, page_layout
from ..kit.worker import run_in_thread


class LevelMeter(QWidget):
    """Horizontal audio level bar (dBFS) with a slow peak-hold marker."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(12)
        self.level, self.peak = -90.0, -90.0
        ThemeManager.instance().changed.connect(lambda *_: self.update())

    def set_level(self, db: float) -> None:
        self.level = db
        self.peak = max(db, self.peak - 1.5)
        self.update()

    def paintEvent(self, _):
        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(s.surface_highest))
        p.drawRoundedRect(r, 6, 6)
        frac = lambda db: min(1.0, max(0.0, (db + 60) / 60))
        f = frac(self.level)
        col = s.error if self.level > -3 else (s.warning if self.level > -12 else s.primary)
        p.setBrush(QColor(col))
        p.drawRoundedRect(QRectF(r.left(), r.top(), r.width() * f, r.height()), 6, 6)
        px = r.left() + r.width() * frac(self.peak)
        p.setBrush(QColor(s.on_surface_variant))
        p.drawRect(QRectF(px - 1, r.top(), 2, r.height()))
        p.end()


class RecordButton(QWidget):
    """Large round record / stop button with a pulsing ring while recording."""

    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedSize(132, 132)
        self.setCursor(Qt.PointingHandCursor)
        self.recording = False
        self.phase = 0.0
        self.timer = QTimer(self, interval=50)
        self.timer.timeout.connect(self._tick)
        self.setToolTip("Start / stop recording  (Ctrl+R)")
        ThemeManager.instance().changed.connect(lambda *_: self.update())

    def set_recording(self, on: bool) -> None:
        self.recording = on
        (self.timer.start if on else self.timer.stop)()
        self.update()

    def _tick(self):
        self.phase = (self.phase + 0.06) % 1.0
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()

    def paintEvent(self, _):
        s = ThemeManager.instance().scheme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QRectF(self.rect()).center()
        p.setPen(Qt.NoPen)
        if self.recording:
            ring = QColor(s.error)
            ring.setAlphaF(0.35 * (1 - self.phase))
            rad = 46 + 18 * self.phase
            p.setBrush(ring)
            p.drawEllipse(c, rad, rad)
        p.setBrush(QColor(s.error if self.recording else s.primary))
        p.drawEllipse(c, 46, 46)
        p.setBrush(QColor(s.on_primary))
        if self.recording:
            p.drawRoundedRect(QRectF(c.x() - 15, c.y() - 15, 30, 30), 6, 6)
        else:
            p.drawEllipse(c, 16, 16)
        p.end()


class RecordPage(QWidget):
    meeting_ready = Signal(str)

    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        self.rec = None
        self.meeting = None
        self.levels: queue.Queue = queue.Queue()
        self.audio_q: queue.Queue = queue.Queue()
        self.captioner = None
        self.caption_worker = None
        self.worker = None
        lay = page_layout(self)
        lay.addWidget(PageHeader("Record", "Captures your microphone and everything your PC plays (Zoom, Teams, Meet, "
                                           "YouTube) on separate tracks. Nothing leaves this computer."))
        top = QHBoxLayout()
        top.setSpacing(16)

        # ---- left: controls
        ctl = Card("true", padding=22, spacing=12)
        self.title = QLineEdit()
        self.title.setPlaceholderText("Meeting title (optional)")
        ctl.add(self.title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self.use_mic = QCheckBox("Microphone (you)")
        self.use_sys = QCheckBox("System audio (everyone else)")
        self.mic = QComboBox()
        self.spk = QComboBox()
        self.mic_meter, self.sys_meter = LevelMeter(), LevelMeter()
        grid.addWidget(self.use_mic, 0, 0)
        grid.addWidget(self.mic, 0, 1)
        grid.addWidget(self.mic_meter, 1, 0, 1, 2)
        grid.addWidget(self.use_sys, 2, 0)
        grid.addWidget(self.spk, 2, 1)
        grid.addWidget(self.sys_meter, 3, 0, 1, 2)
        grid.setColumnStretch(1, 1)
        ctl.add(grid)
        rb = QHBoxLayout()
        rb.addStretch(1)
        self.btn = RecordButton()
        self.btn.clicked.connect(self.toggle)
        rb.addWidget(self.btn)
        rb.addStretch(1)
        ctl.add(rb)
        self.clock = label("00:00", "display")
        self.clock.setAlignment(Qt.AlignCenter)
        ctl.add(self.clock)
        self.state = Chip("Ready", "chip")
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.state)
        row.addStretch(1)
        ctl.add(row)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        ctl.add(self.progress)
        self.step = label("", "caption")
        self.step.setAlignment(Qt.AlignCenter)
        ctl.add(self.step)
        ctl.setFixedWidth(430)
        top.addWidget(ctl, 0, Qt.AlignTop)

        # ---- right: live captions
        cap = Card("true", padding=22, spacing=8)
        hr = QHBoxLayout()
        hr.addWidget(label("Live captions", "title"), 1)
        self.live = QCheckBox("On")
        hr.addWidget(self.live)
        cap.add(hr)
        cap.add(label("Draft captions every ~15 seconds while you record. After you stop, the whole recording is "
                      "transcribed again for the final, more accurate transcript.", "caption", wrap=True))
        self.captions = QTextBrowser()
        self.captions.setPlaceholderText("Captions appear here while recording…")
        cap.add(self.captions, 1)
        top.addWidget(cap, 1)
        lay.addLayout(top, 1)

        tips = Card("tonal", padding=16, spacing=4)
        tips.add(label("Tips", "subtitle"))
        tips.add(label("• Wear headphones on calls so the mic track only has your voice; MeetNote then labels you "
                       "automatically.   • Imported files (.mp3, .m4a, .mp4, Teams/Zoom .vtt) go on the Meetings page.",
                       "caption", wrap=True))
        lay.addWidget(tips)

        self.ui_timer = QTimer(self, interval=100)
        self.ui_timer.timeout.connect(self._poll)
        self.refresh_devices()
        self.load_settings()

    # ---------------------------------------------------------- devices / settings
    def refresh_devices(self):
        mics, spk = list_devices()
        for combo, devs in ((self.mic, mics), (self.spk, spk)):
            combo.clear()
            combo.addItem("Windows default", "")
            for d in devs:
                combo.addItem(d.name, d.id)
        if not mics and not spk:
            self.step.setText("No audio devices found on this system.")

    def load_settings(self):
        s = self.engine.settings
        self.use_mic.setChecked(s.record_mic)
        self.use_sys.setChecked(s.record_system)
        self.live.setChecked(s.live_captions)
        for combo, val in ((self.mic, s.mic_device), (self.spk, s.speaker_device)):
            i = combo.findData(val)
            combo.setCurrentIndex(max(0, i))

    def _store_settings(self):
        s = self.engine.settings
        s.record_mic, s.record_system = self.use_mic.isChecked(), self.use_sys.isChecked()
        s.mic_device, s.speaker_device = self.mic.currentData() or "", self.spk.currentData() or ""
        s.live_captions = self.live.isChecked()
        self.engine.save_settings()

    # ---------------------------------------------------------- recording
    def toggle(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.rec is None:
            self.start()
        else:
            self.stop()

    def start(self, sources: dict | None = None):
        if not (self.use_mic.isChecked() or self.use_sys.isChecked()) and sources is None:
            self.shell.toast("Pick at least one source to record.", "warning")
            return
        self._store_settings()
        self.meeting = self.engine.library.new(self.title.text().strip())
        self.captions.clear()
        self.captioner = None
        if self.live.isChecked():
            try:
                from ...core.transcribe import LiveCaptioner

                self.captioner = LiveCaptioner(self.engine.transcriber())
            except Exception as e:
                self.shell.toast(f"Live captions off: {e}", "warning")
        self.rec = self.engine.recorder(self.meeting, sources, on_level=lambda k, db: self.levels.put((k, db)),
                                        on_audio=(lambda a: self.audio_q.put(a)) if self.captioner else None)
        self.rec.start()
        self.btn.set_recording(True)
        self.state.setText("● Recording")
        self.state.set_kind("error")
        self.step.setText(self.meeting.title)
        self.ui_timer.start()

    def stop(self):
        rec, self.rec = self.rec, None
        self.ui_timer.stop()
        paths = rec.stop()
        self.btn.set_recording(False)
        for k, e in rec.errors.items():
            self.shell.toast(f"{k}: {e}", "error", 6000)
        if not paths:
            self.engine.library.delete(self.meeting.id)
            self.state.setText("Nothing recorded")
            self.state.set_kind("warning")
            return
        self.engine.finish_recording(self.meeting, paths)
        self.process(self.meeting)

    def process(self, m):
        self.state.setText("Processing")
        self.state.set_kind("primary")
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        eng = self.engine

        def job(w):
            return eng.process(m, lambda i, n, msg: w.progress.emit(i, n, msg), w.stop_event)

        self.worker = run_in_thread(job, on_result=self._done, on_error=self._failed,
                                    on_progress=lambda i, n, msg: (self.progress.setValue(i), self.step.setText(msg)))

    def _done(self, m):
        self.progress.setVisible(False)
        self.state.setText("Saved")
        self.state.set_kind("success")
        self.step.setText(f"{m.title} · {fmt_time(m.duration)} · {len(m.speakers)} speakers · "
                          f"{len(m.notes.action_items)} action items")
        self.shell.toast("Meeting saved with transcript and notes.", "success")
        self.meeting_ready.emit(m.id)

    def _failed(self, err):
        self.progress.setVisible(False)
        self.state.setText("Failed")
        self.state.set_kind("error")
        self.step.setText(err)
        self.shell.toast(err, "error", 7000)

    # ---------------------------------------------------------- UI polling (main thread)
    def _poll(self):
        while not self.levels.empty():
            k, db = self.levels.get_nowait()
            (self.mic_meter if k == "mic" else self.sys_meter).set_level(db)
        if self.rec:
            self.clock.setText(fmt_time(self.rec.elapsed))
        if self.captioner is not None:
            while not self.audio_q.empty():
                self.captioner.feed(self.audio_q.get_nowait())
            busy = self.caption_worker is not None and self.caption_worker.isRunning()
            if self.captioner.ready() and not busy:
                cap = self.captioner
                self.caption_worker = run_in_thread(lambda _w: cap.poll(), on_result=self._captions)

    def _captions(self, segs):
        s = ThemeManager.instance().scheme
        for seg in segs:
            self.captions.append(f"<span style='color:{s.on_surface_variant};font-family:Consolas,monospace'>"
                                 f"{fmt_time(seg.start)}</span>&nbsp; {html.escape(seg.text)}")
