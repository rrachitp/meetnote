"""Meetings page: library list, notes, transcript with playback, speakers (rename / merge), export."""
from __future__ import annotations

import html
import time
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from ...config import resource_dir
from ...core.audio import AUDIO_EXTS, TRANSCRIPT_EXTS, fmt_time, merge_turns
from ..kit.charts import BarChart
from ..kit.theme import ThemeManager
from ..kit.widgets import Card, Chip, DropZone, EmptyState, PageHeader, button, label, page_layout, scroll_page
from ..kit.worker import run_in_thread

SAMPLE = resource_dir() / "samples" / "product-sync.vtt"


class MeetingsPage(QWidget):
    changed = Signal()

    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        self.m = None
        self.worker = None
        self.player = None
        lay = page_layout(self)
        hdr = PageHeader("Meetings", "Transcripts, speakers and notes for everything you recorded or imported.")
        ib = hdr.add_action(button("Import…", "outlined", icon="upload"))
        ib.clicked.connect(self.import_dialog)
        sb = hdr.add_action(button("Load sample", "text", icon="sparkle"))
        sb.clicked.connect(self.load_sample)
        lay.addWidget(hdr)

        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addWidget(EmptyState("mic", "No meetings yet", "Record one on the Record page, drop an audio file or a "
                                "Teams / Zoom transcript below, or load the sample meeting."), 1)
        self.drop = DropZone("Drop audio, video or .vtt / .srt files", "mp3 · m4a · wav · mp4 · webm · vtt · srt",
                             tuple(sorted(AUDIO_EXTS | TRANSCRIPT_EXTS)))
        self.drop.files_dropped.connect(self.import_files)
        el.addWidget(self.drop)
        lay.addWidget(self.empty, 1)

        self.split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search all meetings…")
        self.search.textChanged.connect(lambda _: self.refresh(keep=True))
        ll.addWidget(self.search)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._select)
        ll.addWidget(self.list, 1)
        self.split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        top = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self.h_title = label("", "title")
        self.h_meta = label("", "caption")
        col.addWidget(self.h_title)
        col.addWidget(self.h_meta)
        top.addLayout(col, 1)
        self.b_play = button("", "icon", icon="play", tooltip="Play / pause")
        self.b_play.clicked.connect(self.toggle_play)
        top.addWidget(self.b_play)
        self.b_rename = button("", "icon", icon="edit", tooltip="Rename meeting")
        self.b_rename.clicked.connect(self.rename)
        top.addWidget(self.b_rename)
        self.b_process = button("Re-process", "outlined", icon="refresh")
        self.b_process.clicked.connect(lambda: self.process(retranscribe=True))
        top.addWidget(self.b_process)
        self.export_fmt = QComboBox()
        for k, v in (("md", "Notes (.md)"), ("vtt", "Captions (.vtt)"), ("srt", "Subtitles (.srt)"),
                     ("txt", "Transcript (.txt)"), ("json", "Data (.json)")):
            self.export_fmt.addItem(v, k)
        top.addWidget(self.export_fmt)
        eb = button("Export", "filled", icon="download")
        eb.clicked.connect(self.export)
        top.addWidget(eb)
        db = button("", "icon", icon="delete", tooltip="Delete meeting")
        db.clicked.connect(self.delete)
        top.addWidget(db)
        rl.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        rl.addWidget(self.progress)

        self.tabs = QTabWidget()
        self.notes_view = QTextBrowser()
        self.notes_view.setOpenLinks(False)
        self.notes_view.anchorClicked.connect(self._anchor)
        self.tabs.addTab(self.notes_view, "Notes")
        tw = QWidget()
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(0, 8, 0, 0)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Highlight words in the transcript…")
        self.find.textChanged.connect(lambda _: self._render_transcript())
        tl.addWidget(self.find)
        self.transcript = QTextBrowser()
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._anchor)
        tl.addWidget(self.transcript, 1)
        self.tabs.addTab(tw, "Transcript")
        self.speakers_tab = QWidget()
        self.sp_lay = QVBoxLayout(self.speakers_tab)
        self.sp_lay.setContentsMargins(0, 8, 0, 0)
        self.talk = BarChart("Talk time (minutes)")
        self.talk.setMinimumHeight(220)
        self.sp_rows = QWidget()
        self.sp_rows_lay = QVBoxLayout(self.sp_rows)
        self.sp_rows_lay.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.addWidget(self.talk)
        il.addWidget(self.sp_rows)
        il.addStretch(1)
        self.sp_lay.addWidget(scroll_page(inner))
        self.tabs.addTab(self.speakers_tab, "Speakers")
        rl.addWidget(self.tabs, 1)
        self.split.addWidget(right)
        self.split.setSizes([300, 900])
        lay.addWidget(self.split, 1)
        ThemeManager.instance().changed.connect(lambda *_: self.render())
        self.refresh()

    # ---------------------------------------------------------- list
    def refresh(self, keep: bool = False, select: str | None = None):
        cur = select or (self.m.id if (keep and self.m) else None)
        q = self.search.text().strip()
        meetings = [m for m, _ in self.engine.library.search(q)] if q else self.engine.library.all()
        any_meetings = bool(self.engine.library.all())
        self.empty.setVisible(not any_meetings)
        self.split.setVisible(any_meetings)
        self.list.blockSignals(True)
        self.list.clear()
        row = 0
        for i, m in enumerate(meetings):
            when = time.strftime("%d %b %Y · %H:%M", time.localtime(m.created))
            it = QListWidgetItem(f"{m.title}\n{when} · {fmt_time(m.duration)} · {m.status}")
            it.setData(Qt.UserRole, m.id)
            self.list.addItem(it)
            if m.id == cur:
                row = i
        self.list.blockSignals(False)
        if self.list.count():
            self.list.setCurrentRow(row)
            self._select(self.list.currentItem())
        self.changed.emit()

    def _select(self, item, _prev=None):
        if item is None:
            return
        self.m = self.engine.library.load(item.data(Qt.UserRole))
        self._stop_player()
        self.render()

    def open(self, mid: str):
        self.search.clear()
        self.refresh(select=mid)

    # ---------------------------------------------------------- rendering
    def render(self):
        m = self.m
        if m is None:
            return
        self.h_title.setText(m.title)
        info = m.info.get("transcription", {})
        dz = m.info.get("diarization", {})
        bits = [time.strftime("%d %b %Y, %H:%M", time.localtime(m.created)), fmt_time(m.duration),
                f"{len(m.speakers)} speakers"]
        if info:
            bits.append(f"{info.get('engine', '')} ({info.get('language', '')}) in {info.get('seconds', '?')} s")
        if dz:
            bits.append(f"speakers: {dz.get('embedder')}")
        if m.notes.engine:
            bits.append(f"notes: {m.notes.engine}")
        self.h_meta.setText(" · ".join(b for b in bits if b))
        self.b_play.setEnabled(bool(m.audio))
        self.b_process.setEnabled(bool(m.audio) or bool(m.segments))
        self._render_notes()
        self._render_transcript()
        self._render_speakers()

    def _render_notes(self):
        m, s = self.m, ThemeManager.instance().scheme
        n = m.notes
        if not m.segments:
            self.notes_view.setHtml(f"<p style='color:{s.on_surface_variant}'>Not processed yet. Press "
                                    "<b>Re-process</b> to transcribe and write notes.</p>")
            return
        sec = lambda t: f"<h3 style='color:{s.primary};margin-top:18px'>{t}</h3>"
        parts = []
        if n.error:
            parts.append(f"<p style='background:{s.warning_container};color:{s.warning};padding:8px'>"
                         f"The model failed, so these are the offline notes. ({html.escape(n.error[:160])})</p>")
        parts.append(sec("Summary") + f"<p>{html.escape(n.summary)}</p>")
        if n.topics:
            parts.append("<p>" + " ".join(f"<span style='background:{s.secondary_container};color:"
                                          f"{s.on_secondary_container}'>&nbsp;{html.escape(t)}&nbsp;</span>"
                                          for t in n.topics) + "</p>")
        if n.action_items:
            rows = []
            for i, a in enumerate(n.action_items):
                box = "☑" if a.done else "☐"
                who = f"<b style='color:{s.tertiary}'>{html.escape(a.owner)}</b>" if a.owner else ""
                due = f" <span style='color:{s.warning}'>· due {html.escape(a.due)}</span>" if a.due else ""
                ts = f" <a href='t:{a.time}' style='color:{s.on_surface_variant}'>{fmt_time(a.time)}</a>" if a.time else ""
                style = "text-decoration:line-through;" if a.done else ""
                rows.append(f"<p><a href='done:{i}' style='text-decoration:none;color:{s.primary};font-size:14pt'>"
                            f"{box}</a>&nbsp; <span style='{style}'>{html.escape(a.task)}</span> {who}{due}{ts}</p>")
            parts.append(sec(f"Action items ({len(n.action_items)})") + "".join(rows))
        if n.decisions:
            parts.append(sec("Decisions") + "<ul>" + "".join(f"<li>{html.escape(d)}</li>" for d in n.decisions) + "</ul>")
        if n.key_points:
            parts.append(sec("Key points") + "<ul>" + "".join(f"<li>{html.escape(k)}</li>" for k in n.key_points) + "</ul>")
        if n.open_questions:
            parts.append(sec("Open questions") + "<ul>" + "".join(f"<li>{html.escape(q)}</li>" for q in n.open_questions)
                         + "</ul>")
        self.notes_view.setHtml("".join(parts))

    def _colors(self):
        s = ThemeManager.instance().scheme
        pal = [s.primary, s.tertiary, s.success, s.warning, s.error] + list(s.series)
        return {spk: pal[i % len(pal)] for i, spk in enumerate(self.m.speakers)}

    def _render_transcript(self):
        m, s = self.m, ThemeManager.instance().scheme
        if m is None:
            return
        colors = self._colors()
        words = [w.lower() for w in self.find.text().split() if len(w) > 1]
        rows = []
        for t in merge_turns(m.segments):
            text = html.escape(t.text)
            for w in words:
                i = text.lower().find(w)
                if i >= 0:
                    text = (text[:i] + f"<span style='background:{s.primary_container};color:{s.on_primary_container}'>"
                            + text[i:i + len(w)] + "</span>" + text[i + len(w):])
            who = html.escape(m.speaker_name(t.speaker) or "Speaker")
            rows.append(f"<p style='margin-bottom:10px'><a href='t:{t.start}' style='color:{s.on_surface_variant};"
                        f"text-decoration:none;font-family:Consolas,monospace'>{fmt_time(t.start)}</a>&nbsp;&nbsp;"
                        f"<b style='color:{colors.get(t.speaker, s.on_surface)}'>{who}</b><br>{text}</p>")
        self.transcript.setHtml("".join(rows) or f"<p style='color:{s.on_surface_variant}'>No transcript yet.</p>")

    def _render_speakers(self):
        m = self.m
        while self.sp_rows_lay.count():
            w = self.sp_rows_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        tt = m.talk_time()
        spk = m.speakers
        self.talk.set_data([m.speaker_name(x) for x in spk], [round(tt.get(x, 0) / 60, 2) for x in spk])
        total = sum(tt.values()) or 1
        for x in spk:
            card = Card("tonal", padding=12, spacing=4)
            row = QHBoxLayout()
            row.addWidget(Chip(x, "chip-primary"))
            row.addWidget(label(f"{m.speaker_name(x)}  ·  {fmt_time(tt.get(x, 0))}  ·  {100 * tt.get(x, 0) / total:.0f}%"),
                          1)
            rb = button("Rename", "text", icon="edit")
            rb.clicked.connect(lambda _=False, k=x: self.rename_speaker(k))
            row.addWidget(rb)
            mb = button("Merge into…", "text", icon="merge")
            mb.clicked.connect(lambda _=False, k=x: self.merge_speaker(k))
            mb.setEnabled(len(spk) > 1)
            row.addWidget(mb)
            card.add(row)
            self.sp_rows_lay.addWidget(card)

    # ---------------------------------------------------------- actions
    def _anchor(self, url: QUrl):
        u = url.toString()
        if u.startswith("t:"):
            self.play_at(float(u[2:]))
        elif u.startswith("done:") and self.m:
            a = self.m.notes.action_items[int(u[5:])]
            a.done = not a.done
            self.engine.library.save(self.m)
            self._render_notes()

    def rename(self):
        if not self.m:
            return
        t, ok = QInputDialog.getText(self, "Rename meeting", "Title", text=self.m.title)
        if ok and t.strip():
            self.m.title = t.strip()
            self.engine.library.save(self.m)
            self.refresh(keep=True)

    def rename_speaker(self, spk: str):
        t, ok = QInputDialog.getText(self, "Rename speaker", f"Name for {spk}", text=self.m.speaker_name(spk))
        if ok:
            self.engine.rename_speaker(self.m, spk, t)
            self.engine.renotes(self.m)
            self.render()

    def merge_speaker(self, spk: str):
        others = [s for s in self.m.speakers if s != spk]
        names = [f"{self.m.speaker_name(s)} ({s})" for s in others]
        choice, ok = QInputDialog.getItem(self, "Merge speakers", f"{self.m.speaker_name(spk)} is really…", names, 0, False)
        if ok:
            self.engine.merge_speakers(self.m, others[names.index(choice)], spk)
            self.engine.renotes(self.m)
            self.render()

    def delete(self):
        if not self.m:
            return
        if QMessageBox.question(self, "Delete meeting", f"Delete '{self.m.title}' and its audio?") == QMessageBox.Yes:
            self._stop_player()
            self.engine.library.delete(self.m.id)
            self.m = None
            self.refresh()

    def export(self):
        if not self.m:
            return
        fmt = self.export_fmt.currentData()
        name = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.m.title).strip() or "meeting"
        path, _ = QFileDialog.getSaveFileName(self, "Export", f"{name}.{fmt}")
        if path:
            Path(path).write_text(self.m.export(fmt), encoding="utf-8")
            self.shell.toast(f"Saved {Path(path).name}", "success")

    def import_dialog(self):
        exts = " ".join(f"*{e}" for e in sorted(AUDIO_EXTS | TRANSCRIPT_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Import recordings or transcripts", "", f"Media ({exts})")
        if files:
            self.import_files(files)

    def import_files(self, files):
        last = None
        for f in files:
            try:
                last = self.engine.library.import_file(Path(f))
            except Exception as e:
                self.shell.toast(f"{Path(f).name}: {e}", "error")
        if last:
            self.refresh(select=last.id)
            self.process(retranscribe=False)

    def load_sample(self):
        m = self.engine.library.import_file(SAMPLE, "Product sync (sample)")
        self.refresh(select=m.id)
        self.process(retranscribe=False)

    def process(self, retranscribe: bool = False):
        if not self.m or (self.worker and self.worker.isRunning()):
            return
        m, eng = self.m, self.engine
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)

        def job(w):
            return eng.process(m, lambda i, n, msg: w.progress.emit(i, n, msg), w.stop_event,
                               retranscribe=retranscribe and bool(m.audio))

        self.worker = run_in_thread(job, on_result=self._processed, on_error=self._failed,
                                    on_progress=lambda i, n, msg: (self.progress.setValue(i), self.h_meta.setText(msg)))

    def _processed(self, m):
        self.progress.setVisible(False)
        self.refresh(select=m.id)
        self.shell.toast("Notes ready.", "success")

    def _failed(self, err):
        self.progress.setVisible(False)
        self.shell.toast(err, "error", 7000)
        self.refresh(keep=True)

    # ---------------------------------------------------------- playback
    def _ensure_player(self):
        if self.player is None:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self.player = QMediaPlayer(self)
            self.audio_out = QAudioOutput(self)
            self.player.setAudioOutput(self.audio_out)
        return self.player

    def play_at(self, t: float):
        if not self.m or not self.m.audio:
            return
        p = self._ensure_player()
        src = QUrl.fromLocalFile(str(self.m.audio_path))
        if p.source() != src:
            p.setSource(src)
        p.setPosition(int(t * 1000))
        p.play()

    def toggle_play(self):
        if not self.m or not self.m.audio:
            return
        p = self._ensure_player()
        from PySide6.QtMultimedia import QMediaPlayer

        if p.playbackState() == QMediaPlayer.PlayingState:
            p.pause()
        else:
            if p.source() != QUrl.fromLocalFile(str(self.m.audio_path)):
                p.setSource(QUrl.fromLocalFile(str(self.m.audio_path)))
            p.play()

    def _stop_player(self):
        if self.player is not None:
            self.player.stop()
