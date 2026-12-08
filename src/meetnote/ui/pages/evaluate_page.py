"""Evaluate page: action-item / decision accuracy, plus the measured speech results from the README."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QTableWidget, QTableWidgetItem, QWidget

from ...config import resource_dir
from ...core.evaluation import eval_notes
from ..kit.charts import BarChart
from ..kit.widgets import Card, PageHeader, StatCard, button, label, page_layout, scroll_page
from ..kit.worker import run_in_thread

EVAL = resource_dir() / "eval"


class EvaluatePage(QWidget):
    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        outer = page_layout(self, margins=0, spacing=0)
        inner = QWidget()
        lay = page_layout(inner)
        outer.addWidget(scroll_page(inner))
        hdr = PageHeader("Evaluate", "How well MeetNote works, measured on labelled data rather than claimed.")
        rb = hdr.add_action(button("Run notes evaluation", "filled", icon="play"))
        rb.clicked.connect(self.run_notes)
        sb = hdr.add_action(button("Run speech evaluation…", "outlined", icon="pulse"))
        sb.clicked.connect(self.run_speech)
        lay.addWidget(hdr)

        tiles = QHBoxLayout()
        self.t_act = StatCard("Action items F1", "-", "checklist", "held-out meetings")
        self.t_dec = StatCard("Decisions F1", "-", "flag", "held-out meetings")
        self.t_der = StatCard("Speaker error (DER)", "-", "people", "neural, Whisper segments")
        self.t_wer = StatCard("Word error rate", "-", "mic", "Whisper")
        for t in (self.t_act, self.t_dec, self.t_der, self.t_wer):
            tiles.addWidget(t)
        lay.addLayout(tiles)

        c = Card("true", padding=20, spacing=8)
        c.add(label("Notes: action items and decisions", "title"))
        c.add(label("Each meeting lists the expected action items (owner + task keywords) and decisions. The "
                    "development set was used while writing the rules; the held-out set was written afterwards and "
                    "not tuned on.", "muted", wrap=True))
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Set", "Kind", "Precision", "Recall", "F1", "Found", "Expected"])
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(200)
        self.table.horizontalHeader().setStretchLastSection(False)
        c.add(self.table)
        lay.addWidget(c)

        s = Card("true", padding=20, spacing=8)
        s.add(label("Speech: transcription and speakers", "title"))
        s.add(label("8 synthetic meetings (3-4 speakers, ~19 minutes) built from real LibriSpeech recordings with "
                    "tools/make_eval_set.py. Speaker thresholds were tuned on 4 separate meetings with different "
                    "people. Read speech is easier than real meetings, so treat these as best-case numbers.",
                    "muted", wrap=True))
        self.der_chart = BarChart("Diarization error rate (lower is better)", value_fmt=lambda v: f"{v * 100:.1f}%")
        self.der_chart.setMinimumHeight(260)
        s.add(self.der_chart)
        self.wer_chart = BarChart("Word error rate and speed", value_fmt=lambda v: f"{v:.3f}")
        self.wer_chart.setMinimumHeight(240)
        s.add(self.wer_chart)
        lay.addWidget(s)
        lay.addStretch(1)
        self.load_speech_results()

    # ---------------------------------------------------------- notes
    def run_notes(self):
        sets = [(n, EVAL / f) for n, f in (("dev", "notes_eval.jsonl"), ("held-out", "notes_heldout.jsonl"))
                if (EVAL / f).exists()]
        if not sets:
            self.shell.toast("eval/ files not found", "warning")
            return
        run_in_thread(lambda _w: [(n, eval_notes(p)) for n, p in sets], on_result=self._notes_done,
                      on_error=lambda e: self.shell.toast(e, "error"))

    def _notes_done(self, results):
        self.table.setRowCount(0)
        for name, r in results:
            for kind, prf in (("Action items", r.actions), ("Decisions", r.decisions)):
                row = self.table.rowCount()
                self.table.insertRow(row)
                vals = [name, kind, f"{prf.precision:.2f}", f"{prf.recall:.2f}", f"{prf.f1:.2f}",
                        str(prf.tp + prf.fp), str(prf.tp + prf.fn)]
                for i, v in enumerate(vals):
                    self.table.setItem(row, i, QTableWidgetItem(v))
            if name == "held-out":
                self.t_act.set(f"{r.actions.f1:.2f}", f"P {r.actions.precision:.2f} · R {r.actions.recall:.2f}")
                self.t_dec.set(f"{r.decisions.f1:.2f}", f"P {r.decisions.precision:.2f} · R {r.decisions.recall:.2f}")
        self.table.resizeColumnsToContents()

    # ---------------------------------------------------------- speech
    def load_speech_results(self, path: Path | None = None):
        path = path or EVAL / "speech_results.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        models = list(data.get("whisper", {}))
        if models:
            best = data["whisper"][models[-1]]
            self.t_wer.set(f"{best['wer'] * 100:.1f}%", f"whisper-{models[-1]}, CPU {best['rtf']:.2f}x real time")
            self.wer_chart.set_data(models, {"WER": [data["whisper"][m]["wer"] for m in models],
                                             "x real time": [data["whisper"][m]["rtf"] for m in models]})
        dz = data.get("diarization", {})
        if dz:
            cats = list(dz)
            self.der_chart.set_data(cats, {k: [dz[c].get(k) or 0 for c in cats]
                                           for k in ("oracle segments", "Whisper segments", "speakers known")})
            n = dz.get("neural", {})
            if n.get("Whisper segments") is not None:
                self.t_der.set(f"{n['Whisper segments'] * 100:.1f}%", "neural embeddings, end to end")

    def run_speech(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder made by tools/make_eval_set.py")
        if not folder:
            return
        from ...core.embeddings import MfccEmbedder, make_embedder
        from ...core.evaluation import eval_speech

        eng = self.engine
        self.shell.toast("Scoring speakers on the test meetings… (Whisper is skipped here; use the CLI for WER)")

        def job(w):
            embs = {"mfcc": MfccEmbedder(), "neural": make_embedder("neural", eng.models_dir)}
            thr = {"mfcc": eng.settings.mfcc_threshold, "neural": eng.settings.neural_threshold}
            return eval_speech(Path(folder), None, embs, thr, progress=lambda i, n, m: w.progress.emit(i, n, m))

        run_in_thread(job, on_result=self._speech_done, on_error=lambda e: self.shell.toast(e, "error", 6000))

    def _speech_done(self, r):
        cats = list(r["diarization"])
        self.der_chart.set_data(cats, {"oracle segments": [r["diarization"][c]["der_oracle"] or 0 for c in cats]})
        self.shell.toast(f"Scored {r['meetings']} meetings ({r['audio_minutes']} min).", "success")
