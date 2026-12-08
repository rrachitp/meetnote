"""Settings: appearance, transcription, speakers, notes model, storage."""
from __future__ import annotations

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QSpinBox, QWidget

from ... import __version__
from ...core.llm import DEFAULT_MODELS, PROVIDERS, make_client
from ...core.transcribe import MODELS
from ..kit.appearance import AppearanceCard
from ..kit.forms import FormRow, LabeledSlider
from ..kit.widgets import Card, Chip, PageHeader, button, label, page_layout, scroll_page
from ..kit.worker import run_in_thread

LANGS = [("auto", "Detect automatically"), ("en", "English"), ("hi", "Hindi"), ("ta", "Tamil"), ("te", "Telugu"),
         ("kn", "Kannada"), ("mr", "Marathi"), ("bn", "Bengali"), ("gu", "Gujarati"), ("ml", "Malayalam"),
         ("ur", "Urdu"), ("es", "Spanish"), ("fr", "French"), ("de", "German"), ("ja", "Japanese")]


class SettingsPage(QWidget):
    saved = Signal()

    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        outer = page_layout(self, margins=0, spacing=0)
        inner = QWidget()
        lay = page_layout(inner)
        outer.addWidget(scroll_page(inner))
        s = engine.settings
        hdr = PageHeader("Settings", "Audio and transcripts stay on this computer unless you choose a cloud model "
                                     "for notes.")
        sb = hdr.add_action(button("Save changes", "filled", icon="save"))
        sb.clicked.connect(self.save)
        lay.addWidget(hdr)
        lay.addWidget(AppearanceCard())

        t = Card("true", padding=20, spacing=6)
        t.add(label("Transcription", "title"))
        t.add(label("Whisper runs locally with faster-whisper. Models download once from Hugging Face, then work "
                    "offline. 'base' is a good default on a laptop CPU; 'small' or 'large-v3' on an NVIDIA GPU.",
                    "muted", wrap=True))
        self.whisper = QComboBox()
        for m in MODELS:
            self.whisper.addItem(m, m)
        self.whisper.setCurrentIndex(max(0, self.whisper.findData(s.whisper_model)))
        t.add(FormRow("Whisper model", self.whisper))
        self.lang = QComboBox()
        for k, v in LANGS:
            self.lang.addItem(v, k)
        self.lang.setCurrentIndex(max(0, self.lang.findData(s.language)))
        t.add(FormRow("Language", self.lang, "Hinglish works best on 'Detect automatically' or Hindi"))
        self.device = QComboBox()
        for k, v in (("auto", "Auto (GPU if available)"), ("cpu", "CPU"), ("cuda", "NVIDIA GPU (CUDA)")):
            self.device.addItem(v, k)
        self.device.setCurrentIndex(max(0, self.device.findData(s.device)))
        t.add(FormRow("Run on", self.device))
        lay.addWidget(t)

        d = Card("true", padding=20, spacing=6)
        d.add(label("Speakers", "title"))
        d.add(label("Neural uses the WeSpeaker ResNet34 model (26 MB, downloaded once, runs on ONNX Runtime). "
                    "MFCC needs no download but confuses similar voices more often.", "muted", wrap=True))
        self.spk_model = QComboBox()
        self.spk_model.addItem("Neural (WeSpeaker)", "neural")
        self.spk_model.addItem("MFCC statistics (built in)", "mfcc")
        self.spk_model.setCurrentIndex(max(0, self.spk_model.findData(s.speaker_model)))
        d.add(FormRow("Speaker model", self.spk_model))
        self.num_spk = QSpinBox()
        self.num_spk.setRange(0, 12)
        self.num_spk.setSpecialValueText("Detect")
        self.num_spk.setValue(s.num_speakers)
        d.add(FormRow("Number of speakers", self.num_spk, "Set it when you know - it removes the guesswork", 140))
        self.neural_thr = LabeledSlider(0.3, 1.0, s.neural_threshold)
        d.add(FormRow("Neural threshold", self.neural_thr, "Higher = fewer speakers. Tuned default: 0.70"))
        self.mfcc_thr = LabeledSlider(0.5, 1.5, s.mfcc_threshold)
        d.add(FormRow("MFCC threshold", self.mfcc_thr, "Tuned default: 1.00"))
        lay.addWidget(d)

        m = Card("true", padding=20, spacing=6)
        m.add(label("Notes", "title"))
        m.add(label("Offline notes use TextRank and rules. A model writes richer summaries: Ollama keeps everything "
                    "on this PC.", "muted", wrap=True))
        self.provider = QComboBox()
        for k, v in PROVIDERS.items():
            self.provider.addItem(v, k)
        self.provider.setCurrentIndex(max(0, self.provider.findData(s.provider)))
        self.provider.currentIndexChanged.connect(self._prov)
        m.add(FormRow("Provider", self.provider))
        self.model = QLineEdit(s.model)
        m.add(FormRow("Model", self.model, "e.g. qwen2.5:7b, llama3.1:8b, gpt-4o-mini, claude-haiku-5-5"))
        self.base_url = QLineEdit(s.base_url)
        self.base_url.setPlaceholderText("default")
        m.add(FormRow("Base URL", self.base_url))
        self.api_key = QLineEdit(s.api_key)
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_key.setPlaceholderText("or OPENAI_API_KEY / ANTHROPIC_API_KEY")
        m.add(FormRow("API key", self.api_key, "Stored locally in settings.json"))
        tr = QHBoxLayout()
        tb = button("Test connection", "outlined", icon="network")
        tb.clicked.connect(self.test)
        tr.addWidget(tb)
        self.test_chip = Chip("not tested", "chip")
        tr.addWidget(self.test_chip)
        tr.addStretch(1)
        m.add(tr)
        lay.addWidget(m)
        self._prov()

        st = Card("true", padding=20, spacing=6)
        st.add(label("Storage", "title"))
        st.add(label(f"Meetings, models and settings live in {engine.home}", "muted", wrap=True))
        ob = button("Open folder", "outlined", icon="folder")
        ob.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(engine.home))))
        row = QHBoxLayout()
        row.addWidget(ob)
        row.addStretch(1)
        row.addWidget(label(f"MeetNote {__version__} · MIT © rrachitp", "caption"))
        st.add(row)
        lay.addWidget(st)
        lay.addStretch(1)

    def _prov(self, *_):
        k = self.provider.currentData()
        self.model.setPlaceholderText(DEFAULT_MODELS.get(k, "not needed"))
        for w in (self.model, self.base_url, self.api_key):
            w.setEnabled(k != "offline")

    def apply(self):
        s = self.engine.settings
        s.whisper_model = self.whisper.currentData()
        s.language = self.lang.currentData()
        s.device = self.device.currentData()
        s.speaker_model = self.spk_model.currentData()
        s.num_speakers = self.num_spk.value()
        s.neural_threshold = round(self.neural_thr.value(), 2)
        s.mfcc_threshold = round(self.mfcc_thr.value(), 2)
        s.provider = self.provider.currentData()
        s.model, s.base_url, s.api_key = self.model.text().strip(), self.base_url.text().strip(), self.api_key.text().strip()

    def save(self):
        self.apply()
        self.engine.save_settings()
        self.saved.emit()
        self.shell.toast("Settings saved.", "success")

    def test(self):
        self.apply()
        s = self.engine.settings
        client = make_client(s.provider, s.model, s.base_url, s.api_key)
        if client is None:
            self.test_chip.setText("offline: nothing to test")
            self.test_chip.set_kind("chip")
            return
        self.test_chip.setText("testing…")
        run_in_thread(lambda _w: client.complete("Reply with the single word: ok", "ping"),
                      on_result=lambda r: (self.test_chip.setText(f"✓ {client.label}: {r.strip()[:20]}"),
                                           self.test_chip.set_kind("success")),
                      on_error=lambda e: (self.test_chip.setText(e[:60]), self.test_chip.set_kind("error")))
