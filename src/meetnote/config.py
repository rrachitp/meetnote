"""Settings and the app data folder."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def app_home() -> Path:
    """%APPDATA%\\MeetNote on Windows, ~/.meetnote elsewhere (override: MEETNOTE_HOME)."""
    if os.environ.get("MEETNOTE_HOME"):
        p = Path(os.environ["MEETNOTE_HOME"])
    elif sys.platform == "win32" and os.environ.get("APPDATA"):
        p = Path(os.environ["APPDATA"]) / "MeetNote"
    else:
        p = Path.home() / ".meetnote"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Settings:
    # transcription
    whisper_model: str = "base"          # tiny | base | small | medium | large-v3 | distil-large-v3
    language: str = "auto"               # auto or an ISO code such as en, hi
    device: str = "auto"                 # auto | cpu | cuda
    live_captions: bool = True           # transcribe 15 s chunks while recording
    # speakers
    speaker_model: str = "neural"        # neural (WeSpeaker ONNX, downloads 26 MB once) | mfcc (built in)
    num_speakers: int = 0                # 0 = detect automatically
    mfcc_threshold: float = 1.0          # cosine distance cut-offs, tuned on the tune split (see README)
    neural_threshold: float = 0.70
    # recording
    record_mic: bool = True
    record_system: bool = True
    mic_device: str = ""                 # "" = Windows default
    speaker_device: str = ""
    # summaries
    provider: str = "offline"            # offline | ollama | openai | anthropic | openai_compat
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2

    @classmethod
    def load(cls, path: Path) -> Settings:
        if path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                names = {f.name for f in fields(cls)}
                return cls(**{k: v for k, v in d.items() if k in names})
            except (ValueError, TypeError):
                pass
        return cls()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def resource_dir() -> Path:
    """Folder that holds ``samples/`` and ``eval/``: the repo root, or the PyInstaller bundle."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]
