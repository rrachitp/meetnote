"""Meeting library: one folder per meeting with ``meeting.json`` (+ audio). Everything stays on this PC."""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .audio import AUDIO_EXTS, TRANSCRIPT_EXTS, Segment, fmt_time, merge_turns, parse_transcript, to_srt, to_vtt
from .summarize import Notes


@dataclass
class Meeting:
    id: str
    title: str
    created: float
    folder: Path
    duration: float = 0.0
    audio: str = ""                    # file name inside the folder ("" for transcript-only meetings)
    channels: dict[str, str] = field(default_factory=dict)  # {"mic": "mic.wav", "system": "system.wav"}
    segments: list[Segment] = field(default_factory=list)
    names: dict[str, str] = field(default_factory=dict)     # speaker id -> display name
    notes: Notes = field(default_factory=Notes)
    info: dict = field(default_factory=dict)                # engines, timings, language
    status: str = "new"                                     # new | processing | ready | failed

    @property
    def audio_path(self) -> Path | None:
        return self.folder / self.audio if self.audio else None

    def speaker_name(self, spk: str) -> str:
        return self.names.get(spk, spk)

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for s in self.segments:
            if s.speaker and s.speaker not in seen:
                seen.append(s.speaker)
        return seen

    def talk_time(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.segments:
            if s.speaker:
                out[s.speaker] = out.get(s.speaker, 0.0) + (s.end - s.start)
        return out

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "created": self.created, "duration": self.duration,
                "audio": self.audio, "channels": self.channels, "segments": [s.to_dict() for s in self.segments],
                "names": self.names, "notes": self.notes.to_dict(), "info": self.info, "status": self.status}

    @classmethod
    def from_dict(cls, d: dict, folder: Path) -> Meeting:
        return cls(d["id"], d["title"], d["created"], folder, d.get("duration", 0.0), d.get("audio", ""),
                   d.get("channels", {}), [Segment.from_dict(s) for s in d.get("segments", [])], d.get("names", {}),
                   Notes.from_dict(d.get("notes")), d.get("info", {}), d.get("status", "new"))

    # ---------------------------------------------------------- exports
    def to_markdown(self) -> str:
        n = self.notes
        when = time.strftime("%d %b %Y, %H:%M", time.localtime(self.created))
        out = [f"# {self.title}", "", f"*{when} · {fmt_time(self.duration)} · "
               f"{', '.join(self.speaker_name(s) for s in self.speakers) or 'no speakers'}*", ""]
        if n.summary:
            out += ["## Summary", "", n.summary, ""]
        if n.key_points:
            out += ["## Key points", ""] + [f"- {p}" for p in n.key_points] + [""]
        if n.decisions:
            out += ["## Decisions", ""] + [f"- {d}" for d in n.decisions] + [""]
        if n.action_items:
            out += ["## Action items", ""]
            for a in n.action_items:
                extra = " · ".join(x for x in (f"**{a.owner}**" if a.owner else "", f"due {a.due}" if a.due else "") if x)
                out.append(f"- [{'x' if a.done else ' '}] {a.task}" + (f" ({extra})" if extra else ""))
            out.append("")
        if n.open_questions:
            out += ["## Open questions", ""] + [f"- {q}" for q in n.open_questions] + [""]
        out += ["## Transcript", ""]
        for t in merge_turns(self.segments):
            out.append(f"**[{fmt_time(t.start)}] {self.speaker_name(t.speaker) or 'Speaker'}:** {t.text}  ")
        return "\n".join(out) + "\n"

    def export(self, fmt: str) -> str:
        if fmt == "md":
            return self.to_markdown()
        if fmt == "vtt":
            return to_vtt(self.segments, self.names)
        if fmt == "srt":
            return to_srt(self.segments, self.names)
        if fmt == "txt":
            return "\n".join(f"[{fmt_time(t.start)}] {self.speaker_name(t.speaker)}: {t.text}"
                             for t in merge_turns(self.segments))
        if fmt == "json":
            d = self.to_dict()
            d.pop("info", None)
            return json.dumps(d, indent=2, ensure_ascii=False)
        raise ValueError(f"Unknown format: {fmt}")


def _slug(text: str) -> str:
    return re.sub(r"[^\w-]+", "-", text.lower()).strip("-")[:40] or "meeting"


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def new(self, title: str = "") -> Meeting:
        now = time.time()
        title = title or time.strftime("Meeting %d %b %Y %H:%M", time.localtime(now))
        mid = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + uuid.uuid4().hex[:4]
        folder = self.root / mid
        folder.mkdir(parents=True)
        m = Meeting(mid, title, now, folder)
        self.save(m)
        return m

    def save(self, m: Meeting) -> None:
        tmp = m.folder / "meeting.json.tmp"
        tmp.write_text(json.dumps(m.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(m.folder / "meeting.json")  # atomic on the same volume

    def load(self, mid: str) -> Meeting:
        folder = self.root / mid
        return Meeting.from_dict(json.loads((folder / "meeting.json").read_text(encoding="utf-8")), folder)

    def all(self) -> list[Meeting]:
        out = []
        for f in self.root.glob("*/meeting.json"):
            try:
                out.append(Meeting.from_dict(json.loads(f.read_text(encoding="utf-8")), f.parent))
            except (ValueError, KeyError):
                continue
        return sorted(out, key=lambda m: m.created, reverse=True)

    def delete(self, mid: str) -> None:
        folder = (self.root / mid).resolve()
        if folder.parent == self.root.resolve() and (folder / "meeting.json").exists():
            shutil.rmtree(folder)

    def import_file(self, path: Path, title: str = "") -> Meeting:
        """Add an audio/video file (copied) or a .vtt/.srt transcript as a new meeting."""
        path = Path(path)
        ext = path.suffix.lower()
        m = self.new(title or path.stem.replace("_", " ").replace("-", " "))
        if ext in TRANSCRIPT_EXTS:
            segs = parse_transcript(path.read_text(encoding="utf-8", errors="ignore"))
            ids: dict[str, str] = {}
            for s in segs:  # keep the names from the file, but store them as display names
                if s.speaker:
                    sid = ids.setdefault(s.speaker, f"S{len(ids) + 1}")
                    m.names[sid] = s.speaker
                    s.speaker = sid
            m.segments = segs
            m.duration = segs[-1].end if segs else 0.0
            m.info["source"] = f"transcript {ext}"
            m.status = "transcribed"
        elif ext in AUDIO_EXTS:
            dest = m.folder / ("audio" + ext)
            shutil.copy2(path, dest)
            m.audio = dest.name
            m.info["source"] = path.name
        else:
            self.delete(m.id)
            raise ValueError(f"Unsupported file type: {ext}")
        self.save(m)
        return m

    def search(self, query: str) -> list[tuple[Meeting, list[Segment]]]:
        q = query.lower().strip()
        out = []
        for m in self.all():
            hits = [s for s in m.segments if q in s.text.lower()]
            if hits or q in m.title.lower():
                out.append((m, hits))
        return out
