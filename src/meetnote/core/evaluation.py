"""Evaluation harnesses.

* :func:`eval_notes` - precision / recall of action items (owner + task keywords) and decisions on the
  hand-labelled meetings in ``eval/notes_eval.jsonl``.
* :func:`eval_speech` - word error rate and diarization error rate on the synthetic LibriSpeech meetings
  built by ``tools/make_eval_set.py``.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .audio import Segment, load_audio
from .diarize import der, diarize
from .summarize import find_actions, find_decisions, sentences
from .transcribe import wer


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9/ ]+", " ", s.lower())


def _match_action(pred, gold: dict) -> bool:
    if pred.owner.lower() != gold["owner"].lower():
        return False
    text = _norm(pred.task)
    return all(k.lower() in text for k in gold["keywords"])


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / max(1, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / max(1e-9, p + r)

    def as_dict(self) -> dict:
        return {"precision": round(self.precision, 3), "recall": round(self.recall, 3), "f1": round(self.f1, 3),
                "tp": self.tp, "fp": self.fp, "fn": self.fn}


@dataclass
class NotesReport:
    actions: PRF = field(default_factory=PRF)
    decisions: PRF = field(default_factory=PRF)
    meetings: int = 0
    details: list[dict] = field(default_factory=list)


def eval_notes(path: Path) -> NotesReport:
    rep = NotesReport()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        segs = [Segment(i * 5.0, i * 5.0 + 4.5, t["text"], t["speaker"]) for i, t in enumerate(m["turns"])]
        sents = sentences(segs)
        acts = find_actions(sents)
        decs = find_decisions(sents)
        used: set[int] = set()
        for g in m["actions"]:
            hit = next((i for i, a in enumerate(acts) if i not in used and _match_action(a, g)), None)
            if hit is None:
                rep.actions.fn += 1
            else:
                used.add(hit)
                rep.actions.tp += 1
        rep.actions.fp += len(acts) - len(used)
        dused: set[int] = set()
        for g in m["decisions"]:
            hit = next((i for i, d in enumerate(decs) if i not in dused and all(k in _norm(d) for k in g["keywords"])), None)
            if hit is None:
                rep.decisions.fn += 1
            else:
                dused.add(hit)
                rep.decisions.tp += 1
        rep.decisions.fp += len(decs) - len(dused)
        rep.meetings += 1
        rep.details.append({"title": m["title"], "predicted": [f"{a.owner}: {a.task}" for a in acts],
                            "decisions": decs})
    return rep


# ---------------------------------------------------------------- speech

def load_meetings(folder: Path, split: str = "test") -> list[tuple[Path, dict]]:
    out = []
    for js in sorted(Path(folder).glob("*.json")):
        ref = json.loads(js.read_text(encoding="utf-8"))
        if split in ("all", ref.get("split")):
            out.append((js.with_suffix(".wav"), ref))
    return out


def eval_speech(folder: Path, transcriber=None, embedders: dict | None = None, thresholds: dict | None = None,
                split: str = "test", known_speakers: bool = False,
                progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Score transcription (if ``transcriber``) and diarization for each embedder.

    Diarization is scored twice: on the reference segmentation ("oracle", isolates the speaker model) and,
    when a transcriber is given, end to end on Whisper's own segments and word timestamps."""
    meetings = load_meetings(folder, split)
    embedders = embedders or {}
    thresholds = thresholds or {}
    res: dict = {"meetings": len(meetings), "audio_minutes": 0.0, "wer": None, "rtf": None, "diarization": {}}
    errs = words = 0
    secs = audio_secs = 0.0
    dz: dict[str, dict[str, list[float]]] = {n: {"oracle": [], "e2e": [], "count_ok": []} for n in embedders}
    for i, (wav, ref) in enumerate(meetings):
        if progress:
            progress(i, len(meetings), wav.stem)
        audio = load_audio(wav)
        audio_secs += len(audio) / 16000
        refs = [(t["start"], t["end"], t["speaker"]) for t in ref["turns"]]
        oracle = [Segment(t["start"], t["end"], t["text"]) for t in ref["turns"]]
        hyp_segs = None
        if transcriber is not None:
            t0 = time.perf_counter()
            hyp_segs, _info = transcriber.transcribe(audio)
            secs += time.perf_counter() - t0
            w = wer(" ".join(t["text"] for t in ref["turns"]), " ".join(s.text for s in hyp_segs))
            errs += w["errors"]
            words += w["words"]
        k = ref["speakers"] if known_speakers else 0
        for name, emb in embedders.items():
            thr = thresholds.get(name, 0.7)
            r = diarize(audio, [Segment(s.start, s.end, s.text) for s in oracle], emb, thr, k)
            d = der(refs, [(s.start, s.end, s.speaker) for s in r.segments])
            dz[name]["oracle"].append(d["der"])
            dz[name]["count_ok"].append(float(d["hyp_speakers"] == ref["speakers"]))
            if hyp_segs is not None:
                r2 = diarize(audio, [Segment(s.start, s.end, s.text, "", list(s.words)) for s in hyp_segs], emb, thr, k)
                dz[name]["e2e"].append(der(refs, [(s.start, s.end, s.speaker) for s in r2.segments])["der"])
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    res["audio_minutes"] = round(audio_secs / 60, 1)
    if transcriber is not None:
        res["wer"] = round(errs / max(1, words), 4)
        res["rtf"] = round(secs / max(1e-9, audio_secs), 3)
        res["transcriber"] = transcriber.name
    for name, d in dz.items():
        res["diarization"][name] = {"der_oracle": mean(d["oracle"]), "der_end_to_end": mean(d["e2e"]),
                                    "speaker_count_correct": mean(d["count_ok"])}
    return res
