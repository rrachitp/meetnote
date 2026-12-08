"""Who spoke when: windowed speaker embeddings + average-linkage clustering + word-level assignment.

Pipeline
1. Speech regions come from the transcript segments (or the energy VAD when there is no transcript).
2. Each region is cut into 1.5 s windows with 0.75 s hop and embedded (MFCC statistics or WeSpeaker).
3. Windows are clustered (cosine, average linkage). The number of speakers is either given or found by
   cutting the tree at a tuned distance threshold.
4. Every 10 ms frame takes the label of the nearest window centre. Words (from Whisper word timestamps)
   take the label at their midpoint, and a segment is split wherever the speaker changes, so a Whisper
   segment that spans two people is divided correctly.

For two-channel recordings (your microphone + what the PC plays), segments that are clearly louder on the
mic channel are labelled **You** before clustering the rest, which is cheap and very reliable.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .audio import SR, Segment
from .cluster import cluster
from .features import frame_energy_db, vad

YOU = "You"


@dataclass
class DiarizationResult:
    segments: list[Segment]
    speakers: list[str]
    windows: int
    embedder: str


def make_windows(regions: list[tuple[float, float]], win: float = 1.5, hop: float = 0.75,
                 min_len: float = 0.3) -> list[tuple[float, float]]:
    out = []
    for s, e in regions:
        length = e - s
        if length < min_len:
            continue
        if length <= win:
            out.append((s, e))
            continue
        t = s
        while t + win < e:
            out.append((t, t + win))
            t += hop
        out.append((max(s, e - win), e))
    return out


def _merge_regions(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(regions):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _frame_labels(windows: list[tuple[float, float]], labels: np.ndarray, n_frames: int) -> np.ndarray:
    """Label every 10 ms frame with the label of the nearest window centre (-1 where nothing is close)."""
    out = -np.ones(n_frames, dtype=int)
    if not windows:
        return out
    centres = np.array([(s + e) / 2 for s, e in windows])
    order = np.argsort(centres)
    centres, labels = centres[order], np.asarray(labels)[order]
    t = (np.arange(n_frames) + 0.5) / 100.0
    idx = np.clip(np.searchsorted(centres, t), 1, len(centres) - 1) if len(centres) > 1 else np.zeros(n_frames, int)
    if len(centres) > 1:
        left = idx - 1
        pick = np.where(np.abs(t - centres[left]) <= np.abs(t - centres[idx]), left, idx)
    else:
        pick = idx
    near = np.abs(t - centres[pick]) <= 1.5
    out[near] = labels[pick][near]
    return out


def _label_at(frames: np.ndarray, s: float, e: float) -> int:
    a, b = int(s * 100), max(int(s * 100) + 1, int(e * 100))
    seg = frames[a:b]
    seg = seg[seg >= 0]
    return int(Counter(seg.tolist()).most_common(1)[0][0]) if len(seg) else -1


def assign(segments: list[Segment], frames: np.ndarray, min_run: float = 0.6) -> list[Segment]:
    """Give each segment (or word run) a cluster id, splitting segments at speaker changes."""
    out: list[Segment] = []
    for seg in segments:
        if seg.speaker == YOU:
            out.append(seg)
            continue
        if not seg.words:
            out.append(Segment(seg.start, seg.end, seg.text, str(_label_at(frames, seg.start, seg.end)), []))
            continue
        labs = [_label_at(frames, w.start, w.end) for w in seg.words]
        whole = _label_at(frames, seg.start, seg.end)
        labs = [lab if lab >= 0 else whole for lab in labs]
        runs: list[list] = []  # [label, [words]]
        for w, lab in zip(seg.words, labs):
            if runs and runs[-1][0] == lab:
                runs[-1][1].append(w)
            else:
                runs.append([lab, [w]])
        # absorb runs that are too short to be a real turn
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for i, (_lab, ws) in enumerate(runs):
                if ws[-1].end - ws[0].start < min_run and len(ws) <= 3:
                    j = i - 1 if i > 0 else i + 1
                    if j < i:
                        runs[j][1].extend(ws)
                    else:
                        runs[j][1][:0] = ws
                    runs.pop(i)
                    changed = True
                    break
        # merge neighbours that now share a label
        merged: list[list] = []
        for lab, ws in runs:
            if merged and merged[-1][0] == lab:
                merged[-1][1].extend(ws)
            else:
                merged.append([lab, list(ws)])
        for lab, ws in merged:
            text = "".join(w.text for w in ws).strip() if ws[0].text.startswith(" ") else " ".join(
                w.text.strip() for w in ws)
            out.append(Segment(ws[0].start, ws[-1].end, text, str(lab), ws))
    return out


def channel_split(segments: list[Segment], mic: np.ndarray, system: np.ndarray, margin_db: float = 6.0) -> list[Segment]:
    """Mark segments that are clearly louder on the microphone (normalised per channel) as ``You``."""
    def norm_levels(a):
        e = frame_energy_db(a)
        ref = np.percentile(e, 95) if len(e) else 0.0
        return e - ref

    em, es = norm_levels(mic), norm_levels(system)
    n = min(len(em), len(es))
    out = []
    for s in segments:
        a, b = int(s.start * 100), max(int(s.start * 100) + 1, int(s.end * 100))
        a, b = min(a, n), min(b, n)
        if b > a and np.median(em[a:b]) > np.median(es[a:b]) + margin_db:
            out.append(Segment(s.start, s.end, s.text, YOU, s.words))
        else:
            out.append(s)
    return out


def diarize(audio: np.ndarray, segments: list[Segment] | None, embedder, threshold: float,
            num_speakers: int = 0, max_speakers: int = 8) -> DiarizationResult:
    """Label ``segments`` with speakers ``S1``, ``S2``... (``You`` labels are kept)."""
    dur = len(audio) / SR
    if segments:
        todo = [s for s in segments if s.speaker != YOU]
        regions = _merge_regions([(s.start, min(s.end, dur)) for s in todo])
    else:
        todo = [Segment(s, e, "") for s, e in vad(audio)]
        segments = todo
        regions = [(s.start, s.end) for s in todo]
    windows = make_windows(regions)
    if len(windows) == 0:
        return DiarizationResult(list(segments), sorted({s.speaker for s in segments if s.speaker}), 0, embedder.name)
    embedder.prepare(audio)
    emb = embedder.embed(windows)
    k = num_speakers if num_speakers and num_speakers > 0 else None
    if k is not None and k > len(windows):
        k = len(windows)
    labels = cluster(emb, threshold=threshold, k=k, max_k=max_speakers)
    frames = _frame_labels(windows, labels, int(dur * 100) + 1)
    labelled = assign(list(segments), frames)
    # rename cluster ids to S1, S2... in order of first appearance
    names: dict[str, str] = {}
    for s in labelled:
        if s.speaker not in (YOU, "") and s.speaker not in names:
            names[s.speaker] = f"S{len(names) + 1}"
    for s in labelled:
        if s.speaker in names:
            s.speaker = names[s.speaker]
        elif s.speaker == "-1":
            s.speaker = "S1" if names else "S1"
    speakers = ([YOU] if any(s.speaker == YOU for s in labelled) else []) + list(names.values())
    return DiarizationResult(labelled, speakers, len(windows), embedder.name)


# ---------------------------------------------------------------- scoring

def _track(turns: list[tuple[float, float, str]], n: int, ids: dict[str, int]) -> np.ndarray:
    t = -np.ones(n, dtype=int)
    for s, e, spk in turns:
        t[int(round(s * 100)):int(round(e * 100))] = ids.setdefault(spk, len(ids))
    return t


def der(reference: list[tuple[float, float, str]], hypothesis: list[tuple[float, float, str]],
        collar: float = 0.25) -> dict:
    """Diarization error rate (frame-based, 10 ms) with the optimal speaker mapping.

    A ``collar`` around every reference boundary is not scored (standard NIST practice). Returns the
    rate plus its parts: missed speech, false alarm and speaker confusion, all as fractions of scored
    reference speech."""
    end = max([e for _, e, _ in reference + hypothesis] or [0.0])
    n = int(end * 100) + 2
    rid: dict[str, int] = {}
    hid: dict[str, int] = {}
    ref, hyp = _track(reference, n, rid), _track(hypothesis, n, hid)
    scored = np.ones(n, dtype=bool)
    c = int(collar * 100)
    for s, e, _ in reference:
        for b in (int(round(s * 100)), int(round(e * 100))):
            scored[max(0, b - c):b + c] = False
    ref, hyp = ref[scored], hyp[scored]
    total = int((ref >= 0).sum())
    if total == 0:
        return {"der": 0.0, "miss": 0.0, "false_alarm": 0.0, "confusion": 0.0, "ref_speakers": 0, "hyp_speakers": len(hid)}
    miss = int(((ref >= 0) & (hyp < 0)).sum())
    fa = int(((ref < 0) & (hyp >= 0)).sum())
    both = (ref >= 0) & (hyp >= 0)
    overlap = np.zeros((len(rid), max(1, len(hid))), dtype=np.int64)
    np.add.at(overlap, (ref[both], hyp[both]), 1)
    best = _best_mapping(overlap)
    confusion = int(both.sum()) - best
    return {"der": (miss + fa + confusion) / total, "miss": miss / total, "false_alarm": fa / total,
            "confusion": confusion / total, "ref_speakers": len(rid), "hyp_speakers": len(hid)}


def _best_mapping(m: np.ndarray) -> int:
    """Max total overlap of a one-to-one speaker mapping (exhaustive for small cases, greedy otherwise)."""
    r, h = m.shape
    if min(r, h) == 0:
        return 0
    if max(r, h) <= 8:
        if r <= h:
            return max(sum(m[i, p[i]] for i in range(r)) for p in itertools.permutations(range(h), r))
        return max(sum(m[p[j], j] for j in range(h)) for p in itertools.permutations(range(r), h))
    total, mm = 0, m.astype(float).copy()
    for _ in range(min(r, h)):
        i, j = np.unravel_index(np.argmax(mm), mm.shape)
        total += int(m[i, j])
        mm[i, :] = -1
        mm[:, j] = -1
    return total
