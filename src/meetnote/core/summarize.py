"""Meeting notes: summary, key points, decisions, action items (owner + due date) and open questions.

Two engines with the same output format:

* **Offline** (default, no model): TextRank over sentences for key points, plus pattern rules for
  commitments ("I'll send...", "Priya, can you...", "we need to..."), decisions ("let's go with...",
  "we agreed...") and open questions. Owners come from the speaker or a name in the sentence; due dates
  from phrases such as "by Friday", "tomorrow" or "end of the month".
* **LLM** (Ollama, OpenAI, Anthropic or any OpenAI-compatible server): the transcript (map-reduce for long
  meetings) is turned into the same JSON structure. If the model fails, the offline notes are returned.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from .audio import Segment, fmt_time, merge_turns
from .llm import LLMError, complete_json

STOP = set("""a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself yourselves yeah okay ok um uh like right so well also really think know going got get gonna
want one thing things lot kind sort mean actually maybe just i'm it's that's we're you're they're don't can't i'll we'll
we've i've there's let's need""".split())


@dataclass
class ActionItem:
    task: str
    owner: str = ""
    due: str = ""
    time: float = 0.0
    done: bool = False


@dataclass
class Notes:
    summary: str = ""
    key_points: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    engine: str = "offline"
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Notes:
        if not d:
            return cls()
        d = dict(d)
        d["action_items"] = [ActionItem(**a) for a in d.get("action_items", [])]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- sentences

@dataclass
class Sentence:
    text: str
    speaker: str
    time: float


def sentences(segs: list[Segment], names: dict[str, str] | None = None) -> list[Sentence]:
    names = names or {}
    out = []
    for turn in merge_turns(segs):
        who = names.get(turn.speaker, turn.speaker)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", turn.text.strip()):
            s = s.strip()
            if len(s) > 1:
                out.append(Sentence(s, who, turn.start))
    return out


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z'-]+", text.lower()) if w not in STOP and len(w) > 2]


# ---------------------------------------------------------------- TextRank

def textrank(sents: list[Sentence], k: int) -> list[int]:
    """Indices of the ``k`` most central sentences (TF-IDF cosine graph + PageRank), in time order."""
    cand = [i for i, s in enumerate(sents) if len(s.text.split()) >= 6]
    if not cand:
        return []
    docs = [_words(sents[i].text) for i in cand]
    df = Counter(w for d in docs for w in set(d))
    vocab = {w: j for j, w in enumerate(df)}
    if not vocab:
        return cand[:k]
    n = len(docs)
    m = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            m[i, vocab[w]] = (1 + math.log(c)) * math.log((1 + n) / (1 + df[w]))
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    sim = m @ m.T
    np.fill_diagonal(sim, 0)
    row = sim.sum(axis=1, keepdims=True)
    p = np.divide(sim, row, out=np.full_like(sim, 1.0 / n), where=row > 0)
    r = np.full(n, 1.0 / n)
    for _ in range(60):
        r = 0.15 / n + 0.85 * (p.T @ r)
    top = sorted(np.argsort(-r)[:k])
    return [cand[i] for i in top]


# ---------------------------------------------------------------- rules

_DAYS = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_MONTHS = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
DUE = re.compile(
    rf"\b(?:(?:by|before|on|until|till|due)\s+(?:the\s+)?(?:next\s+|this\s+)?(?:{_DAYS}|tomorrow|tonight|today|"
    rf"eod|end of (?:the )?(?:day|week|month|quarter|sprint)|next week|{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{_MONTHS}|\d{{1,2}}(?:st|nd|rd|th))|"
    rf"(?:tomorrow|tonight|next week|this week|end of (?:the )?(?:day|week|month)|first thing tomorrow|eod|"
    rf"(?:next|this) {_DAYS}))\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:i'll|i will|i'm going to|i am going to|i can take|let me|i'll take|i'll handle|"
                          r"i'll get|i'll make sure|i'll follow up|i'll send|i'll do|i'll look into|i'll check)\b", re.I)
ASK_NAME = re.compile(r"^(?:(?:and|so|okay|ok|also),?\s+)?([A-Z][a-z]+),?\s+(?:can|could|would|will) you\b|"
                      r"\b(?:can|could|would|will) you,?\s+([A-Z][a-z]+),", re.I)
NAME_WILL = re.compile(r"\b([A-Z][a-z]+)(?: and ([A-Z][a-z]+))? (?:will|is going to|are going to|is taking|"
                       r"needs to|has to|should)\b")
TEAM = re.compile(r"\b(?:we need to|we have to|we must|we should|need to make sure|action item|to-?do|"
                  r"follow up on|someone (?:needs|has) to)\b", re.I)
REQUEST = re.compile(r"\b(?:can|could|would|will) you\b", re.I)
DECISION = re.compile(r"\b(?:we(?:'ve| have)? decided|decided to|let's go with|we'll go with|we're going with|"
                      r"we agreed|we agree|agreed(?: then)?[,.]|final decision|decision is|we'll stick with|"
                      r"let's stick with|so it's settled|we will go with|go ahead with|approved)\b", re.I)
OPEN = re.compile(r"\b(?:not sure|still open|tbd|to be decided|we'll figure out|figure out later|park (?:this|that)|"
                  r"open question|no answer yet|need to check whether|unclear)\b", re.I)
NEGATED = re.compile(r"\b(?:i'll never|i will never|i won't|if i|i would|i'd|i'll be honest|i'll admit|"
                     r"i'll say|i will say|let me (?:think|see|know|guess|ask|explain|be clear|start|just say))\b", re.I)
NOT_NAMES = {"I", "We", "You", "They", "It", "This", "That", "So", "And", "But", "Then", "Okay", "Ok", "Also", "Yes",
             "No", "Well", "Who", "What", "Everyone", "Somebody", "Someone", "Nobody", "Thanks", "Sure", "Great", "Right"}


ANAPHOR = re.compile(r"\b(?:it|that|them|this|those)\b", re.I)


def _clean(text: str) -> str:
    t = re.sub(r"^(?:(?:okay|ok|so|yeah|yes|and|alright|right|um|uh|well|also|great|sure|cool)[,.]?\s+)+", "", text,
               flags=re.I)
    t = t.strip().rstrip(".")
    return t[:1].upper() + t[1:] if t else t


def find_actions(sents: list[Sentence], known_names: set[str] | None = None) -> list[ActionItem]:
    items: list[ActionItem] = []
    index: list[int] = []  # sentence index of each item
    for i, s in enumerate(sents):
        t = s.text
        if NEGATED.search(t) and not REQUEST.search(t):
            continue
        owner = ""
        m = ASK_NAME.search(t)
        if m and REQUEST.search(t):
            name = (m.group(1) or m.group(2) or "").capitalize()
            if name and name not in NOT_NAMES:
                owner = name
        if not owner and FIRST_PERSON.search(t) and "?" not in t:
            owner = s.speaker
        if not owner:
            m = NAME_WILL.search(t)
            if m and m.group(1) not in NOT_NAMES:
                owner = m.group(1) + (f" and {m.group(2)}" if m.group(2) else "")
        if not owner and REQUEST.search(t) and t.rstrip().endswith("?"):
            nxt = sents[i + 1] if i + 1 < len(sents) else None
            if nxt and nxt.speaker != s.speaker and re.match(r"^(?:sure|yes|yeah|ok|okay|will do|on it|no problem|"
                                                             r"i can|i'll)", nxt.text, re.I):
                owner = nxt.speaker
        if not owner and TEAM.search(t) and "?" not in t:
            owner = "Team"
        if not owner:
            continue
        due = DUE.search(t)
        item = ActionItem(_clean(t), owner, due.group(0) if due else "", s.time)
        # "Sure, I'll take it." right after a request is an acceptance, not a new task: merge into the request
        if (items and owner == s.speaker and ANAPHOR.search(t) and len(t.split()) <= 9
                and i - index[-1] <= 2 and sents[index[-1]].speaker != s.speaker):
            prev = items[-1]
            prev.owner = owner
            prev.due = item.due or prev.due
            continue
        items.append(item)
        index.append(i)
    # de-duplicate near-identical items
    out: list[ActionItem] = []
    for it in items:
        w = set(_words(it.task))
        if any(o.owner == it.owner and len(w & set(_words(o.task))) >= 0.8 * max(1, len(w)) for o in out):
            continue
        out.append(it)
    return out


def find_decisions(sents: list[Sentence]) -> list[str]:
    out = []
    for i, s in enumerate(sents):
        if not DECISION.search(s.text) or "?" in s.text:
            continue
        text = _clean(s.text)
        # "Let's go with that." / "Decision is final." need the sentence they refer to
        if i > 0 and len(s.text.split()) <= 6 and (ANAPHOR.search(s.text) or "final" in s.text.lower()):
            text = f"{_clean(sents[i - 1].text)} ({text.lower()})"
        out.append(text)
    return out


def find_open_questions(sents: list[Sentence]) -> list[str]:
    out = []
    for i, s in enumerate(sents):
        if OPEN.search(s.text):
            out.append(_clean(s.text))
        elif s.text.endswith("?") and not REQUEST.search(s.text) and len(s.text.split()) >= 5:
            # a question nobody answered: the next sentence is another question or a different topic
            nxt = sents[i + 1].text if i + 1 < len(sents) else ""
            if not nxt or nxt.endswith("?"):
                out.append(_clean(s.text))
    return out


def topics(sents: list[Sentence], k: int = 8) -> list[str]:
    words = [w for s in sents for w in _words(s.text)]
    bigrams = Counter(f"{a} {b}" for s in sents for a, b in zip(_words(s.text), _words(s.text)[1:]))
    uni = Counter(words)
    out: list[str] = [b for b, c in bigrams.most_common(k) if c >= 2]
    for w, _c in uni.most_common(k * 2):
        if len(out) >= k:
            break
        if not any(w in b.split() for b in out):
            out.append(w)
    return out[:k]


def offline_notes(segs: list[Segment], names: dict[str, str] | None = None) -> Notes:
    sents = sentences(segs, names)
    if not sents:
        return Notes(summary="No speech found.")
    k = min(7, max(3, len(sents) // 15))
    key = [f"{sents[i].speaker + ': ' if sents[i].speaker else ''}{_clean(sents[i].text)}" for i in textrank(sents, k)]
    speakers = [n for n, _ in Counter(s.speaker for s in sents if s.speaker).most_common()]
    dur = segs[-1].end - segs[0].start if segs else 0
    tops = topics(sents, 6)
    actions = find_actions(sents, set(speakers))
    decisions = find_decisions(sents)
    summary = (f"A {fmt_time(dur)} conversation" + (f" between {', '.join(speakers[:-1])} and {speakers[-1]}"
                                                      if len(speakers) > 1 else (f" with {speakers[0]}" if speakers else ""))
               + (f" about {', '.join(tops[:3])}" if tops else "") + f". {len(decisions)} decision(s) and "
               f"{len(actions)} action item(s) were found.")
    return Notes(summary, key, decisions, actions, find_open_questions(sents), tops, "offline")


# ---------------------------------------------------------------- LLM

SYSTEM = ("You write accurate meeting notes from a transcript. Use only facts stated in the transcript; never invent "
          "names, dates or numbers. Owners must be speaker names or people named in the transcript.")
SCHEMA = ('{"summary": "3-5 sentences", "key_points": ["..."], "decisions": ["..."], '
          '"action_items": [{"task": "...", "owner": "name or Team", "due": "as said, or empty"}], '
          '"open_questions": ["..."], "topics": ["..."]}')


def transcript_text(segs: list[Segment], names: dict[str, str] | None = None) -> str:
    names = names or {}
    return "\n".join(f"[{fmt_time(t.start)}] {names.get(t.speaker, t.speaker) or 'Speaker'}: {t.text}"
                     for t in merge_turns(segs))


def _chunks(text: str, max_chars: int = 24_000) -> list[str]:
    lines, out, cur = text.split("\n"), [], ""
    for ln in lines:
        if len(cur) + len(ln) > max_chars and cur:
            out.append(cur)
            cur = ""
        cur += ln + "\n"
    if cur:
        out.append(cur)
    return out


def llm_notes(client, segs: list[Segment], names: dict[str, str] | None = None, progress=None) -> Notes:
    text = transcript_text(segs, names)
    parts = _chunks(text)
    if len(parts) == 1:
        data = complete_json(client, SYSTEM, f"Transcript:\n{text}\n\nReturn JSON exactly like: {SCHEMA}")
    else:  # map-reduce for long meetings
        partials = []
        for i, p in enumerate(parts):
            if progress:
                progress(i, len(parts) + 1, f"Summarising part {i + 1}/{len(parts)}")
            partials.append(complete_json(client, SYSTEM, f"Part {i + 1} of a meeting transcript:\n{p}\n\n"
                                                          f"Return JSON exactly like: {SCHEMA}"))
        import json
        data = complete_json(client, SYSTEM, "Merge these partial notes of one meeting into one set of notes, removing "
                                             f"duplicates:\n{json.dumps(partials)}\n\nReturn JSON exactly like: {SCHEMA}")
    if not isinstance(data, dict):
        raise LLMError("Unexpected JSON shape")
    acts = []
    for a in data.get("action_items") or []:
        if isinstance(a, dict) and a.get("task"):
            acts.append(ActionItem(str(a["task"]), str(a.get("owner") or ""), str(a.get("due") or "")))
        elif isinstance(a, str):
            acts.append(ActionItem(a))
    lst = lambda k: [str(x) for x in (data.get(k) or []) if x]
    return Notes(str(data.get("summary", "")), lst("key_points"), lst("decisions"), acts, lst("open_questions"),
                 lst("topics"), getattr(client, "label", "llm"))


def make_notes(segs: list[Segment], names: dict[str, str] | None = None, client=None, progress=None) -> Notes:
    if client is None:
        return offline_notes(segs, names)
    try:
        return llm_notes(client, segs, names, progress)
    except Exception as e:  # network, JSON, model errors -> still give the user notes
        n = offline_notes(segs, names)
        n.error = f"{type(e).__name__}: {e}"
        return n
