import json
from pathlib import Path

from meetnote.core.audio import Segment, parse_transcript
from meetnote.core.evaluation import eval_notes
from meetnote.core.summarize import (
    DUE, Notes, find_actions, find_decisions, make_notes, offline_notes, sentences, textrank,
)

ROOT = Path(__file__).resolve().parents[1]


def _segs(lines):
    return [Segment(i * 5.0, i * 5 + 4.0, t, s) for i, (s, t) in enumerate(lines)]


def test_actions_owner_due_and_acceptance_merge():
    sents = sentences(_segs([
        ("Priya", "Rahul, can you fix the login bug by Wednesday?"),
        ("Rahul", "Sure, I'll take it."),
        ("Anita", "I'll share the dashboard preview tomorrow."),
        ("Anita", "If I had time I would redo the docs."),
        ("Priya", "We need to update the API docs before release."),
    ]))
    acts = find_actions(sents)
    assert [(a.owner, a.due) for a in acts] == [("Rahul", "by Wednesday"), ("Anita", "tomorrow"), ("Team", "")]
    assert "login bug" in acts[0].task


def test_decisions_resolve_that():
    sents = sentences(_segs([("Lena", "We could ship booking first and payments later."), ("Sam", "Let's go with that.")]))
    d = find_decisions(sents)
    assert len(d) == 1 and "booking first" in d[0]


def test_due_phrases():
    for s in ("by Friday", "end of the month", "tomorrow", "next week", "before 15th March", "by the end of the week"):
        assert DUE.search(f"I'll do it {s}"), s


def test_textrank_picks_central_sentences():
    segs = _segs([("A", "The budget for the marketing campaign is too small this quarter."),
                  ("B", "I agree the marketing budget is the main issue for this campaign."),
                  ("C", "Lunch was nice today by the way, the paneer was great."),
                  ("A", "So we should ask finance to increase the marketing campaign budget.")])
    idx = textrank(sentences(segs), 2)
    assert 2 not in idx and len(idx) == 2


def test_sample_meeting_notes():
    segs = parse_transcript((ROOT / "samples" / "product-sync.vtt").read_text(encoding="utf-8"))
    n = offline_notes(segs)
    owners = {a.owner for a in n.action_items}
    assert {"Arjun", "Rahul", "Sneha", "Priya"} <= owners
    assert any("moving the prompt" in d.lower() for d in n.decisions)
    assert any("tablet" in q.lower() for q in n.open_questions)
    assert n.summary and n.key_points and n.topics
    back = Notes.from_dict(json.loads(json.dumps(n.to_dict())))
    assert back.action_items[0].task == n.action_items[0].task


def test_eval_sets_regression():
    dev = eval_notes(ROOT / "eval" / "notes_eval.jsonl")
    held = eval_notes(ROOT / "eval" / "notes_heldout.jsonl")
    assert dev.actions.f1 >= 0.9 and dev.decisions.f1 >= 0.9
    assert held.actions.f1 >= 0.75 and held.decisions.f1 >= 0.9


class FakeLLM:
    label = "fake:model"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_llm_notes_and_fallback():
    segs = _segs([("Priya", "Rahul will fix the bug by Friday."), ("Rahul", "Okay.")])
    reply = '```json\n{"summary": "Bug fix planned.", "key_points": ["bug"], "decisions": [], ' \
            '"action_items": [{"task": "Fix the bug", "owner": "Rahul", "due": "Friday"}], ' \
            '"open_questions": [], "topics": ["bug"]}\n```'
    n = make_notes(segs, client=FakeLLM(reply))
    assert n.engine == "fake:model" and n.action_items[0].owner == "Rahul" and n.summary == "Bug fix planned."
    bad = make_notes(segs, client=FakeLLM(RuntimeError("down")))
    assert bad.engine == "offline" and "down" in bad.error and bad.action_items
