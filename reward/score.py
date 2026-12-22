"""R = R_A + 0.7 R_R + 0.15 R_S + 0.5 R_E + 0.0375 R_P"""
from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass
from itertools import permutations

T = 10
ALPHA, BETA, GAMMA, LAM = 0.7, 0.15, 0.5, 0.0375
ANSWER_TAG_CAP, SPAM_CAP = 10, 0.25

SEARCH_TOOLS = ("semantic_search", "keyword_search")
EXECUTED = frozenset({"ok", "error"})
ATTEMPTED = frozenset({"ok", "error", "unknown_tool", "bad_json"})

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def _as_list(value) -> list:
    if isinstance(value, str):
        return [value]
    return [str(v) for v in list(value)]


@dataclass
class Trajectory:
    gold_answers: list
    gold_titles: list
    turns: list

    @classmethod
    def build(cls, answers, gold_titles, trace):
        return cls(_as_list(answers), _as_list(gold_titles), list(trace))

    @property
    def t(self) -> int:
        return len(self.turns)

    def calls(self) -> list:
        return [call for turn in self.turns for call in turn["calls"]]

    @property
    def attempted_calls(self) -> int:
        return sum(call["status"] in ATTEMPTED for call in self.calls())

    def max_calls_in_turn(self) -> int:
        return max((sum(c["status"] in ATTEMPTED for c in t["calls"]) for t in self.turns), default=0)

    def final_answer(self):
        answers = [t["answer_text"] for t in self.turns if t.get("answer_text") is not None]
        return answers[-1] if answers else None

    def n_answer_tags(self) -> int:
        return sum(t.get("n_answer_tags", 0) for t in self.turns)

    def titles(self, key: str) -> list:
        return [title for call in self.calls() for title in call.get(key, [])]


def normalize(text: str) -> str:
    text = "".join(ch for ch in str(text).lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(gold).split()
    if not pred or not ref:
        return float(pred == ref)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def set_f1(predicted: set, gold: set) -> float:
    same = len(predicted & gold)
    if same == 0:
        return 0.0
    precision, recall = same / len(predicted), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def search_reward(traj: Trajectory, gold: set) -> float:
    """(searches that found new gold / searches run) * (gold found / all gold).
    Calls in one turn get the lowest credit over all their orders."""
    if not gold:
        return 0.0
    seen, credited, executed = set(), 0, 0
    for turn in traj.turns:
        hits = []
        for call in turn["calls"]:
            if call["tool"] in SEARCH_TOOLS and call["status"] in EXECUTED:
                executed += 1
                hits.append(gold & {normalize(t) for t in call["surfaced_titles"]})
        if hits:
            def credit(order):
                found, n = set(seen), 0
                for h in order:
                    n += bool(h - found)
                    found |= h
                return n
            credited += min(credit(order) for order in permutations(hits))
            seen.update(*hits)
    if executed == 0:
        return 0.0
    return (credited / executed) * (len(seen) / len(gold))


def compute(traj: Trajectory) -> dict:
    gold_titles = {normalize(t) for t in traj.gold_titles}
    answer = traj.final_answer()
    r_a = 0.0
    if answer is not None:
        r_a = max((token_f1(answer, g) for g in traj.gold_answers), default=0.0)
    if traj.n_answer_tags() > ANSWER_TAG_CAP:
        r_a = min(r_a, SPAM_CAP)
    r_r = set_f1({normalize(t) for t in traj.titles("read_titles")}, gold_titles)
    r_s = search_reward(traj, gold_titles)
    g = 1.0 if r_a > 0.5 else 0.0
    t, a = traj.t, traj.attempted_calls + 1
    r_e = max(0.0, (T - t) / T) * g
    r_p = ((T - a) / T) * g
    score = r_a + ALPHA * r_r + BETA * r_s + GAMMA * r_e + LAM * r_p
    return {"score": score, "R_A": r_a, "R_R": r_r, "R_S": r_s, "R_E": r_e, "R_P": r_p,
            "turns": t, "calls": traj.attempted_calls, "max_calls_in_turn": traj.max_calls_in_turn(),
            "answered": float(answer is not None),
            "repaired_turns": sum(bool(turn.get("repaired")) for turn in traj.turns)}
