"""EM, F1 and pooled retrieval recall per attempt, and their means overall, by question type and
by parallel vs. chain questions."""
from __future__ import annotations

from reward.score import Trajectory, normalize, token_f1

SEARCH_TOOLS = ("semantic_search", "keyword_search")
METRICS = ("em", "f1", "recall", "chunk_recall", "answered", "turns", "calls", "max_calls_in_turn")
PARALLEL_TYPES = {"comparison", "bridge_comparison", "3hop2", "4hop2", "4hop3"}


def score_record(record: dict) -> dict:
    traj = Trajectory.build(record["gold_answer"], record["gold_titles"], record["grasp_trace"])
    answer = traj.final_answer()
    em = f1 = 0.0
    if answer is not None:
        em = max(float(normalize(answer) == normalize(g)) for g in traj.gold_answers)
        f1 = max(token_f1(answer, g) for g in traj.gold_answers)
    hits = [h for c in traj.calls()
            if c["tool"] in SEARCH_TOOLS and c["status"] == "ok" and c["delivered"]
            for h in c.get("hits", [])]
    gold_titles = {normalize(t) for t in traj.gold_titles}
    gold_chunks = set(record["gold_chunk_ids"])
    return {"qid": record["qid"], "type": record.get("type"), "answer": answer, "em": em, "f1": f1,
            "recall": len(gold_titles & {normalize(h["title"]) for h in hits}) / len(gold_titles),
            "chunk_recall": len(gold_chunks & {h["chunk_id"] for h in hits}) / len(gold_chunks),
            "answered": int(answer is not None), "turns": traj.t, "calls": traj.attempted_calls,
            "max_calls_in_turn": traj.max_calls_in_turn()}


def _means(rows: list) -> dict:
    return {"n": len(rows), **{m: sum(r[m] for r in rows) / len(rows) for m in METRICS}}


def aggregate(rows: list) -> dict:
    summary = _means(rows)
    types = sorted({r["type"] for r in rows if r.get("type")})
    summary["by_type"] = {t: _means([r for r in rows if r.get("type") == t]) for t in types}
    groups = {"parallel": [r for r in rows if r.get("type") in PARALLEL_TYPES],
              "chain": [r for r in rows if r.get("type") and r["type"] not in PARALLEL_TYPES]}
    summary["by_structure"] = {g: _means(rs) for g, rs in groups.items() if rs}
    return summary
