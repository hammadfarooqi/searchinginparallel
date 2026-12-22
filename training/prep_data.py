"""Training data: 32 HotpotQA + 32 cleaned 2Wiki questions per step, no question repeated.
Validation: 128 + 128 held-out questions.

2Wiki cleaning only selects questions: it drops train questions whose gold title set equals a 2Wiki
test question's, samples question types at the test split's shares, and keeps yes/no answers at
about 10% (half yes, half no).

The questions come in three stages of 270, 135 and 200 steps of data, each drawn only from questions
the earlier stages did not use, with its own seed. Training reads the first 600 steps in order.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from agent.prompt import build_messages

STAGES = (270, 135, 200)
N_VAL_EACH = 128
YES_NO_SHARE = 0.10
COMPARISON_STYLE = ("comparison", "bridge_comparison")


def load(corpus_dir: str) -> list:
    with open(os.path.join(corpus_dir, "questions.jsonl")) as f:
        return [json.loads(line) for line in f]


def yes_no(q: dict):
    a = q["answer"].strip().lower()
    return a if a in ("yes", "no") else None


def answer_class(q: dict) -> str:
    return yes_no(q) or "other"


def largest_remainder(shares: dict, n: int) -> dict:
    total = sum(shares.values())
    exact = {k: n * v / total for k, v in shares.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def wiki_targets(val: list, n: int) -> dict:
    type_n = largest_remainder(Counter(q["type"] for q in val), n)
    yn_val = Counter(q["type"] for q in val if yes_no(q))
    yn_n = largest_remainder({t: yn_val[t] for t in COMPARISON_STYLE}, round(n * YES_NO_SHARE))
    targets = {}
    for t, count in type_n.items():
        if t in COMPARISON_STYLE:
            yes = yn_n[t] // 2
            no = yn_n[t] - yes
            targets[(t, "yes")], targets[(t, "no")], targets[(t, "other")] = yes, no, count - yes - no
        else:
            targets[(t, "other")] = count
    return targets


def sample_wiki(pool: list, targets: dict, rng: random.Random) -> list:
    by_cell = {}
    for q in pool:
        by_cell.setdefault((q["type"], answer_class(q)), []).append(q)
    picked = []
    for cell in sorted(targets):
        picked += rng.sample(by_cell.get(cell, []), targets[cell])
    return picked


def interleave(a: list, b: list, block: int, rng: random.Random) -> list:
    a, b = rng.sample(a, len(a)), rng.sample(b, len(b))
    out, half = [], block // 2
    for i in range(0, len(a), half):
        chunk = a[i:i + half] + b[i:i + half]
        rng.shuffle(chunk)
        out += chunk
    return out


def build_lists(hotpot: list, wiki: list, wiki_test: list, seed: int) -> tuple:
    test_sets = {frozenset(q["gold_titles"]) for q in wiki_test}
    hot_all = [dict(q, _dataset="hotpotqa") for q in hotpot]
    wiki_all = [dict(q, _dataset="2wiki") for q in wiki if frozenset(q["gold_titles"]) not in test_sets]

    n_each = 32 * STAGES[0]
    rng = random.Random(seed)
    hot_pick = rng.sample(hot_all, n_each + N_VAL_EACH)
    hot_train, hot_val = hot_pick[:n_each], hot_pick[n_each:]
    wiki_train = sample_wiki(wiki_all, wiki_targets(wiki_test, n_each), rng)
    used = {q["qid"] for q in wiki_train}
    wiki_val = sample_wiki([q for q in wiki_all if q["qid"] not in used],
                           wiki_targets(wiki_test, N_VAL_EACH), rng)
    train = interleave(hot_train, wiki_train, 64, rng)
    val = interleave(hot_val, wiki_val, 64, rng)

    used = {q["qid"] for q in train + val}
    for i, steps in enumerate(STAGES[1:], 1):
        rng = random.Random(seed + i)
        hot_left = [q for q in hot_all if q["qid"] not in used]
        wiki_left = [q for q in wiki_all if q["qid"] not in used]
        stage = interleave(rng.sample(hot_left, 32 * steps),
                           sample_wiki(wiki_left, wiki_targets(wiki_test, 32 * steps), rng), 64, rng)
        train += stage
        used |= {q["qid"] for q in stage}
    return train, val


def to_row(q: dict, cap: int, index: int, urls: dict) -> dict:
    return {
        "data_source": q["_dataset"],
        "agent_name": "grasp_tool_agent",
        "prompt": build_messages(q["question"], cap),
        "reward_model": {"style": "rule",
                         "ground_truth": {"answers": [q["answer"]], "gold_titles": list(q["gold_titles"])}},
        "extra_info": {"qid": q["qid"], "index": index, "dataset": q["_dataset"], "type": q["type"],
                       "tools_kwargs": {"base_url": urls[q["_dataset"]]}},
    }


def main():
    import pandas as pd
    p = argparse.ArgumentParser()
    p.add_argument("--hotpot-dir", required=True)
    p.add_argument("--wiki-dir", required=True)
    p.add_argument("--wiki-test-dir", required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hotpot-url", default="http://127.0.0.1:8000")
    p.add_argument("--wiki-url", default="http://127.0.0.1:8001")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    train, val = build_lists(load(args.hotpot_dir), load(args.wiki_dir), load(args.wiki_test_dir), args.seed)
    urls = {"hotpotqa": args.hotpot_url, "2wiki": args.wiki_url}
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame([to_row(q, args.cap, i, urls) for i, q in enumerate(train)]).to_parquet(
        os.path.join(args.out_dir, "train.parquet"))
    pd.DataFrame([to_row(q, args.cap, len(train) + i, urls) for i, q in enumerate(val)]).to_parquet(
        os.path.join(args.out_dir, "val.parquet"))
    print(f"{len(train)} train + {len(val)} val rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
