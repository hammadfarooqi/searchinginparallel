"""Evaluate a model served by vLLM on a test corpus. Needs vLLM and the retrieval server running.
Each finished attempt is appended to --out, so a rerun resumes.

    python eval/run_eval.py --corpus-dir <dir> --qids eval/qids/hotpotqa.txt --cap 3 --out <file.jsonl>
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent.run_agent import run_question
from eval.metrics import aggregate, score_record


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--qids", required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--vllm", default="http://127.0.0.1:8100")
    parser.add_argument("--retrieval", default="http://127.0.0.1:8000")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = json.loads(urllib.request.urlopen(f"{args.vllm}/v1/models", timeout=30).read())["data"][0]["id"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    with open(args.qids) as f:
        qids = [q.strip() for q in f if q.strip()]
    with open(os.path.join(args.corpus_dir, "questions.jsonl")) as f:
        by_qid = {q["qid"]: q for q in map(json.loads, f)}
    done = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                rec = json.loads(line)
                done[(rec["qid"], rec["sample"])] = rec
    todo = [(q, s) for q in qids for s in range(args.samples) if (q, s) not in done]

    def one(item, sample):
        rec = run_question(item, tokenizer, args.vllm, args.retrieval, model, args.temperature, args.cap)
        rec.update(sample=sample, type=item.get("type"), gold_chunk_ids=item["gold_chunk_ids"])
        rec["metrics"] = score_record(rec)
        return rec

    with open(args.out, "a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, by_qid[q], s) for q, s in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[(rec["qid"], rec["sample"])] = rec

    summary = aggregate([done[(q, s)]["metrics"] for q in qids for s in range(args.samples)])
    with open(os.path.splitext(args.out)[0] + "-summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_type"}, indent=2))


if __name__ == "__main__":
    main()
