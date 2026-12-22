"""Build a retrieval corpus from a dataset split: every paragraph of every question, deduplicated
by (title, text), split into sentences.

Writes chunks.jsonl, sentences.jsonl, questions.jsonl and stats.json into --out-dir.

    python corpus/build_corpus.py --dataset hotpotqa --split train --out-dir <dir>
"""
import argparse
import json
import os
from collections import Counter

DATASETS = {
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", None),
    "2wiki": ("framolfese/2WikiMultihopQA", None, "fe713bfbd1afbca1a65246741a75890405d56a3a"),
    "musique": ("dgslibisey/MuSiQue", None, "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"),
}
EXPECTED = {
    ("hotpotqa", "validation"): (7_405, 66_635),
    ("hotpotqa", "train"): (90_447, None),
    ("2wiki", "validation"): (12_576, 56_687),
    ("2wiki", "train"): (167_454, 397_053),
    ("musique", "validation"): (2_417, 21_100),
}


def context_questions(rows, join):
    for row in rows:
        titles, sentence_lists = row["context"]["title"], row["context"]["sentences"]
        yield {"qid": row["id"], "question": row["question"], "answer": row["answer"], "type": row["type"],
               "paragraphs": [(t, join(s), list(s)) for t, s in zip(titles, sentence_lists)],
               "gold_titles": sorted(set(row["supporting_facts"]["title"]))}


def musique_questions(rows):
    from nltk.tokenize import sent_tokenize
    for row in rows:
        paragraphs = [(p["title"], p["paragraph_text"], sent_tokenize(p["paragraph_text"]))
                      for p in row["paragraphs"]]
        aliases = list(row["answer_aliases"] or [])
        yield {"qid": row["id"], "question": row["question"],
               "answer": [row["answer"]] + [a for a in aliases if a != row["answer"]],
               "type": row["id"].split("__")[0], "paragraphs": paragraphs,
               "gold_idx": [i for i, p in enumerate(row["paragraphs"]) if p["is_supporting"]]}


def records(dataset, rows):
    if dataset == "hotpotqa":
        return context_questions(rows, "".join)
    if dataset == "2wiki":
        return context_questions(rows, " ".join)
    return musique_questions(rows)


def build_records(recs):
    chunk_ids, chunks, questions = {}, [], []
    for rec in recs:
        local, title_to_chunk = [], {}
        for title, text, sentences in rec["paragraphs"]:
            chunk_id = chunk_ids.get((title, text))
            if chunk_id is None:
                chunk_id = chunk_ids[(title, text)] = len(chunks)
                chunks.append({"chunk_id": chunk_id, "title": title, "text": text,
                               "sentences": list(sentences), "n_sentences": len(sentences)})
            local.append(chunk_id)
            title_to_chunk[title] = chunk_id
        if "gold_idx" in rec:
            gold_chunk_ids = sorted(set(local[i] for i in rec["gold_idx"]))
            gold_titles = sorted(set(chunks[c]["title"] for c in gold_chunk_ids))
        else:
            gold_titles = rec["gold_titles"]
            gold_chunk_ids = [title_to_chunk[t] for t in gold_titles]
        questions.append({"qid": rec["qid"], "question": rec["question"], "answer": rec["answer"],
                          "type": rec["type"], "gold_titles": gold_titles, "gold_chunk_ids": gold_chunk_ids})
    return chunks, questions


def main():
    from datasets import load_dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--split", required=True, choices=["validation", "train"])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    repo, config, revision = DATASETS[args.dataset]
    data = load_dataset(repo, config, split=args.split, revision=revision)
    chunks, questions = build_records(records(args.dataset, data))
    n_q, n_c = EXPECTED[(args.dataset, args.split)]
    assert len(questions) == n_q, (len(questions), n_q)
    assert n_c is None or len(chunks) == n_c, (len(chunks), n_c)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "chunks.jsonl"), "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    with open(os.path.join(args.out_dir, "sentences.jsonl"), "w") as f:
        sentence_id = 0
        for chunk in chunks:
            for position, text in enumerate(chunk["sentences"]):
                f.write(json.dumps({"sentence_id": sentence_id, "chunk_id": chunk["chunk_id"],
                                    "title": chunk["title"], "position": position, "text": text}) + "\n")
                sentence_id += 1
    with open(os.path.join(args.out_dir, "questions.jsonl"), "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump({"dataset": args.dataset, "split": args.split, "n_questions": len(questions),
                   "n_chunks": len(chunks), "n_sentences": sentence_id,
                   "question_types": dict(Counter(q["type"] for q in questions))}, f, indent=2)


if __name__ == "__main__":
    main()
