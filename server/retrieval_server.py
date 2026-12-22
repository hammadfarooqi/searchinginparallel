"""The three tools over HTTP, batched: semantic_search, keyword_search, read_chunk.

    python server/retrieval_server.py --corpus-dir <dir> --port 8000 --dense-device cuda
"""
import argparse
import json
import os
import threading

import bm25s
import numpy as np

from index.bm25_index import Bm25Searcher, load_sentences
from index.dense_index import DenseSearcher
from server.formatting import format_error, format_keyword_hit, format_read_chunk, format_semantic_hit, join_hits

TOP_K = 5


class Retrieval:
    def __init__(self, corpus_dir, dense_device=None, dense_dtype=None):
        self.corpus_dir = corpus_dir
        self.sentences = load_sentences(corpus_dir)
        self.chunks = {}
        with open(os.path.join(corpus_dir, "chunks.jsonl")) as f:
            for line in f:
                chunk = json.loads(line)
                self.chunks[chunk["chunk_id"]] = chunk
        self.bm25 = Bm25Searcher(corpus_dir)
        self.dense = DenseSearcher(corpus_dir, device=dense_device, dtype=dense_dtype)
        self._dense_lock = threading.Lock()

    def _tokens(self, text):
        return set(bm25s.tokenize([text], stopwords="en", stemmer=self.bm25.stemmer,
                                  return_ids=False, show_progress=False)[0])

    def _sentences_matching(self, chunk, query_tokens, ranked_ids):
        """Every sentence in the chunk that contains a query term, in BM25 rank order."""
        rank_of = {self.sentences[i]["position"]: r for r, i in enumerate(ranked_ids)}
        matched = [(position, text) for position, text in enumerate(chunk["sentences"])
                   if self._tokens(text) & query_tokens]
        if matched:
            matched.sort(key=lambda pair: (rank_of.get(pair[0], 10**6), pair[0]))
            return [text for _, text in matched]
        return [self.sentences[i]["text"] for i in ranked_ids]

    def _group(self, rows, scores, q):
        by_chunk, order = {}, []
        for rank in range(rows.shape[1]):
            sentence_id = int(rows[q, rank])
            chunk_id = self.sentences[sentence_id]["chunk_id"]
            if chunk_id not in by_chunk:
                by_chunk[chunk_id] = {"score": float(scores[q, rank]), "sentence_ids": []}
                order.append(chunk_id)
            by_chunk[chunk_id]["sentence_ids"].append(sentence_id)
        return by_chunk, order

    def semantic_search(self, queries, k=TOP_K):
        with self._dense_lock:
            vectors = self.dense.model.encode(queries, normalize_embeddings=True, convert_to_numpy=True,
                                              show_progress_bar=False).astype(np.float32)
            scores, rows = self.dense.search_vectors(vectors, k)
        results = []
        for q in range(len(queries)):
            by_chunk, order = self._group(rows, scores, q)
            blocks, hits = [], []
            for chunk_id in order:
                chunk, entry = self.chunks[chunk_id], by_chunk[chunk_id]
                positions = sorted(self.sentences[i]["position"] for i in entry["sentence_ids"])
                blocks.append(format_semantic_hit(chunk_id, chunk["title"], entry["score"],
                                                  [chunk["sentences"][p] for p in positions]))
                hits.append({"chunk_id": chunk_id, "title": chunk["title"], "score": entry["score"]})
            results.append({"text": join_hits(blocks), "hits": hits})
        return results

    def keyword_search(self, queries, k=TOP_K):
        tokens = bm25s.tokenize(queries, stopwords="en", stemmer=self.bm25.stemmer, show_progress=False)
        rows, scores = self.bm25.retriever.retrieve(tokens, k=k, show_progress=False)
        results = []
        for q, query in enumerate(queries):
            query_tokens = self._tokens(query)
            by_chunk, order = self._group(rows, scores, q)
            blocks, hits = [], []
            for chunk_id in order:
                chunk, entry = self.chunks[chunk_id], by_chunk[chunk_id]
                texts = self._sentences_matching(chunk, query_tokens, entry["sentence_ids"])
                blocks.append(format_keyword_hit(chunk_id, chunk["title"], chunk["n_sentences"], texts))
                hits.append({"chunk_id": chunk_id, "title": chunk["title"], "score": entry["score"]})
            results.append({"text": join_hits(blocks), "hits": hits})
        return results

    def read_chunk(self, chunk_ids):
        results = []
        for raw in chunk_ids:
            try:
                chunk_id = int(raw)
            except (TypeError, ValueError):
                results.append({"text": format_error(f"'{raw}' is not a chunk id. Give a number."), "hits": []})
                continue
            chunk = self.chunks.get(chunk_id)
            if chunk is None:
                results.append({"text": format_error(
                    f"Chunk ID {chunk_id} does not exist. Valid ids run from 0 to "
                    f"{len(self.chunks) - 1}. Search first, then read a chunk id from the results."),
                    "hits": []})
                continue
            results.append({"text": format_read_chunk(chunk_id, chunk["title"], chunk["text"]),
                            "hits": [{"chunk_id": chunk_id, "title": chunk["title"], "score": None}]})
        return results


def build_app(retrieval):
    from fastapi import FastAPI
    from pydantic import BaseModel

    class SearchRequest(BaseModel):
        queries: list[str]
        k: int = TOP_K

    class ReadRequest(BaseModel):
        chunk_ids: list[int]

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "n_chunks": len(retrieval.chunks),
                "n_sentences": len(retrieval.sentences), "corpus_dir": retrieval.corpus_dir}

    @app.post("/semantic_search")
    def semantic(request: SearchRequest):
        return {"results": retrieval.semantic_search(request.queries, request.k)}

    @app.post("/keyword_search")
    def keyword(request: SearchRequest):
        return {"results": retrieval.keyword_search(request.queries, request.k)}

    @app.post("/read_chunk")
    def read(request: ReadRequest):
        return {"results": retrieval.read_chunk(request.chunk_ids)}

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dense-device", default=None)
    parser.add_argument("--dense-dtype", default=None, choices=["float16"])
    args = parser.parse_args()
    retrieval = Retrieval(args.corpus_dir, dense_device=args.dense_device, dense_dtype=args.dense_dtype)
    uvicorn.run(build_app(retrieval), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
