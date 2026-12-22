"""BM25 index over the corpus sentences.

    python index/bm25_index.py --corpus-dir <dir>
"""
import argparse
import json
import os


def get_stemmer():
    try:
        import Stemmer
        return Stemmer.Stemmer("english")
    except ImportError:
        return None


def load_sentences(corpus_dir):
    with open(os.path.join(corpus_dir, "sentences.jsonl")) as f:
        sentences = [json.loads(line) for line in f]
    assert all(r["sentence_id"] == i for i, r in enumerate(sentences))
    return sentences


def build(corpus_dir):
    import bm25s
    sentences = load_sentences(corpus_dir)
    stemmer = get_stemmer()
    tokens = bm25s.tokenize([r["text"] for r in sentences], stopwords="en", stemmer=stemmer,
                            show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    retriever.save(os.path.join(corpus_dir, "bm25"))


class Bm25Searcher:
    def __init__(self, corpus_dir):
        import bm25s
        self.retriever = bm25s.BM25.load(os.path.join(corpus_dir, "bm25"), mmap=False)
        self.stemmer = get_stemmer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    build(parser.parse_args().corpus_dir)
