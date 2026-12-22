"""Dense index over the corpus sentences: Qwen3-Embedding-0.6B, no query instruction, L2-normalized.

    python index/dense_index.py --corpus-dir <dir>
"""
import argparse
import os

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
BATCH_SIZE = int(os.environ.get("DENSE_BATCH", 256))


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, device=device,
                               model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})


def build(corpus_dir):
    import faiss
    import numpy as np
    from index.bm25_index import load_sentences
    texts = [r["text"] for r in load_sentences(corpus_dir)]
    vectors = load_model().encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    out_dir = os.path.join(corpus_dir, "dense")
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, "sentences.faiss"))


class DenseSearcher:
    """Exact inner-product search, with FAISS on the CPU or as a matrix multiply on a GPU."""

    def __init__(self, corpus_dir, device=None, dtype=None):
        import faiss
        self.index = faiss.read_index(os.path.join(corpus_dir, "dense", "sentences.faiss"))
        self.model = load_model()
        self.vectors = None
        if device:
            import torch
            torch.backends.cuda.matmul.allow_tf32 = False
            self.vectors = torch.from_numpy(self.index.reconstruct_n(0, self.index.ntotal)).to(device)
            if dtype == "float16":
                self.vectors = self.vectors.half()
            torch.cuda.empty_cache()

    def search_vectors(self, vectors, k):
        if self.vectors is None:
            return self.index.search(vectors, k)
        import torch
        with torch.no_grad():
            q = torch.from_numpy(vectors).to(self.vectors.device, dtype=self.vectors.dtype)
            scores, rows = torch.topk(q @ self.vectors.T, k, dim=1)
            out = scores.cpu().numpy(), rows.cpu().numpy()
            del q, scores, rows
        torch.cuda.empty_cache()
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    build(parser.parse_args().corpus_dir)
