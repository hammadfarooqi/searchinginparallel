#!/bin/bash
# Build every corpus and its two indexes. Run with the retrieval env active, on a machine with a GPU.
#   DATA=<corpus root> bash corpus/build_all.sh
set -euo pipefail
DATA=${DATA:?set DATA to the corpus root}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$CODE:${PYTHONPATH:-}
cd "$CODE"
python -c "import nltk; nltk.download('punkt_tab', quiet=True)"
for spec in hotpotqa:train 2wiki:train hotpotqa:validation 2wiki:validation musique:validation; do
    d=${spec%%:*}; s=${spec##*:}; C=$DATA/$d/$s
    [ -f "$C/stats.json" ] || python corpus/build_corpus.py --dataset $d --split $s --out-dir "$C"
    [ -d "$C/bm25" ] || python index/bm25_index.py --corpus-dir "$C"
    b=256; [ $s = validation ] && [ $d != hotpotqa ] && b=32
    [ -f "$C/dense/sentences.faiss" ] || DENSE_BATCH=$b python index/dense_index.py --corpus-dir "$C"
done
