"""Keep a 16-bit copy of the checkpoint with the best validation answer F1 in <run>/best.

The run keeps only its latest checkpoint, so this watches <run>/train.log beside the trainer and
exports each new best checkpoint with training/export_ckpt.sh.
    python training/best_export.py <run dir> --loop
    python training/best_export.py <run dir>
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VAL_RE = re.compile(r"val-aux/[^/:\s]+/R_A/mean@\d+:\s*(?:np\.\w+\()?([-0-9.eE]+)")


def parse_val(lines) -> dict:
    """{step: mean over datasets of validation R_A}"""
    out = {}
    for line in lines:
        st = re.search(r"step:(\d+)\b", line)
        found = VAL_RE.findall(line) if st else []
        if found:
            out[int(st.group(1))] = sum(map(float, found)) / len(found)
    return out


def run_once(run_dir: str) -> None:
    log = os.path.join(run_dir, "train.log")
    tracker = os.path.join(run_dir, "checkpoints", "latest_checkpointed_iteration.txt")
    if not (os.path.exists(log) and os.path.exists(tracker)):
        return
    val = parse_val(open(log, errors="replace"))
    latest = int(open(tracker).read().strip())
    saved = {int(re.search(r"global_step_(\d+)$", d).group(1))
             for d in glob.glob(os.path.join(run_dir, "checkpoints", "global_step_*"))
             if glob.glob(os.path.join(d, "actor", "model_world_size_*_rank_*.pt"))}
    ok = [s for s in val if 0 < s <= latest and s in saved]
    if not ok:
        return
    step = max(ok, key=lambda x: (val[x], -x))
    state_path = os.path.join(run_dir, "best", "best.json")
    best = json.load(open(state_path)) if os.path.exists(state_path) else None
    if best is not None and val[step] <= best["val"]:
        return
    tmp = os.path.join(run_dir, f"best_tmp_{step}")
    shutil.rmtree(tmp, ignore_errors=True)
    step_dir = os.path.join(run_dir, "checkpoints", f"global_step_{step}")
    r = subprocess.run(["bash", os.path.join(HERE, "export_ckpt.sh"), step_dir, tmp],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if r.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"best_export: step {step} export failed", flush=True)
        return
    with open(os.path.join(tmp, "best.json"), "w") as f:
        json.dump({"step": step, "val": val[step]}, f)
    shutil.rmtree(os.path.join(run_dir, "best"), ignore_errors=True)
    os.rename(tmp, os.path.join(run_dir, "best"))
    print(f"best_export: step {step} (validation R_A {val[step]:.4f})", flush=True)


def main():
    run_dir = sys.argv[1]
    loop = "--loop" in sys.argv
    stop = os.path.join(run_dir, "best_export.stop")
    while True:
        try:
            run_once(run_dir)
        except Exception as e:
            print(f"best_export: error {e!r}", flush=True)
        if not loop:
            return
        for _ in range(60):
            if os.path.exists(stop):
                return
            time.sleep(1)


if __name__ == "__main__":
    main()
