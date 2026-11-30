"""Phase 1: parquet jets -> compact simplicial dataset (.npz) per split.

Example:
  python preprocess_simplicial.py --splits train val --max-jets 20000 5000 \
      --radius 0.2 --max-constituents 64 --out data_simplicial/r0.2
"""
import argparse
import json
import os
import time

from simplicial_jets.data import build_split

p = argparse.ArgumentParser()
p.add_argument("--parquet-root", default="downloads/converted")
p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
p.add_argument("--max-jets", nargs="+", type=int, default=None,
               help="one limit per split (or omit for all jets)")
p.add_argument("--radius", type=float, default=0.2, help="Rips max edge length in (deta,dphi)")
p.add_argument("--max-constituents", type=int, default=64)
p.add_argument("--prune-delta", type=float, default=None,
               help="persistence pruning threshold in ln(pT ratio); omit for the full Rips complex")
p.add_argument("--out", default="data_simplicial/r0.2")
a = p.parse_args()

limits = a.max_jets or [None] * len(a.splits)
assert len(limits) == len(a.splits), "--max-jets needs one value per split"
for split, lim in zip(a.splits, limits):
    t = time.time()
    meta = build_split(os.path.join(a.parquet_root, split), os.path.join(a.out, f"{split}.npz"),
                       radius=a.radius, max_constituents=a.max_constituents, prune_delta=a.prune_delta, max_jets=lim)
    meta["seconds"] = round(time.time() - t, 1)
    print(split, json.dumps({k: v for k, v in meta.items() if "features" not in k}))
