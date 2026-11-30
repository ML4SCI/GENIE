"""ATLAS Top Tagging Open Data slice (from fetch_atlas.py) -> simplicial .npz, same format as Phase 1.

Classes are balanced per split. val is taken from the train shards, disjoint from train
(the first --train jets of each class go to train, the next --val to val).

Example:
  python preprocess_atlas.py --src downloads/atlas --window pt1100-1350 \
      --train 50000 --val 5000 --test 15000 --radius 0.2 --out data_atlas/pt1100-1350_r0.2
"""
import argparse
import json
import os
import time

from simplicial_jets.data import build_split, iter_atlas_jets

p = argparse.ArgumentParser()
p.add_argument("--src", default="downloads/atlas")
p.add_argument("--window", default="pt1100-1350")
p.add_argument("--train", type=int, default=50000, help="jets per class")
p.add_argument("--val", type=int, default=5000, help="jets per class")
p.add_argument("--test", type=int, default=15000, help="jets per class")
p.add_argument("--radius", type=float, default=0.2)
p.add_argument("--max-constituents", type=int, default=64)
p.add_argument("--prune-delta", type=float, default=None,
               help="persistence pruning threshold in ln(pT ratio); omit for the full Rips complex")
p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
p.add_argument("--out", default="data_atlas/pt1100-1350_r0.2")
a = p.parse_args()

tr_dir = os.path.join(a.src, f"train_{a.window}")
te_dir = os.path.join(a.src, f"test_{a.window}")
plan = {"train": (tr_dir, a.train, 0), "val": (tr_dir, a.val, a.train), "test": (te_dir, a.test, 0)}
for split in a.splits:
    d, n, skip = plan[split]
    t = time.time()
    meta = build_split(d, os.path.join(a.out, f"{split}.npz"), radius=a.radius,
                       max_constituents=a.max_constituents, prune_delta=a.prune_delta, jets=iter_atlas_jets(d, n, skip))
    meta.update(seconds=round(time.time() - t, 1), source=d, skip_per_class=skip,
                dataset="ATLAS Top Tagging Open Data (CERN record 80030), nominal")
    with open(os.path.join(a.out, f"{split}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(split, json.dumps({k: v for k, v in meta.items() if "features" not in k}))
