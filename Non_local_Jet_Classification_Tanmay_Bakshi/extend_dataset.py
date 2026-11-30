"""Append more jets from the original .h5 files to downloads/converted/<split>/.

Existing parquet files are never touched. New files continue the numbering
(e.g. train_file_100.parquet ...), so jet_ids of already-converted jets stay
the same. Before writing, the h5 rows [0, n) are checked against the existing
parquet files to make sure we resume at the right row (no overlap, no gap).

Example:
  python extend_dataset.py --split train --h5 downloads/raw/train.h5 --total 300000 --rows-per-file 1000
"""
import argparse
import glob
import os
import re

import awkward as ak
import numpy as np
import pandas as pd

from preprocess_dask import _extract_coords

p = argparse.ArgumentParser()
p.add_argument("--split", required=True)
p.add_argument("--h5", required=True)
p.add_argument("--total", type=int, required=True, help="target total number of jets in the split")
p.add_argument("--rows-per-file", type=int, default=1000)
p.add_argument("--root", default="downloads/converted")
a = p.parse_args()

d = os.path.join(a.root, a.split)
files = glob.glob(os.path.join(d, f"{a.split}_file_*.parquet"))
idx = sorted(int(re.search(r"_(\d+)\.parquet$", f).group(1)) for f in files)
assert idx == list(range(len(idx))), "existing file numbering has gaps"
have = sum(len(ak.from_parquet(f, columns=["jet_nparticles"])["jet_nparticles"]) for f in files)
print(f"{a.split}: {len(files)} files, {have} jets already converted")

# consistency check: last existing jet must equal h5 row have-1
last = ak.from_parquet(os.path.join(d, f"{a.split}_file_{idx[-1]}.parquet"))
n_last = int(np.asarray(last["jet_nparticles"])[-1])
e_last = np.asarray(last["t"])[-n_last:]
row = pd.read_hdf(a.h5, key="table", start=have - 1, stop=have)
e_h5 = row[[f"E_{i}" for i in range(200)]].values[0]
np.testing.assert_allclose(e_h5[e_h5 > 0], e_last, rtol=1e-6)
print(f"check ok: h5 row {have - 1} == last converted jet")

file_no = len(files)
for start in range(have, a.total, a.rows_per_file):
    stop = min(start + a.rows_per_file, a.total)
    df = pd.read_hdf(a.h5, key="table", start=start, stop=stop)
    if len(df) == 0:
        print("h5 exhausted"); break
    v = _extract_coords(df, start=0, stop=len(df))
    out = os.path.join(d, f"{a.split}_file_{file_no}.parquet")
    ak.to_parquet(v, out, compression=None)
    file_no += 1
    if file_no % 20 == 0:
        print(f"  wrote {out} (jets up to {stop})", flush=True)
print(f"{a.split}: now {file_no} files")
