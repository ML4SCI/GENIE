"""Download a pT-windowed slice of the ATLAS Top Tagging Open Data Set (CERN record 80030).

Each shard (~100k jets, ~97 MB gzipped) is downloaded, filtered to jets with
pT_lo < jet pT < pT_hi (GeV), saved compactly to downloads/atlas/<split>_<pt-window>/,
and the raw shard is deleted. Stops once --target jets per class are collected.

Example:
  python fetch_atlas.py --split train --pt 1100 1350 --target 60000
  python fetch_atlas.py --split test  --pt 1100 1350 --target 15000
"""
import argparse
import gzip
import os
import shutil
import subprocess

import h5py
import numpy as np

BASE = "https://opendata.cern.ch/eos/opendata/atlas/datascience/CERN-EP-2024-159"
p = argparse.ArgumentParser()
p.add_argument("--split", choices=["train", "test"], required=True)
p.add_argument("--pt", type=float, nargs=2, default=[1100, 1350], help="jet pT window in GeV")
p.add_argument("--target", type=int, required=True, help="jets PER CLASS to collect")
p.add_argument("--out", default="downloads/atlas")
a = p.parse_args()

lo, hi = a.pt
d = os.path.join(a.out, f"{a.split}_pt{int(lo)}-{int(hi)}")
os.makedirs(d, exist_ok=True)
KEYS = ["fjet_clus_pt", "fjet_clus_eta", "fjet_clus_phi", "fjet_clus_E",
        "fjet_pt", "fjet_eta", "fjet_phi", "fjet_m", "labels", "training_weights"]

counts = np.zeros(2, int)
for i in range(1000):
    out = os.path.join(d, f"{a.split}_{i:03d}.h5")
    if os.path.exists(out):  # resume
        with h5py.File(out) as f:
            counts += np.bincount(f["labels"][:], minlength=2)
    else:
        raw = os.path.join(a.out, f"_tmp_{a.split}_{i:03d}.h5")
        gz = raw + ".gz"
        url = f"{BASE}/{a.split}_nominal_{i:03d}.h5.gz"
        # curl resumes (-C -) and retries on dropped connections; gzip -t verifies integrity
        for attempt in range(10):
            rc = subprocess.run(["curl", "-sSfL", "--retry", "10", "--retry-all-errors",
                                 "-C", "-", "-o", gz, url]).returncode
            if rc == 22:  # HTTP error (e.g. 404: no more shards)
                break
            if rc == 0 and subprocess.run(["gzip", "-t", gz]).returncode == 0:
                break
            print(f"shard {i}: download attempt {attempt} failed (rc={rc}), retrying", flush=True)
        else:
            raise RuntimeError(f"could not download {url}")
        if rc == 22:
            print(f"shard {i}: not found; stopping"); break
        with gzip.open(gz) as g, open(raw, "wb") as w:
            shutil.copyfileobj(g, w, 1 << 22)
        os.remove(gz)
        part = out + ".part"
        with h5py.File(raw) as f:
            pt = f["fjet_pt"][:] / 1e3
            m = (pt > lo) & (pt < hi)
            c = f["fjet_clus_pt"][:][m]
            nmax = int((c > 0).sum(1).max())
            with h5py.File(part, "w") as o:
                for k in [k for k in KEYS if k in f]:
                    v = f[k][:][m]
                    o.create_dataset(k, data=v[:, :nmax] if v.ndim == 2 else v, compression="gzip")
                o.attrs["pt_window_gev"] = (lo, hi)
                o.attrs["source_shard"] = f"{a.split}_nominal_{i:03d}"
                counts += np.bincount(f["labels"][:][m], minlength=2)
        os.replace(part, out)  # atomic: a crash never leaves a half-written shard
        os.remove(raw)
    print(f"{a.split} shard {i}: bkg={counts[0]} sig={counts[1]}", flush=True)
    if counts.min() >= a.target:
        break
print("done", d, counts)
