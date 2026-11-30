"""Reading jets, building the compact on-disk dataset, and batching.

On-disk format (one .npz per split), CSR-style so jets of any size fit:
    x0 [sum N, 7]  x0_ptr [J+1]          node (particle) features
    edges [sum E, 2] (local ids)  x1 [sum E, 4]  x1_ptr [J+1]
    faces [sum F, 3] (local ids)  x2 [sum F, 4]  x2_ptr [J+1]
    jet [J, 5]   y [J]  (1 = top / signal, 0 = QCD / background)
    jet_id [J]   global index of the jet in the source parquet files
"""
import glob
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from .complex import (EDGE_FEATURES, FACE_FEATURES, boundary_indices,
                      edge_features, face_features, prune_complex, rips_complex)
from .kinematics import JET_FEATURES, NODE_FEATURES, jet_kinematics


# ----------------------------------------------------------------- reading
def natural_sorted(paths):
    key = lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]
    return sorted(paths, key=key)


def iter_parquet_jets(parquet_dir, max_jets=None):
    """Yield (jet_id, px, py, pz, E, label) from the converted parquet files.

    Files store flat per-particle arrays; `jet_nparticles` gives the split.
    Columns x, y, z, t are px, py, pz, E (see preprocess_dask._extract_coords).
    """
    import awkward as ak
    files = natural_sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files in {parquet_dir}")
    jet_id = 0
    for f in files:
        a = ak.from_parquet(f)
        n = np.asarray(a["jet_nparticles"])
        px, py, pz, e = (np.asarray(a[c]) for c in ("x", "y", "z", "t"))
        labels = np.asarray(a["label"])[:, 0]  # column 0 = is_signal_new
        assert n.sum() == len(px), f"{f}: particle count mismatch"
        off = np.concatenate([[0], np.cumsum(n)])
        for k in range(len(n)):
            s = slice(off[k], off[k + 1])
            yield jet_id, px[s], py[s], pz[s], e[s], int(labels[k])
            jet_id += 1
            if max_jets is not None and jet_id >= max_jets:
                return


def iter_atlas_jets(h5_dir, per_class, skip_per_class=0):
    """Yield (jet_id, px, py, pz, E, label, weight) from fetch_atlas.py shards (ATLAS open data).

    Constituents are calorimeter clusters given as (pt, eta, phi, E) in MeV; they are
    converted to GeV Cartesian momenta. Classes are balanced: the first `skip_per_class`
    jets of each class are skipped (used for disjoint train/val), then up to `per_class`
    of each class are yielded. jet_id = row index over the concatenated shards.
    Weight = ATLAS `training_weights` (1.0 where absent, e.g. test shards).
    """
    import h5py
    files = natural_sorted(glob.glob(os.path.join(h5_dir, "*.h5")))
    if not files:
        raise FileNotFoundError(f"no .h5 shards in {h5_dir}")
    seen, taken, row = np.zeros(2, int), np.zeros(2, int), 0
    for fn in files:
        with h5py.File(fn) as f:
            pt, en = f["fjet_clus_pt"][:] / 1e3, f["fjet_clus_E"][:] / 1e3  # MeV -> GeV
            eta, phi = f["fjet_clus_eta"][:], f["fjet_clus_phi"][:]  # dimensionless: no rescale
            pt, en, eta, phi = (v.astype(np.float64) for v in (pt, en, eta, phi))
            y = f["labels"][:].astype(int)
            w = f["training_weights"][:] if "training_weights" in f else np.ones(len(y), np.float32)
        for k in range(len(y)):
            c = y[k]
            seen[c] += 1
            if seen[c] > skip_per_class and taken[c] < per_class:
                m = pt[k] > 0  # zero-padded slots
                p, h, ph = pt[k][m], eta[k][m], phi[k][m]
                yield row, p * np.cos(ph), p * np.sin(ph), p * np.sinh(h), en[k][m], int(c), float(w[k])
                taken[c] += 1
            row += 1
            if taken.min() >= per_class:
                return
    if taken.min() < per_class:
        print(f"WARNING: {h5_dir}: only {taken.tolist()} jets per class available (wanted {per_class})")


# ---------------------------------------------------------------- per jet
def process_jet(px, py, pz, e, radius, max_constituents, prune_delta=None):
    """Physics features + Rips complex for one jet. Never raises for small N.

    prune_delta: if set, persistence-based pruning (complex.prune_complex) with the
    filtration value f = -log(pT share), in units of ln(pT ratio). All particles stay
    as nodes; only edges/triangles touching particles softer than the cut are dropped.
    """
    order = np.argsort(-np.hypot(px, py), kind="stable")[:max_constituents]
    px, py, pz, e = px[order], py[order], pz[order], e[order]
    node, jet, deta, dphi, pt, p4 = jet_kinematics(px, py, pz, e)
    edges, faces = rips_complex(deta, dphi, radius)
    if prune_delta is not None and len(node):
        edges, faces, _ = prune_complex(-node[:, NODE_FEATURES.index("log_pt_rel")], edges, faces, prune_delta)
    return dict(
        x0=node, jet=jet, edges=edges, faces=faces,
        x1=edge_features(edges, deta, dphi, pt, p4),
        x2=face_features(faces, deta, dphi, pt, p4),
    )


def build_split(parquet_dir, out_path, radius=0.2, max_constituents=64,
                max_jets=None, log_every=2000, jets=None, prune_delta=None):
    """`jets`: optional iterator of (jet_id, px, py, pz, E, label[, weight]); default reads parquet_dir."""
    cols = {k: [] for k in ("x0", "edges", "x1", "faces", "x2", "jet")}
    n0, n1, n2, ys, ids, ws = [0], [0], [0], [], [], []
    src = jets if jets is not None else iter_parquet_jets(parquet_dir, max_jets)
    for jid, px, py, pz, e, y, *w in src:
        ws.append(w[0] if w else 1.0)
        r = process_jet(px, py, pz, e, radius, max_constituents, prune_delta)
        for k in cols:
            cols[k].append(r[k])
        n0.append(len(r["x0"])); n1.append(len(r["x1"])); n2.append(len(r["x2"]))
        ys.append(y); ids.append(jid)
        if log_every and len(ys) % log_every == 0:
            print(f"  {out_path}: {len(ys)} jets", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["jet"] = np.stack(cols["jet"])
    out["x0_ptr"], out["x1_ptr"], out["x2_ptr"] = (np.cumsum(n) for n in (n0, n1, n2))
    out["y"] = np.asarray(ys, np.int64)
    out["jet_id"] = np.asarray(ids, np.int64)
    out["w"] = np.asarray(ws, np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **out)
    meta = dict(radius=radius, max_constituents=max_constituents, prune_delta=prune_delta, n_jets=len(ys),
                node_features=NODE_FEATURES, edge_features=EDGE_FEATURES,
                face_features=FACE_FEATURES, jet_features=JET_FEATURES,
                mean_nodes=float(np.mean(np.diff(out["x0_ptr"]))),
                mean_edges=float(np.mean(np.diff(out["x1_ptr"]))),
                mean_faces=float(np.mean(np.diff(out["x2_ptr"]))),
                signal_fraction=float(np.mean(ys)))
    with open(out_path.replace(".npz", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


# ------------------------------------------------------------ standardise
def compute_stats(arrays):
    """Mean/std per feature for each rank, from the TRAINING split only."""
    st = {}
    for k in ("x0", "x1", "x2", "jet"):
        a = arrays[k].astype(np.float64)
        st[k] = (a.mean(0).astype(np.float32) if len(a) else None,
                 (a.std(0) + 1e-6).astype(np.float32) if len(a) else None)
    return st


# ---------------------------------------------------------------- dataset
class SimplicialJetDataset(torch.utils.data.Dataset):
    """feature_mode: 'physics' (real features) or 'random' (ablation: fixed noise
    of the same shape, i.e. the old pipeline's inputs; jet features zeroed)."""

    def __init__(self, path_or_arrays, stats=None, feature_mode="physics", indices=None):
        a = (dict(np.load(path_or_arrays)) if isinstance(path_or_arrays, str)
             else dict(path_or_arrays))
        self.a = a
        self.stats = stats
        self.feature_mode = feature_mode
        self.idx = np.arange(len(a["y"])) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.idx)

    def _norm(self, key, x):
        if self.stats is None or self.stats[key][0] is None:
            return x
        m, s = self.stats[key]
        return (x - m) / s

    def __getitem__(self, i):
        j = self.idx[i]
        a = self.a
        s0 = slice(a["x0_ptr"][j], a["x0_ptr"][j + 1])
        s1 = slice(a["x1_ptr"][j], a["x1_ptr"][j + 1])
        s2 = slice(a["x2_ptr"][j], a["x2_ptr"][j + 1])
        item = dict(x0=a["x0"][s0], x1=a["x1"][s1], x2=a["x2"][s2],
                    edges=a["edges"][s1], faces=a["faces"][s2],
                    jet=a["jet"][j], y=int(a["y"][j]), jet_id=int(a["jet_id"][j]),
                    w=float(a["w"][j]) if "w" in a else 1.0)  # per-jet loss weight (ATLAS)
        if self.feature_mode == "random":
            rng = np.random.default_rng(item["jet_id"])
            for k in ("x0", "x1", "x2"):
                item[k] = rng.random(item[k].shape, dtype=np.float32)
            item["jet"] = np.zeros_like(item["jet"])
        else:
            for k in ("x0", "x1", "x2", "jet"):
                item[k] = self._norm(k, item[k]).astype(np.float32)
        return item


# ------------------------------------------------------------------ batch
class HodgeOperator:
    """Normalised Hodge Laplacian  L~ = diag(s) L - I,  applied in FACTORED form.

    L_k = B_k^T B_k + B_{k+1} B_{k+1}^T is never materialised: for triangles
    B2^T B2 has ~O(F * faces-per-edge) non-zeros (millions per batch), while
    the boundary maps have exactly 2 (B1) or 3 (B2) entries per column.
    `s` is 2/b per row, b a per-jet Gershgorin bound >= lambda_max(L), so
    spectrum(L~) is in [-1, 1] as Chebyshev filters require.
    """

    def __init__(self, down, up, scale, n):
        self.down, self.up, self.scale, self.n = down, up, scale, n  # down = B_k, up = B_{k+1}

    @property
    def shape(self):
        return (self.n, self.n)

    def to(self, device):
        mv = lambda t: None if t is None else t.to(device)
        return HodgeOperator(mv(self.down), mv(self.up), self.scale.to(device), self.n)

    def matmul(self, x):
        y = torch.zeros_like(x)
        if self.down is not None and self.down.shape[0] > 0 and self.n > 0:
            y = y + torch.sparse.mm(self.down.t(), torch.sparse.mm(self.down, x))
        if self.up is not None and self.up.shape[1] > 0 and self.n > 0:
            y = y + torch.sparse.mm(self.up, torch.sparse.mm(self.up.t(), x))
        return self.scale.unsqueeze(1) * y - x

    __matmul__ = matmul

    def dense(self):
        return self.matmul(torch.eye(self.n))


@dataclass
class Batch:
    x0: torch.Tensor; x1: torch.Tensor; x2: torch.Tensor
    L0: HodgeOperator; L1: HodgeOperator; L2: HodgeOperator   # normalised Hodge Laplacians
    B1: torch.Tensor; B2: torch.Tensor                        # boundary maps (Phase 2 uses them)
    batch0: torch.Tensor; batch1: torch.Tensor; batch2: torch.Tensor
    jet: torch.Tensor; y: torch.Tensor; jet_id: torch.Tensor
    num_jets: int
    # separate lower/upper edge Laplacians (Phase 2). For nodes L0 is purely
    # "upper" (B1 B1^T) and for triangles L2 is purely "lower" (B2^T B2).
    L1_down: HodgeOperator = None
    L1_up: HodgeOperator = None
    w: torch.Tensor = None  # per-jet loss weights (1 for datasets without weights)

    def to(self, device):
        kw = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in self.__dict__.items()}
        return Batch(**kw)


def _to_torch_sparse(m):
    m = m.tocoo()
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data.astype(np.float32)),
                                   m.shape).coalesce()


def gershgorin_scale(down, up, batch_vec, num_jets):
    """Per-row 2/b where b = per-jet max row-sum of |B^T||B| + |B'||B'^T| >= lambda_max."""
    n = len(batch_vec)
    rowsum = np.zeros(n)
    if down is not None and down.shape[0]:
        a = abs(down); rowsum += a.T @ (a @ np.ones(n))
    if up is not None and up.shape[1]:
        a = abs(up); rowsum += a @ (a.T @ np.ones(n))
    b = np.zeros(num_jets)
    np.maximum.at(b, batch_vec, rowsum)
    b[b == 0] = 1.0
    return torch.from_numpy((2.0 / b[batch_vec]).astype(np.float32))


def collate(items):
    """Stack jets into one block-diagonal complex (like PyG graph batching)."""
    J = len(items)
    n0 = np.array([len(it["x0"]) for it in items])
    n1 = np.array([len(it["x1"]) for it in items])
    n2 = np.array([len(it["x2"]) for it in items])
    o0, o1, o2 = (np.concatenate([[0], np.cumsum(n)]) for n in (n0, n1, n2))
    N, E, F = n0.sum(), n1.sum(), n2.sum()

    edges = np.concatenate([it["edges"] + o0[k] for k, it in enumerate(items)]).reshape(-1, 2)
    b1r = np.concatenate([edges[:, 0], edges[:, 1]])
    b1c = np.tile(np.arange(E), 2)
    b1v = np.concatenate([-np.ones(E), np.ones(E)])
    B1 = sp.csr_matrix((b1v, (b1r, b1c)), shape=(N, E))

    rows, cols, vals = [], [], []
    for k, it in enumerate(items):
        if len(it["faces"]):
            _, (r, c, v) = boundary_indices(it["edges"], it["faces"], n0[k])
            rows.append(r + o1[k]); cols.append(c + o2[k]); vals.append(v)
    B2 = (sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(E, F)) if rows else sp.csr_matrix((E, F)))

    bv0, bv1, bv2 = (np.repeat(np.arange(J), n) for n in (n0, n1, n2))
    tB1, tB2 = _to_torch_sparse(B1), _to_torch_sparse(B2)
    L0 = HodgeOperator(None, tB1, gershgorin_scale(None, B1, bv0, J), N)
    L1 = HodgeOperator(tB1, tB2, gershgorin_scale(B1, B2, bv1, J), E)
    L2 = HodgeOperator(tB2, None, gershgorin_scale(B2, None, bv2, J), F)

    cat = lambda k, d: torch.from_numpy(
        np.concatenate([it[k] for it in items]).reshape(-1, d).astype(np.float32))
    d0, d1, d2 = items[0]["x0"].shape[1], len(EDGE_FEATURES), len(FACE_FEATURES)
    return Batch(
        x0=cat("x0", d0), x1=cat("x1", d1), x2=cat("x2", d2),
        L0=L0, L1=L1, L2=L2, B1=tB1, B2=tB2,
        batch0=torch.from_numpy(bv0), batch1=torch.from_numpy(bv1), batch2=torch.from_numpy(bv2),
        jet=torch.from_numpy(np.stack([it["jet"] for it in items]).astype(np.float32)),
        y=torch.tensor([it["y"] for it in items], dtype=torch.float32),
        jet_id=torch.tensor([it["jet_id"] for it in items]),
        w=torch.tensor([it.get("w", 1.0) for it in items], dtype=torch.float32),
        num_jets=J,
        L1_down=HodgeOperator(tB1, None, gershgorin_scale(B1, None, bv1, J), E),
        L1_up=HodgeOperator(None, tB2, gershgorin_scale(None, B2, bv1, J), E),
    )
