"""Vietoris-Rips complex (up to triangles) in the (deta, dphi) plane + features.

Conventions (shared with scnn/build_matrices.py):
  * vertices are particle indices 0..N-1 (pT-ordered, leading first)
  * an edge is a sorted pair (i, j), i < j
  * a face (triangle) is a sorted triple (i, j, k), i < j < k
  * boundary signs: d(i,j) = +[j] - [i];  d(i,j,k) = +(j,k) - (i,k) + (i,j)
    so that B1 @ B2 == 0 exactly.
"""
import numpy as np

from .kinematics import EPS, invariant_mass_sq

EDGE_FEATURES = [
    "dr_ij",     # angular distance between the two particles
    "log_kt",    # log( min(pT_i, pT_j) * dR_ij ): "hardness" of the splitting
    "z",         # min(pT_i,pT_j) / (pT_i+pT_j): momentum sharing, in (0, 0.5]
    "log_m2",    # log invariant mass^2 of the pair
]

FACE_FEATURES = [
    "log_m2",       # log invariant mass^2 of the three particles
    "pt_frac",      # (pT_i+pT_j+pT_k) / pT_jet
    "area",         # area of the triangle in the (deta, dphi) plane
    "perimeter",    # perimeter of the triangle in the (deta, dphi) plane
]


def pairwise_dr(deta, dphi):
    """Angular distance matrix; dphi differences are wrapped around the circle."""
    de = deta[:, None] - deta[None, :]
    dp = (dphi[:, None] - dphi[None, :] + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(de, dp)


def rips_complex(deta, dphi, radius, max_dim=2):
    """Edges/triangles of the Rips complex with max edge length `radius`.

    Equivalent to gudhi.RipsComplex(max_edge_length=radius) truncated at
    `max_dim` (checked in tests), but pure numpy and fast for N <= ~100.
    """
    n = len(deta)
    if n < 2:
        return np.zeros((0, 2), np.int64), np.zeros((0, 3), np.int64)
    d = pairwise_dr(np.asarray(deta), np.asarray(dphi))
    adj = d <= radius
    np.fill_diagonal(adj, False)
    i, j = np.nonzero(np.triu(adj, 1))
    edges = np.stack([i, j], 1).astype(np.int64)
    if max_dim < 2 or len(edges) == 0:
        return edges, np.zeros((0, 3), np.int64)
    # triangle (i,j,k), i<j<k  <=> edge (i,j) and k>j adjacent to both
    common = adj[i] & adj[j]                      # [E, N]
    common &= np.arange(n)[None, :] > j[:, None]
    e_idx, k = np.nonzero(common)
    faces = np.stack([i[e_idx], j[e_idx], k], 1).astype(np.int64)
    return edges, faces


def h0_persistence(f, edges):
    """0-dim persistence of the lower-star filtration with vertex values `f`.

    A vertex enters at f[v]; an edge enters at max(f[u], f[v]). Components are
    merged with the elder rule (the one born at the lower f survives). Returns
    (birth, death) arrays, one bar per component; a component that never merges
    gets death = f.max() (the end of the filtration), so an isolated very soft
    particle has a short bar instead of an infinite one.
    """
    n = len(f)
    parent = np.arange(n)
    root_birth = np.asarray(f, float).copy()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    births, deaths = [], []
    lvl = np.maximum(f[edges[:, 0]], f[edges[:, 1]]) if len(edges) else np.zeros(0)
    for k in np.argsort(lvl, kind="stable"):
        a, b = find(edges[k, 0]), find(edges[k, 1])
        if a == b:
            continue
        young, old = (a, b) if root_birth[a] > root_birth[b] else (b, a)
        births.append(root_birth[young]); deaths.append(lvl[k])
        parent[young] = old
    end = float(np.max(f)) if n else 0.0
    for r in {find(v) for v in range(n)}:
        births.append(root_birth[r]); deaths.append(end)
    return np.asarray(births), np.asarray(deaths)


def persistence_cut(f, edges, delta):
    """Adaptive pruning level t*: the latest birth among H0 bars with persistence >= delta.

    The hardest component always counts (its bar spans the whole filtration).
    Keeping only vertices with f <= t* keeps every long-lived structure and drops
    the soft particles that only ever attach to it briefly.
    """
    b, d = h0_persistence(f, edges)
    keep = (d - b) >= delta
    keep[np.argmin(b)] = True
    return float(b[keep].max())


def prune_complex(f, edges, faces, delta):
    """Drop edges/faces with any vertex softer than the persistence cut. Vertices are kept."""
    t = persistence_cut(f, edges, delta)
    hard = f <= t
    e_ok = hard[edges].all(1) if len(edges) else np.zeros(0, bool)
    f_ok = hard[faces].all(1) if len(faces) else np.zeros(0, bool)
    return edges[e_ok], faces[f_ok], t


def edge_index_lookup(edges, n):
    """Dense [n, n] map from vertex pair -> edge id (-1 if absent)."""
    lut = -np.ones((n, n), np.int64)
    lut[edges[:, 0], edges[:, 1]] = np.arange(len(edges))
    return lut


def boundary_indices(edges, faces, n):
    """COO (row, col, val) for B1 [n x E] and B2 [E x F]."""
    E, F = len(edges), len(faces)
    b1_r = np.concatenate([edges[:, 0], edges[:, 1]])
    b1_c = np.concatenate([np.arange(E), np.arange(E)])
    b1_v = np.concatenate([-np.ones(E), np.ones(E)]).astype(np.float32)
    if F == 0:
        return (b1_r, b1_c, b1_v), (np.zeros(0, np.int64),) * 2 + (np.zeros(0, np.float32),)
    lut = edge_index_lookup(edges, n)
    i, j, k = faces.T
    b2_r = np.concatenate([lut[j, k], lut[i, k], lut[i, j]])
    b2_c = np.tile(np.arange(F), 3)
    b2_v = np.concatenate([np.ones(F), -np.ones(F), np.ones(F)]).astype(np.float32)
    assert (b2_r >= 0).all(), "face whose edge is missing: not a valid complex"
    return (b1_r, b1_c, b1_v), (b2_r, b2_c, b2_v)


def _sum_m2(p4, idx_cols):
    e = sum(p4[3][c] for c in idx_cols)
    px = sum(p4[0][c] for c in idx_cols)
    py = sum(p4[1][c] for c in idx_cols)
    pz = sum(p4[2][c] for c in idx_cols)
    return invariant_mass_sq(e, px, py, pz)


def edge_features(edges, deta, dphi, pt, p4):
    if len(edges) == 0:
        return np.zeros((0, len(EDGE_FEATURES)), np.float32)
    a, b = edges[:, 0], edges[:, 1]
    dr = pairwise_dr(deta, dphi)[a, b]
    ptmin = np.minimum(pt[a], pt[b])
    z = ptmin / np.maximum(pt[a] + pt[b], EPS)
    m2 = _sum_m2(p4, (a, b))
    return np.stack([
        dr,
        np.log(np.maximum(ptmin * dr, EPS)),
        z,
        np.log(np.maximum(m2, EPS)),
    ], 1).astype(np.float32)


def face_features(faces, deta, dphi, pt, p4):
    if len(faces) == 0:
        return np.zeros((0, len(FACE_FEATURES)), np.float32)
    i, j, k = faces.T
    d = pairwise_dr(deta, dphi)
    m2 = _sum_m2(p4, (i, j, k))
    # area with wrapped dphi relative to vertex i
    ux, uy = deta[j] - deta[i], (dphi[j] - dphi[i] + np.pi) % (2 * np.pi) - np.pi
    vx, vy = deta[k] - deta[i], (dphi[k] - dphi[i] + np.pi) % (2 * np.pi) - np.pi
    area = 0.5 * np.abs(ux * vy - uy * vx)
    return np.stack([
        np.log(np.maximum(m2, EPS)),
        (pt[i] + pt[j] + pt[k]) / pt.sum(),
        area,
        d[i, j] + d[j, k] + d[i, k],
    ], 1).astype(np.float32)
