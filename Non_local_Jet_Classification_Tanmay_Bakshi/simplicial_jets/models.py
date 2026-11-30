"""Models used by the Phase-0 sanity harness.

* JetLogReg   - logistic regression on 5 jet-level numbers (baseline 1)
* DeepSets    - per-particle MLP + pooling, no complex at all (baseline 2)
* SCNN        - corrected/vectorised version of the original scnn/model.py:
                Chebyshev filters on each rank's Hodge Laplacian (intra-rank only).
                Phase 2 replaces it with full inter-rank message passing.
All return ONE logit per jet (use BCEWithLogitsLoss).
"""
import torch
import torch.nn as nn


def scatter_mean(x, index, n):
    out = x.new_zeros(n, x.shape[1]).index_add_(0, index, x)
    cnt = x.new_zeros(n).index_add_(0, index, torch.ones_like(index, dtype=x.dtype))
    return out / cnt.clamp(min=1).unsqueeze(1)


def scatter_max(x, index, n):
    out = x.new_zeros(n, x.shape[1])  # empty ranks -> 0
    if len(index):
        out = out.scatter_reduce(0, index.unsqueeze(1).expand_as(x), x,
                                 reduce="amax", include_self=False)
    return out


def mlp(d_in, d_hidden, d_out, dropout=0.1):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(d_hidden, d_out))


class JetLogReg(nn.Module):
    def __init__(self, d_jet):
        super().__init__()
        self.lin = nn.Linear(d_jet, 1)

    def forward(self, b):
        return self.lin(b.jet).squeeze(-1)


class DeepSets(nn.Module):
    def __init__(self, d_node, d_jet, hidden=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_node, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.head = mlp(2 * hidden + d_jet, hidden, 1)

    def forward(self, b):
        h = self.phi(b.x0)
        g = torch.cat([scatter_mean(h, b.batch0, b.num_jets),
                       scatter_max(h, b.batch0, b.num_jets), b.jet], 1)
        return self.head(g).squeeze(-1)


class ChebConv(nn.Module):
    """y = sum_k T_k(L~) x W_k  (T_k Chebyshev polynomials), vectorised over batch."""

    def __init__(self, d_in, d_out, K=3):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(K * d_in, d_out)

    def forward(self, L, x):
        if x.shape[0] == 0:
            return x.new_zeros(0, self.lin.out_features)
        T = [x]
        if self.K > 1:
            T.append(L @ x)
        for _ in range(2, self.K):
            T.append(2 * (L @ T[-1]) - T[-2])
        return self.lin(torch.cat(T, 1))


class RankBlock(nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.conv, self.norm, self.act = ChebConv(d, d, K), nn.LayerNorm(d), nn.GELU()

    def forward(self, L, x):
        return x + self.act(self.norm(self.conv(L, x)))  # residual


class SCNN(nn.Module):
    def __init__(self, d_in=(7, 4, 4), d_jet=5, hidden=64, layers=3, K=3, ranks=(0, 1, 2)):
        super().__init__()
        self.ranks = tuple(ranks)
        self.embed = nn.ModuleDict({str(r): nn.Linear(d_in[r], hidden) for r in self.ranks})
        self.blocks = nn.ModuleDict({str(r): nn.ModuleList([RankBlock(hidden, K) for _ in range(layers)])
                                     for r in self.ranks})
        self.head = mlp(2 * hidden * len(self.ranks) + d_jet, hidden, 1)

    def forward(self, b):
        X = {0: b.x0, 1: b.x1, 2: b.x2}
        L = {0: b.L0, 1: b.L1, 2: b.L2}
        bv = {0: b.batch0, 1: b.batch1, 2: b.batch2}
        pooled = []
        for r in self.ranks:
            h = self.embed[str(r)](X[r])
            for blk in self.blocks[str(r)]:
                h = blk(L[r], h)
            pooled += [scatter_mean(h, bv[r], b.num_jets), scatter_max(h, bv[r], b.num_jets)]
        return self.head(torch.cat(pooled + [b.jet], 1)).squeeze(-1)


# ======================================================== Phase 2: SCCNN
def spmm(A, x):
    """Sparse @ dense that tolerates empty ranks (0 rows or 0 columns)."""
    if A.shape[0] == 0 or A.shape[1] == 0:
        return x.new_zeros(A.shape[0], x.shape[1])
    return torch.sparse.mm(A, x)


def abs_sparse(A):
    return torch.sparse_coo_tensor(A.indices(), A.values().abs(), A.shape).coalesce()


class ChebBank(nn.Module):
    """Chebyshev polynomials T_1..T_{K-1} of one operator (T_0 = x is shared)."""

    def __init__(self, K):
        super().__init__()
        self.K = K

    def forward(self, L, x):
        if L is None or self.K < 2:
            return []
        T = [x, L @ x]
        for _ in range(2, self.K):
            T.append(2 * (L @ T[-1]) - T[-2])
        return T[1:]


class SCCNNLayer(nn.Module):
    """One message-passing step on a rank-k signal (Yang & Isufi 2023, Bodnar et al. 2021):

        h_k' = h_k + Drop(GELU(LN( W [x, T_j(L_down) x, T_j(L_up) x]       # intra-rank
                                  + W_lo  [ B_k^T h_{k-1},  mean|B_k|^T h_{k-1} ]   # from faces of k-simplex
                                  + W_hi  [ B_{k+1} h_{k+1}, mean|B_{k+1}| h_{k+1} ] )))  # from cofaces

    Signed messages carry oriented differences (e.g. h_j - h_i along edge i->j);
    unsigned degree-normalised messages carry plain neighbourhood averages.
    """

    def __init__(self, d, K, has_down, has_up, has_lo, has_hi, dropout=0.1):
        super().__init__()
        n_intra = 1 + (K - 1) * (int(has_down) + int(has_up))
        self.cheb = ChebBank(K)
        self.has_down, self.has_up = has_down, has_up
        self.intra = nn.Linear(n_intra * d, d)
        self.lo = nn.Linear(2 * d, d, bias=False) if has_lo else None
        self.hi = nn.Linear(2 * d, d, bias=False) if has_hi else None
        self.norm, self.act, self.drop = nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout)

    def forward(self, h, L_down, L_up, lo, hi):
        """lo = (B_k, |B_k| col-normalised, h_{k-1}) ; hi = (B_{k+1}, |B_{k+1}| row-normalised, h_{k+1})."""
        if h.shape[0] == 0:
            return h
        feats = [h]
        if self.has_down:
            feats += self.cheb(L_down, h)
        if self.has_up:
            feats += self.cheb(L_up, h)
        z = self.intra(torch.cat(feats, 1))
        if self.lo is not None and lo is not None:
            B, Bn, x = lo
            z = z + self.lo(torch.cat([spmm(B.t(), x), spmm(Bn.t(), x)], 1))
        if self.hi is not None and hi is not None:
            B, Bn, x = hi
            z = z + self.hi(torch.cat([spmm(B, x), spmm(Bn, x)], 1))
        return h + self.drop(self.act(self.norm(z)))


def _row_normalised_abs(B, dim):
    """|B| with rows (dim=1: divide by row degree) or columns (dim=0) summing to 1."""
    A = abs_sparse(B)
    if A._nnz() == 0:
        return A
    deg = torch.zeros(A.shape[1 - dim], device=A.device).index_add_(0, A.indices()[1 - dim], A.values())
    vals = A.values() / deg[A.indices()[1 - dim]].clamp(min=1)
    return torch.sparse_coo_tensor(A.indices(), vals, A.shape).coalesce()


class SCCNN(nn.Module):
    """Simplicial message-passing network over nodes / edges / triangles.

    Every layer updates all ranks *simultaneously* from the previous layer's
    states, using lower/upper Laplacian filters inside a rank and boundary
    messages between neighbouring ranks. Readout: mean+max per rank, + jet feats.
    """

    def __init__(self, d_in=(7, 4, 4), d_jet=5, hidden=64, layers=3, K=2,
                 ranks=(0, 1, 2), dropout=0.1):
        super().__init__()
        self.ranks = tuple(sorted(ranks))
        R = set(self.ranks)
        self.embed = nn.ModuleDict({str(r): nn.Sequential(nn.Linear(d_in[r], hidden), nn.GELU(),
                                                          nn.Linear(hidden, hidden)) for r in R})
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({str(r): SCCNNLayer(
                hidden, K, has_down=r > 0, has_up=r < 2 and (r + 1) in R,
                has_lo=(r - 1) in R, has_hi=(r + 1) in R, dropout=dropout) for r in R}))
        self.head = nn.Sequential(nn.Linear(2 * hidden * len(R) + d_jet, 2 * hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))

    def forward(self, b):
        X = {0: b.x0, 1: b.x1, 2: b.x2}
        bv = {0: b.batch0, 1: b.batch1, 2: b.batch2}
        # rank -> (L_down, L_up); L0 is an "up" Laplacian, L2 a "down" one
        Ls = {0: (None, b.L0 if 1 in self.ranks else None),
              1: (b.L1_down, b.L1_up if 2 in self.ranks else None),
              2: (b.L2, None)}
        B = {1: b.B1, 2: b.B2}
        Bn_col = {k: _row_normalised_abs(B[k], dim=0) for k in (1, 2) if k in self.ranks}  # mean over faces
        Bn_row = {k: _row_normalised_abs(B[k], dim=1) for k in (1, 2) if k - 1 in self.ranks}  # mean over cofaces
        h = {r: self.embed[str(r)](X[r]) for r in self.ranks}
        for layer in self.layers:
            new = {}
            for r in self.ranks:
                lo = (B[r], Bn_col[r], h[r - 1]) if (r - 1) in h else None
                hi = (B[r + 1], Bn_row[r + 1], h[r + 1]) if (r + 1) in h else None
                new[r] = layer[str(r)](h[r], *Ls[r], lo, hi)
            h = new
        pooled = []
        for r in self.ranks:
            pooled += [scatter_mean(h[r], bv[r], b.num_jets), scatter_max(h[r], bv[r], b.num_jets)]
        return self.head(torch.cat(pooled + [b.jet], 1)).squeeze(-1)


def build_model(name, **kw):
    if name == "logreg":
        return JetLogReg(5)
    if name == "deepsets":
        return DeepSets(7, 5, kw.get("hidden", 64))
    if name == "scnn":
        return SCNN(hidden=kw.get("hidden", 64), layers=kw.get("layers", 3),
                    K=kw.get("K", 3), ranks=kw.get("ranks", (0, 1, 2)))
    if name == "sccnn":
        return SCCNN(hidden=kw.get("hidden", 64), layers=kw.get("layers", 3), K=kw.get("K", 2),
                     ranks=kw.get("ranks", (0, 1, 2)), dropout=kw.get("dropout", 0.1))
    raise ValueError(name)
