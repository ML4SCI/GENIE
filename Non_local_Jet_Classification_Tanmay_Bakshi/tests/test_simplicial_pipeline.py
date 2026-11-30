"""Unit + integration tests for the Phase 0/1 simplicial pipeline.

Run from the project root:
    python -m unittest tests.test_simplicial_pipeline -v
"""
import os
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from simplicial_jets import complex as cx
from simplicial_jets.data import (SimplicialJetDataset, collate, compute_stats,
                                  iter_parquet_jets, process_jet)
from simplicial_jets.kinematics import jet_kinematics, pt_eta_phi, wrap_phi
from simplicial_jets.metrics import background_rejection, roc_auc
from simplicial_jets.models import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET_TRAIN = os.path.join(ROOT, "downloads", "converted", "train")


def synthetic_jet(rng, n, signal):
    """Massless particles around eta=0, phi~pi (to exercise phi wrapping).
    'signal' jets have 3 separated prongs, background jets one core."""
    centres = [(0.0, 0.0), (0.35, 0.3), (-0.3, 0.35)] if signal else [(0.0, 0.0)]
    c = np.array([centres[i % len(centres)] for i in range(n)])
    eta = c[:, 0] + rng.normal(0, 0.05, n)
    phi = wrap_phi(np.pi + c[:, 1] + rng.normal(0, 0.05, n))
    pt = rng.exponential(30, n) + 1
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return px, py, pz, np.sqrt(px ** 2 + py ** 2 + pz ** 2)


def synthetic_arrays(n_jets=64, seed=0, radius=0.2):
    rng = np.random.default_rng(seed)
    items = []
    for j in range(n_jets):
        y = j % 2
        n = int(rng.integers(1, 40)) if j > 3 else j + 1  # include 1..4-particle jets
        r = process_jet(*synthetic_jet(rng, n, y), radius=radius, max_constituents=64)
        r["y"], r["jet_id"] = y, 1000 + j
        items.append(r)
    out = {k: np.concatenate([it[k] for it in items]) for k in ("x0", "x1", "x2", "edges", "faces")}
    out["edges"] = out["edges"].reshape(-1, 2); out["faces"] = out["faces"].reshape(-1, 3)
    for k, r in (("x0_ptr", "x0"), ("x1_ptr", "x1"), ("x2_ptr", "x2")):
        out[k] = np.cumsum([0] + [len(it[r]) for it in items])
    out["jet"] = np.stack([it["jet"] for it in items])
    out["y"] = np.array([it["y"] for it in items]); out["jet_id"] = np.array([it["jet_id"] for it in items])
    return out


# ------------------------------------------------------------- kinematics
class TestKinematics(unittest.TestCase):
    def test_pt_eta_phi_known_values(self):
        pt, eta, phi = pt_eta_phi([3.0], [4.0], [0.0])
        self.assertAlmostEqual(pt[0], 5.0); self.assertAlmostEqual(eta[0], 0.0)
        self.assertAlmostEqual(phi[0], np.arctan2(4, 3))
        # eta = asinh(pz/pt)
        _, eta, _ = pt_eta_phi([1.0], [0.0], [np.sinh(1.5)])
        self.assertAlmostEqual(eta[0], 1.5)

    def test_dphi_wraps_across_pi(self):
        # two particles at phi = +-(pi - 0.05) are 0.1 apart, not ~2pi
        phi = np.array([np.pi - 0.05, -np.pi + 0.05])
        px, py = np.cos(phi) * 10, np.sin(phi) * 10
        node, jet, deta, dphi, *_ = jet_kinematics(px, py, np.zeros(2), np.full(2, 10.0))
        self.assertTrue(np.all(np.abs(dphi) < 0.06), dphi)
        self.assertTrue(np.all(np.abs(wrap_phi(np.array([3 * np.pi, -3 * np.pi]))) <= np.pi))

    def test_jet_level(self):
        # two back-to-back-ish massless particles -> known invariant mass
        px, py, pz = np.array([10.0, 10.0]), np.array([1.0, -1.0]), np.zeros(2)
        e = np.hypot(px, py)
        node, jet, *_ = jet_kinematics(px, py, pz, e)
        m2 = e.sum() ** 2 - px.sum() ** 2
        self.assertAlmostEqual(jet[2], np.sqrt(m2), places=4)
        self.assertEqual(jet[3], 2)
        self.assertAlmostEqual(np.exp(node[:, 2]).sum(), 2 * 10.0498756 / 20.0, places=4)
        self.assertEqual(node.shape, (2, 7))
        self.assertTrue(np.isfinite(node).all() and np.isfinite(jet).all())


# ---------------------------------------------------------------- complex
class TestComplex(unittest.TestCase):
    def test_matches_gudhi(self):
        try:
            import gudhi as gd
        except ImportError:
            self.skipTest("gudhi not installed")
        rng = np.random.default_rng(1)
        for _ in range(5):
            pts = rng.normal(0, 0.3, size=(30, 2))
            edges, faces = cx.rips_complex(pts[:, 0], pts[:, 1], 0.25)
            st = gd.RipsComplex(points=pts, max_edge_length=0.25).create_simplex_tree(max_dimension=2)
            g_e = {tuple(sorted(s)) for s, _ in st.get_skeleton(2) if len(s) == 2}
            g_f = {tuple(sorted(s)) for s, _ in st.get_skeleton(2) if len(s) == 3}
            self.assertEqual({tuple(e) for e in edges}, g_e)
            self.assertEqual({tuple(f) for f in faces}, g_f)

    def test_boundary_of_boundary_is_zero(self):
        rng = np.random.default_rng(2)
        pts = rng.normal(0, 0.2, size=(25, 2))
        edges, faces = cx.rips_complex(pts[:, 0], pts[:, 1], 0.3)
        self.assertGreater(len(faces), 0)
        (r1, c1, v1), (r2, c2, v2) = cx.boundary_indices(edges, faces, 25)
        B1 = sp.csr_matrix((v1, (r1, c1)), shape=(25, len(edges)))
        B2 = sp.csr_matrix((v2, (r2, c2)), shape=(len(edges), len(faces)))
        self.assertEqual(abs(B1 @ B2).sum(), 0)
        # L0 = B1 B1^T equals the ordinary graph Laplacian D - A
        A = np.zeros((25, 25)); A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
        np.testing.assert_allclose((B1 @ B1.T).toarray(), np.diag(A.sum(1)) - A)

    def test_wrapping_creates_edge_across_pi(self):
        deta = np.array([0.0, 0.0]); dphi = np.array([np.pi - 0.02, -np.pi + 0.02])
        edges, _ = cx.rips_complex(deta, dphi, 0.1)
        self.assertEqual(len(edges), 1)

    def test_tiny_jets_do_not_crash(self):
        rng = np.random.default_rng(3)
        for n in (1, 2, 3):
            r = process_jet(*synthetic_jet(rng, n, 0), radius=0.2, max_constituents=64)
            self.assertEqual(r["x0"].shape, (n, 7))
            self.assertEqual(r["x1"].shape[1], 4); self.assertEqual(r["x2"].shape[1], 4)
            for k in ("x0", "x1", "x2", "jet"):
                self.assertTrue(np.isfinite(r[k]).all(), k)

    def test_edge_and_face_features(self):
        # three massless particles at known positions, all pT = 10
        deta = np.array([0.0, 0.1, 0.0]); dphi = np.array([0.0, 0.0, 0.1])
        pt = np.full(3, 10.0)
        px, py, pz = pt * np.cos(dphi), pt * np.sin(dphi), pt * np.sinh(deta)
        e = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
        edges, faces = cx.rips_complex(deta, dphi, 0.2)
        self.assertEqual(len(edges), 3); self.assertEqual(len(faces), 1)
        x1 = cx.edge_features(edges, deta, dphi, pt, (px, py, pz, e))
        np.testing.assert_allclose(x1[0, 0], 0.1, atol=1e-6)           # dR(0,1)
        np.testing.assert_allclose(x1[0, 1], np.log(10 * 0.1), atol=1e-5)  # kT
        np.testing.assert_allclose(x1[:, 2], 0.5, atol=1e-6)           # equal sharing
        x2 = cx.face_features(faces, deta, dphi, pt, (px, py, pz, e))
        np.testing.assert_allclose(x2[0, 1], 1.0, atol=1e-6)           # all pT in face
        np.testing.assert_allclose(x2[0, 2], 0.005, atol=1e-6)         # area 0.1*0.1/2
        np.testing.assert_allclose(x2[0, 3], 0.2 + np.sqrt(0.02), atol=1e-6)


# ---------------------------------------------------- dataset and batching
class TestDataAndBatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arr = synthetic_arrays()
        cls.ds = SimplicialJetDataset(cls.arr, compute_stats(cls.arr))

    def test_labels_stay_aligned(self):
        # jet_id 1000+j has label j % 2 by construction, even for 1-particle jets
        for i in range(len(self.ds)):
            it = self.ds[i]
            self.assertEqual(it["y"], (it["jet_id"] - 1000) % 2)

    def test_collate_block_structure_and_spectrum(self):
        b = collate([self.ds[i] for i in range(16)])
        self.assertEqual(b.num_jets, 16)
        for L, bv, x in ((b.L0, b.batch0, b.x0), (b.L1, b.batch1, b.x1), (b.L2, b.batch2, b.x2)):
            self.assertEqual(L.shape[0], x.shape[0]); self.assertEqual(len(bv), x.shape[0])
            if L.shape[0] == 0:
                continue
            D = L.dense().numpy()
            self.assertTrue(np.allclose(D, D.T, atol=1e-6), "Laplacian not symmetric")
            r, c = np.nonzero(np.abs(D) > 1e-9)
            self.assertTrue(np.array_equal(bv[r].numpy(), bv[c].numpy()), "cross-jet entry in Laplacian")
            ev = np.linalg.eigvalsh(D)
            self.assertGreaterEqual(ev.min(), -1 - 1e-5); self.assertLessEqual(ev.max(), 1 + 1e-5)
        self.assertEqual(torch.sparse.mm(b.B1, b.B2.to_dense()).abs().sum().item(), 0)

    def test_factored_operator_matches_explicit_hodge_laplacian(self):
        b = collate([self.ds[i] for i in range(10)])
        B1, B2 = b.B1.to_dense().numpy(), b.B2.to_dense().numpy()
        for L, Lraw in ((b.L0, B1 @ B1.T), (b.L1, B1.T @ B1 + B2 @ B2.T), (b.L2, B2.T @ B2)):
            expected = np.diag(L.scale.numpy()) @ Lraw - np.eye(L.n)
            np.testing.assert_allclose(L.dense().numpy(), expected, atol=1e-5)

    def test_batched_forward_equals_single_jet_forward(self):
        torch.manual_seed(0)
        model = build_model("scnn").eval()
        items = [self.ds[i] for i in range(12)]
        with torch.no_grad():
            batched = model(collate(items))
            single = torch.cat([model(collate([it])) for it in items])
        torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-4)

    def test_random_feature_mode(self):
        ds = SimplicialJetDataset(self.arr, None, feature_mode="random")
        a, b = ds[5], ds[5]
        np.testing.assert_array_equal(a["x0"], b["x0"])  # deterministic per jet
        self.assertEqual(a["x1"].shape, self.ds[5]["x1"].shape)
        self.assertTrue((a["jet"] == 0).all())

    def test_saved_npz_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.npz"); np.savez(p, **self.arr)
            ds = SimplicialJetDataset(p, None)
            np.testing.assert_array_equal(ds[7]["edges"], SimplicialJetDataset(self.arr, None)[7]["edges"])


class TestPersistencePruning(unittest.TestCase):
    """Lower-star H0 persistence on f = -log(pT share), and the adaptive cut built on it."""

    def test_h0_bars_elder_rule(self):
        # path 0-1-2 with f = [0, 2, 1]: vertex 2 is born at 1 and dies when edge (1,2) enters at 2
        f = np.array([0.0, 2.0, 1.0])
        b, d = cx.h0_persistence(f, np.array([[0, 1], [1, 2]]))
        bars = sorted(zip(b.tolist(), d.tolist()))
        # one bar per vertex; vertex 1 joins as soon as it is born -> zero-length bar (2, 2);
        # the oldest component lives to the end of the filtration (f.max() = 2)
        self.assertEqual(bars, [(0.0, 2.0), (1.0, 2.0), (2.0, 2.0)])

    def test_cut_keeps_prongs_drops_haze(self):
        # two hard prongs far apart (f=0, 0.3), each with soft haze (f=3..4) attached to it
        f = np.array([0.0, 0.3, 3.0, 3.2, 3.5, 4.0])
        deta = np.array([0.0, 1.0, 0.05, -0.05, 1.05, 0.95])
        dphi = np.zeros(6)
        edges, faces = cx.rips_complex(deta, dphi, 0.12)
        e2, f2, t = cx.prune_complex(f, edges, faces, delta=1.0)
        self.assertAlmostEqual(t, 0.3)                       # second prong is long-lived -> kept
        self.assertTrue(np.all(f[e2] <= 0.3) if len(e2) else True)
        self.assertEqual(len(f2), 0)                          # haze triangles removed
        self.assertGreater(len(faces), 0)                     # ...and there were some to remove

    def test_no_prune_when_delta_zero(self):
        rng = np.random.default_rng(1)
        f = np.sort(rng.uniform(0, 5, 20))
        e, fc = cx.rips_complex(rng.normal(0, .1, 20), rng.normal(0, .1, 20), 0.15)
        e2, f2, _ = cx.prune_complex(f, e, fc, delta=0.0)
        self.assertEqual(len(e2), len(e)); self.assertEqual(len(f2), len(fc))


class TestAtlasReader(unittest.TestCase):
    """ATLAS shards store (pt, eta, phi, E) with pt/E in MeV; eta/phi must NOT be rescaled."""

    def test_units_balance_and_skip(self):
        import h5py
        from simplicial_jets.data import iter_atlas_jets
        rng = np.random.default_rng(0)
        n, c = 10, 5
        pt = np.zeros((n, 8), np.float32); pt[:, :c] = rng.uniform(1e4, 5e5, (n, c))  # MeV, zero-padded
        eta = np.zeros_like(pt); eta[:, :c] = 0.5 + rng.normal(0, 0.1, (n, c))
        phi = np.zeros_like(pt); phi[:, :c] = 2.0 + rng.normal(0, 0.1, (n, c))
        e = pt * np.cosh(eta)
        y = np.array([0, 1] * 5, np.int32)
        with tempfile.TemporaryDirectory() as d:
            with h5py.File(os.path.join(d, "s_000.h5"), "w") as f:
                for k, v in dict(pt=pt, eta=eta, phi=phi, E=e).items():
                    f[f"fjet_clus_{k}"] = v
                f["labels"] = y
            jets = list(iter_atlas_jets(d, per_class=2, skip_per_class=1))
        self.assertEqual([j[5] for j in jets], [0, 1, 0, 1])           # balanced
        self.assertEqual([j[0] for j in jets], [2, 3, 4, 5])           # first jet of each class skipped
        _, px, py, pz, en, _, w = jets[0]
        self.assertEqual(len(px), c)                                    # padding removed
        rpt, reta, rphi = pt_eta_phi(px, py, pz)
        np.testing.assert_allclose(rpt, pt[2, :c] / 1e3, rtol=1e-5)    # MeV -> GeV
        np.testing.assert_allclose(reta, eta[2, :c], atol=1e-5)        # eta unchanged
        np.testing.assert_allclose(rphi, phi[2, :c], atol=1e-5)        # phi unchanged
        self.assertEqual(w, 1.0)                                        # no weights -> 1


# ---------------------------------------------------------------- metrics
class TestMetrics(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 1.0)
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]), 0.0)
        self.assertEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 4000); s = rng.normal(size=4000) + y
        # brute force P(s_pos > s_neg)
        brute = (s[y == 1][:, None] > s[y == 0][None, :]).mean()
        self.assertAlmostEqual(roc_auc(y, s), brute, places=6)

    def test_rejection(self):
        y = np.array([1] * 10 + [0] * 10); s = np.concatenate([np.arange(10, 20), np.arange(10)])
        self.assertEqual(background_rejection(y, s), float("inf"))


# ----------------------------------------------------- learning (Phase 0)
class TestLearning(unittest.TestCase):
    def test_scnn_overfits_small_set(self):
        """Phase-0 gate: a correct pipeline memorises 64 jets."""
        torch.manual_seed(0)
        arr = synthetic_arrays(64, seed=4)
        ds = SimplicialJetDataset(arr, compute_stats(arr))
        b = collate([ds[i] for i in range(len(ds))])
        model = build_model("scnn", hidden=32, layers=2)
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        for _ in range(300):
            opt.zero_grad(); loss = lossf(model(b), b.y); loss.backward(); opt.step()
        acc = ((model(b) > 0).float() == b.y).float().mean().item()
        self.assertLess(loss.item(), 0.05); self.assertEqual(acc, 1.0)


# ------------------------------------------------- Phase 2: SCCNN message passing
class TestSCCNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arr = synthetic_arrays(48, seed=7)
        cls.ds = SimplicialJetDataset(cls.arr, compute_stats(cls.arr))

    def test_up_down_operators_match_explicit(self):
        b = collate([self.ds[i] for i in range(8)])
        B1, B2 = b.B1.to_dense().numpy(), b.B2.to_dense().numpy()
        for L, Lraw in ((b.L1_down, B1.T @ B1), (b.L1_up, B2 @ B2.T)):
            np.testing.assert_allclose(L.dense().numpy(),
                                       np.diag(L.scale.numpy()) @ Lraw - np.eye(L.n), atol=1e-5)
            ev = np.linalg.eigvalsh(L.dense().numpy())
            self.assertGreaterEqual(ev.min(), -1 - 1e-5); self.assertLessEqual(ev.max(), 1 + 1e-5)

    def test_normalised_incidence_is_a_mean(self):
        from simplicial_jets.models import _row_normalised_abs
        b = collate([self.ds[i] for i in range(8)])
        col = _row_normalised_abs(b.B1, 0).to_dense()      # each edge averages its 2 nodes
        np.testing.assert_allclose(col.sum(0).numpy(), 1.0, atol=1e-6)
        row = _row_normalised_abs(b.B1, 1).to_dense()      # each node averages its edges
        deg = (b.B1.to_dense() != 0).sum(1)
        np.testing.assert_allclose(row.sum(1).numpy(), (deg > 0).float().numpy(), atol=1e-6)

    def test_inter_rank_messages_flow(self):
        """Perturbing triangle features must change the output (they reach the head via
        edges/nodes too), and with ranks=(0,) it must not."""
        torch.manual_seed(0)
        items = [self.ds[i] for i in range(8)]
        b = collate(items)
        self.assertGreater(b.x2.shape[0], 0)
        for ranks, should_change in (((0, 1, 2), True), ((0,), False)):
            m = build_model("sccnn", ranks=ranks).eval()
            with torch.no_grad():
                o1 = m(b)
                b2 = collate(items); b2.x2 = b2.x2 + 1.0
                o2 = m(b2)
            self.assertEqual(not torch.allclose(o1, o2), should_change, ranks)

    def test_messages_cross_ranks_inside_a_layer(self):
        """With no readout of ranks 1/2 we can't see them directly, so check a layer:
        node states must depend on edge states through B1 (hi messages)."""
        from simplicial_jets.models import SCCNNLayer, _row_normalised_abs
        torch.manual_seed(0)
        b = collate([self.ds[i] for i in range(4)])
        d = 8
        layer = SCCNNLayer(d, 2, has_down=False, has_up=True, has_lo=False, has_hi=True).eval()
        h0, h1 = torch.randn(b.x0.shape[0], d), torch.randn(b.x1.shape[0], d)
        hi = (b.B1, _row_normalised_abs(b.B1, 1), h1)
        out_a = layer(h0, None, b.L0, None, hi)
        out_b = layer(h0, None, b.L0, None, (b.B1, hi[1], h1 * 2))
        self.assertFalse(torch.allclose(out_a, out_b))

    def test_batched_forward_equals_single_jet_forward(self):
        torch.manual_seed(0)
        model = build_model("sccnn").eval()
        items = [self.ds[i] for i in range(10)]
        with torch.no_grad():
            batched = model(collate(items))
            single = torch.cat([model(collate([it])) for it in items])
        torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-4)

    def test_handles_batches_without_triangles(self):
        tiny = [it for it in (self.ds[i] for i in range(len(self.ds))) if len(it["x2"]) == 0][:3]
        self.assertGreater(len(tiny), 0)
        out = build_model("sccnn").eval()(collate(tiny))
        self.assertTrue(torch.isfinite(out).all())

    def test_sccnn_overfits_small_set(self):
        torch.manual_seed(0)
        b = collate([self.ds[i] for i in range(len(self.ds))])
        model = build_model("sccnn", hidden=32, layers=2, dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        for _ in range(200):
            opt.zero_grad(); loss = lossf(model(b), b.y); loss.backward(); opt.step()
        self.assertLess(loss.item(), 0.05)
        self.assertEqual(((model(b) > 0).float() == b.y).float().mean().item(), 1.0)


# ------------------------------------------------- Phase 3: training pipeline
class TestTrainingPipeline(unittest.TestCase):
    def test_end_to_end_with_config_early_stop_and_test(self):
        import json
        import train_simplicial
        with tempfile.TemporaryDirectory() as d:
            for split, seed in (("train", 10), ("val", 11), ("test", 12)):
                np.savez(os.path.join(d, f"{split}.npz"), **synthetic_arrays(48, seed=seed))
            cfg = os.path.join(d, "cfg.yaml")
            with open(cfg, "w") as f:
                f.write(f"data: {d}\nmodel: sccnn\nepochs: 3\nbatch-size: 16\nhidden: 16\n"
                        f"layers: 1\nout: {d}/runs\n")
            hist, summary = train_simplicial.main(["--config", cfg, "--test", "--patience", "1"])
            self.assertGreaterEqual(len(hist), 1)
            for k in ("acc", "auc", "rej30", "loss"):
                self.assertIn(k, summary["test"])
            self.assertEqual(summary["n_test"], 48)
            self.assertTrue(os.path.exists(os.path.join(d, "runs", "sccnn_physics_r012.pt")))
            with open(os.path.join(d, "runs", "sccnn_physics_r012.jsonl")) as f:
                lines = [json.loads(l) for l in f]
            self.assertEqual(lines[0]["config"]["hidden"], 16)   # config file applied
            self.assertEqual(len(lines) - 1, len(hist))

    def test_unknown_config_key_is_rejected(self):
        import train_simplicial
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as f:
                f.write('{"lerning_rate": 1}')
            with self.assertRaises(ValueError):
                train_simplicial.parse_args(["--config", cfg])

    def test_worker_dataloader_matches_inline(self):
        import train_simplicial
        arr = synthetic_arrays(32, seed=3)
        ds = SimplicialJetDataset(arr, compute_stats(arr))
        a = train_simplicial.parse_args(["--batch-size", "8", "--workers", "2"])
        ids_w = torch.cat([b.jet_id for b in train_simplicial.make_loader(ds, a, False)])
        a.workers = 0
        ids_0 = torch.cat([b.jet_id for b in train_simplicial.make_loader(ds, a, False)])
        self.assertTrue(torch.equal(ids_w, ids_0))


# ------------------------------------------------------ real data (if any)
@unittest.skipUnless(os.path.isdir(PARQUET_TRAIN), "converted parquet data not present")
class TestRealData(unittest.TestCase):
    def test_parquet_reader_and_processing(self):
        import awkward as ak
        jets = list(iter_parquet_jets(PARQUET_TRAIN, max_jets=50))
        self.assertEqual(len(jets), 50)
        self.assertEqual([j[0] for j in jets], list(range(50)))
        a = ak.from_parquet(sorted(os.listdir(PARQUET_TRAIN)) and os.path.join(PARQUET_TRAIN, "train_file_0.parquet"))
        n0 = int(np.asarray(a["jet_nparticles"])[0])
        self.assertEqual(len(jets[0][1]), n0)
        np.testing.assert_allclose(jets[0][4], np.asarray(a["t"])[:n0])
        self.assertEqual(jets[0][5], int(np.asarray(a["label"])[0, 0]))
        for _, px, py, pz, e, y in jets:
            r = process_jet(px, py, pz, e, 0.2, 64)
            self.assertTrue(np.isfinite(r["x0"]).all() and np.isfinite(r["x1"]).all()
                            and np.isfinite(r["x2"]).all())
            # jet axis: particles must lie within the anti-kT R=0.8 cone (some slack)
            self.assertLess(r["x0"][:, 6].max(), 1.2)
            # recomputed eta agrees with the stored one
        _, eta, _ = pt_eta_phi(jets[0][1], jets[0][2], jets[0][3])
        np.testing.assert_allclose(eta, np.asarray(a["eta"])[:n0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
