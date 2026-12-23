"""Synthetic PyTables graph files for empty-jet mass regressions."""
import numpy as np
import pytest
import tables

from src.physics import graph_jet_masses


@pytest.mark.parametrize("counts", [[2, 0], [0, 2, 0, 2], [2, 2, 0, 0], [0, 0], []])
def test_empty_jet_intervals(tmp_path, counts):
    path = tmp_path / "synthetic.h5"
    # Two opposite, massless particles of 100 GeV have a 0.2 TeV invariant mass.
    n_pairs = sum(counts) // 2
    pt = np.full(2 * n_pairs, 100.0)
    pos = np.tile([[0.0, 0.0], [0.0, np.pi]], (n_pairs, 1))
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    rows = np.arange(len(counts) // 2, dtype=np.int64) + 10
    with tables.open_file(path, mode="w") as file:
        for name, data in (("pt", pt), ("pos", pos), ("node_offsets", offsets), ("row", rows)):
            file.create_array("/", name, data)
    actual_rows, masses = graph_jet_masses(path)
    np.testing.assert_array_equal(actual_rows, rows)
    np.testing.assert_allclose(masses, np.asarray(counts).reshape(-1, 2) * 0.1, atol=1e-12)
    assert masses.dtype == np.float64
