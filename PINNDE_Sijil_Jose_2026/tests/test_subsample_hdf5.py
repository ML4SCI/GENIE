import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnostics/subsample_hdf5.py"


def set_cli(monkeypatch, source, output, n):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--in", str(source), "--out", str(output), "--n", str(n)])


def test_rejects_mismatched_event_counts(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "source.h5", tmp_path / "output.h5"
    with h5py.File(source, "w") as h5:
        h5["incident_energies"] = np.arange(3)
        h5["showers"] = np.arange(4)[:, None]
    set_cli(monkeypatch, source, output, 2)

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exc.value.code == 2
    assert "different event counts" in capsys.readouterr().err
    assert not output.exists()


def test_keeps_selected_energies_and_showers_paired(tmp_path, monkeypatch):
    source, output = tmp_path / "source.h5", tmp_path / "output.h5"
    with h5py.File(source, "w") as h5:
        h5["incident_energies"] = np.arange(5)
        h5["showers"] = (10 * np.arange(5))[:, None]
    set_cli(monkeypatch, source, output, 2)

    runpy.run_path(str(SCRIPT), run_name="__main__")

    with h5py.File(output, "r") as h5:
        energies = h5["incident_energies"][:]
        assert energies.shape == (2,)
        assert np.all(np.diff(energies) > 0)
        np.testing.assert_array_equal(h5["showers"][:, 0], energies * 10)
