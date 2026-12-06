import pytest
import torch

from calods2.data.dataset import load_dataset2


@pytest.mark.parametrize("n", [1, 3])
def test_constant_incident_energy_has_finite_conditioning(tmp_path, n):
    path = tmp_path / "showers.pt"
    showers = torch.arange(24, dtype=torch.float32).reshape(3, 2, 2, 2)
    energies = torch.full((3, 1), 1000.0)
    torch.save({"showers": showers, "energies": energies}, path)

    _, condition, _, stats = load_dataset2(path, n=n)

    torch.testing.assert_close(condition, torch.zeros(n, 1))
    assert stats["log_e_std"] == 1.0


def test_varying_energies_keep_sample_standard_deviation(tmp_path):
    path = tmp_path / "showers.pt"
    showers = torch.arange(24, dtype=torch.float32).reshape(3, 2, 2, 2)
    energies = torch.tensor([[1000.0], [2000.0], [5000.0]])
    torch.save({"showers": showers, "energies": energies}, path)
    log_energy = torch.log10(energies / 1000)

    _, condition, _, stats = load_dataset2(path)

    torch.testing.assert_close(condition, (log_energy - log_energy.mean()) / log_energy.std())
    assert stats["log_e_std"] == pytest.approx(log_energy.std().item())
