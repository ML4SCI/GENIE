"""CPU regression tests for ``calods2.data.layerdata`` energy validation."""

import pytest
import torch

from calods2.data import layerdata


@pytest.mark.parametrize(
    "bad_energy",
    [
        torch.tensor([[10000.0]]),
        torch.tensor([10000.0, 20000.0, 30000.0]),
        torch.ones(2, 2),
        torch.ones(1, 2),
    ],
)
def test_encode_and_decode_reject_mismatched_energy_counts(
    bad_energy: torch.Tensor,
) -> None:
    """Reject incident-energy tensors that do not provide one value per event."""
    torch.manual_seed(0)
    showers = torch.rand(2, 45, 16, 9) * 100.0
    energies = torch.tensor([[10000.0], [20000.0]])
    u, w, stats = layerdata.encode(showers, energies)

    with pytest.raises(ValueError, match="Expected 2 incident energies"):
        layerdata.encode(showers, bad_energy, stats=stats)

    with pytest.raises(ValueError, match="Expected 2 incident energies"):
        layerdata.decode(u, w, bad_energy, stats)


def test_encode_and_decode_preserve_valid_energy_shapes() -> None:
    """Keep (N, 1), (N,), and single-event 0-D scalar energy inputs working."""
    torch.manual_seed(0)
    showers = torch.rand(2, 45, 16, 9) * 100.0
    energies_col = torch.tensor([[10000.0], [20000.0]])
    u_col, w_col, stats = layerdata.encode(showers, energies_col)

    u_1d, w_1d, _ = layerdata.encode(showers, energies_col.squeeze(-1), stats=stats)
    assert torch.allclose(u_1d, u_col)
    assert torch.allclose(w_1d, w_col)

    decoded = layerdata.decode(u_col, w_col, energies_col.squeeze(-1), stats)
    assert torch.allclose(decoded.double(), showers.double(), atol=1e-5)

    u_one, w_one, _ = layerdata.encode(showers[:1], torch.tensor(10000.0), stats=stats)
    assert u_one.shape == (1, 45)
    decoded_one = layerdata.decode(u_one, w_one, torch.tensor(10000.0), stats)
    assert torch.allclose(decoded_one.double(), showers[:1].double(), atol=1e-5)


def test_decode_rejects_mismatched_latent_batch_sizes() -> None:
    """Reject decode calls whose u_std and w_std batch dimensions disagree."""
    torch.manual_seed(0)
    showers = torch.rand(2, 45, 16, 9) * 100.0
    energies = torch.tensor([[10000.0], [20000.0]])
    u, w, stats = layerdata.encode(showers, energies)

    with pytest.raises(ValueError, match="Mismatched event counts"):
        layerdata.decode(u[:1], w, energies[:1], stats)
