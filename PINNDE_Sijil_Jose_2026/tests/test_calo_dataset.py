"""CPU regression tests for ``calods2.data.calo_dataset`` split validation."""

import pytest
import torch

from calods2.data import calo_dataset


@pytest.mark.parametrize(
    ("n_events", "train_frac"),
    [
        (0, 0.9),
        (1, 0.9),
        (10, 0.05),
        (10, 0.0),
        (10, 1.0),
    ],
)
def test_make_loaders_rejects_empty_train_or_val_split(
    n_events: int, train_frac: float
) -> None:
    """Raise ValueError instead of creating an empty train or validation split."""
    showers = torch.zeros(n_events, 45, 16, 9)
    energies = torch.ones(n_events, 1)

    with pytest.raises(ValueError):
        calo_dataset.make_loaders(
            showers, energies, batch_size=2, train_frac=train_frac
        )


def test_make_loaders_valid_split_preserves_counts() -> None:
    """Keep non-empty train and validation partitions unchanged."""
    showers = torch.zeros(10, 45, 16, 9)
    energies = torch.ones(10, 1)

    train_loader, val_loader, train_indices = calo_dataset.make_loaders(
        showers, energies, batch_size=4, train_frac=0.8
    )

    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 2
    assert len(train_indices) == 8
