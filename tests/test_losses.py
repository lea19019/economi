from economi.models.losses import NTXentLoss
import torch
import torch.nn.functional as F
import pytest


def test_ntxent_loss():
    """Test basic NTXent loss computation."""
    config = NTXentLoss.get_default_config()
    criterion = NTXentLoss(config)

    batch_size = 8
    proj_dim = 64

    z1 = torch.randn(batch_size, proj_dim)
    z1 = F.normalize(z1, dim=1)

    z2 = torch.randn(batch_size, proj_dim)
    z2 = F.normalize(z2, dim=1)

    loss = criterion(z1, z2)

    assert loss.ndim == 0, "Loss should be a scalar"
    assert loss.item() > 0, "Loss should be positive"


def test_ntxent_similar_pairs():
    """Test that similar pairs have lower loss than random pairs."""
    config = NTXentLoss.get_default_config()
    criterion = NTXentLoss(config)

    batch_size = 8
    proj_dim = 64

    z1 = torch.randn(batch_size, proj_dim)
    z1 = F.normalize(z1, dim=1)

    z2_random = torch.randn(batch_size, proj_dim)
    z2_random = F.normalize(z2_random, dim=1)

    z2_similar = z1 + torch.randn_like(z1) * 0.01
    z2_similar = F.normalize(z2_similar, dim=1)

    loss_random = criterion(z1, z2_random)
    loss_similar = criterion(z1, z2_similar)

    assert loss_similar < loss_random, "Similar pairs should have lower loss than random pairs"


@pytest.mark.parametrize("temperature", [0.01, 0.05, 0.1, 0.5, 1.0])
def test_ntxent_temperature_effects(temperature):
    """Test that different temperatures produce valid losses."""
    config = NTXentLoss.get_default_config()
    config.temperature = temperature
    criterion = NTXentLoss(config)

    batch_size = 8
    proj_dim = 64

    z1 = torch.randn(batch_size, proj_dim)
    z1 = F.normalize(z1, dim=1)

    z2 = torch.randn(batch_size, proj_dim)
    z2 = F.normalize(z2, dim=1)

    loss = criterion(z1, z2)

    assert loss.item() > 0, f"Loss should be positive for temperature={temperature}"
    assert not torch.isnan(loss), f"Loss should not be NaN for temperature={temperature}"
