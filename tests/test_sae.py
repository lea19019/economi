from economi.models import SparseAutoencoder
import torch


def test_sae_forward_pass():
    """Test that SAE forward pass produces correct output shapes."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    batch_size = 64
    x = torch.randn(batch_size, 128)

    reconstruction, features, loss_dict = model(x)

    assert x.shape == (batch_size, 128)
    assert features.shape == (batch_size, 512)
    assert reconstruction.shape == (batch_size, 128)
    # Loss dict has keys: 'total', 'recon', 'l1', 'l0_sparsity'
    assert 'total' in loss_dict
    assert 'recon' in loss_dict


def test_sae_tied_weights():
    """Test that tied weights reduce parameter count correctly."""
    config_tied = SparseAutoencoder.get_default_config()
    config_tied.tied_weights = True
    model_tied = SparseAutoencoder(config_tied)

    config_untied = SparseAutoencoder.get_default_config()
    config_untied.tied_weights = False
    model_untied = SparseAutoencoder(config_untied)

    n_tied = sum(p.numel() for p in model_tied.parameters())
    n_untied = sum(p.numel() for p in model_untied.parameters())

    assert n_tied < n_untied, "Tied weights should have fewer parameters"


def test_sae_feature_importance():
    """Test feature importance calculation."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    large_batch = torch.randn(1000, 128)
    importance, frequency = model.get_feature_importance(large_batch)

    assert importance.shape == (config.hidden_dim,)
    assert frequency.shape == (config.hidden_dim,)
    assert (frequency >= 0).all(), "Frequency should be non-negative"
    assert (frequency <= 1).all(), "Frequency should be <= 1"
    assert (importance >= 0).all(), "Importance should be non-negative"


def test_sae_single_sample():
    """Test SAE with batch size of 1 (edge case)."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    x = torch.randn(1, 128)
    reconstruction, features, loss_dict = model(x)

    assert reconstruction.shape == (1, 128)
    assert features.shape == (1, 512)
    assert 'total' in loss_dict


def test_sae_large_batch():
    """Test SAE with large batch size."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    x = torch.randn(256, 128)
    reconstruction, features, loss_dict = model(x)

    assert reconstruction.shape == (256, 128)
    assert features.shape == (256, 512)


def test_sae_zero_input():
    """Test SAE with zero input (edge case)."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    x = torch.zeros(8, 128)
    reconstruction, features, loss_dict = model(x)

    assert not torch.isnan(reconstruction).any()
    assert not torch.isnan(features).any()
    assert not torch.isnan(loss_dict['total'])


def test_sae_gradient_flow():
    """Test that gradients flow correctly through SAE."""
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)

    x = torch.randn(8, 128, requires_grad=True)
    reconstruction, features, loss_dict = model(x)

    # Backpropagate
    loss = loss_dict['total']
    loss.backward()

    # Check gradients exist and are not NaN
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_sae_different_dimensions():
    """Test SAE with different input_dim and hidden_dim configurations."""
    # Small model
    config_small = SparseAutoencoder.get_default_config()
    config_small.input_dim = 64
    config_small.hidden_dim = 256
    model_small = SparseAutoencoder(config_small)

    x_small = torch.randn(8, 64)
    recon_small, feat_small, _ = model_small(x_small)

    assert recon_small.shape == (8, 64)
    assert feat_small.shape == (8, 256)

    # Large model
    config_large = SparseAutoencoder.get_default_config()
    config_large.input_dim = 256
    config_large.hidden_dim = 1024
    model_large = SparseAutoencoder(config_large)

    x_large = torch.randn(8, 256)
    recon_large, feat_large, _ = model_large(x_large)

    assert recon_large.shape == (8, 256)
    assert feat_large.shape == (8, 1024)
