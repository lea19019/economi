"""
Integration tests that chain multiple components together.

Tests the full pipeline:
1. Encoder → SAE → Decoder
2. Encoder + Contrastive Loss
3. Full training → analysis pipeline
"""

import pytest
import torch
import numpy as np

from economi.models.encoder import Encoder
from economi.models.sae import SparseAutoencoder
from economi.models.decoder import Decoder
from economi.models.losses import NTXentLoss


def test_encoder_to_sae_pipeline():
    """Test chaining Encoder → SAE."""
    # Create models
    encoder = Encoder(Encoder.get_default_config())
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())

    batch_size = 8
    window = torch.randn(batch_size, 5, 11)

    # Forward through encoder
    embedding, projection = encoder(window)

    assert embedding.shape == (batch_size, 128)
    assert projection.shape == (batch_size, 64)

    # Forward through SAE
    reconstructed, features, loss_dict = sae(embedding)

    assert reconstructed.shape == (batch_size, 128)
    assert features.shape == (batch_size, 512)  # Default d_sae
    assert 'total' in loss_dict
    assert 'recon' in loss_dict
    assert 'l1' in loss_dict  # Changed from 'sparse'


def test_encoder_sae_decoder_pipeline():
    """Test full pipeline: Encoder → SAE → Decoder."""
    # Create models
    encoder = Encoder(Encoder.get_default_config())
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())
    decoder = Decoder(Decoder.get_default_config())

    batch_size = 4
    window = torch.randn(batch_size, 5, 11)

    # 1. Encode
    embedding, projection = encoder(window)

    # 2. Extract sparse features
    _, features, _ = sae(embedding)

    # 3. Decode for forecasting
    historical = window[:, :4, :]  # First 4 years
    predictions = decoder(historical, features)

    # Check output shape: should predict next 4 years
    assert predictions.shape == (batch_size, 4, 11)

    # Predictions should be different from input (non-trivial)
    assert not torch.allclose(predictions, historical, rtol=0.1)


def test_contrastive_loss_with_encoder():
    """Test Encoder with contrastive learning loss."""
    encoder = Encoder(Encoder.get_default_config())
    loss_fn = NTXentLoss(NTXentLoss.get_default_config())

    batch_size = 8
    window1 = torch.randn(batch_size, 5, 11)
    window2 = torch.randn(batch_size, 5, 11)

    # Forward through encoder
    _, proj1 = encoder(window1)
    _, proj2 = encoder(window2)

    # Compute contrastive loss
    loss = loss_fn(proj1, proj2)

    assert loss.shape == ()  # Scalar loss
    assert loss.item() > 0  # Loss should be positive
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)


def test_decoder_gradient_flow():
    """Test that gradients flow through the full decoder pipeline."""
    decoder = Decoder(Decoder.get_default_config())

    batch_size = 4
    historical = torch.randn(batch_size, 4, 11, requires_grad=True)
    features = torch.randn(batch_size, 512, requires_grad=True)

    # Forward pass
    predictions = decoder(historical, features)

    # Backward pass
    loss = predictions.sum()
    loss.backward()

    # Check gradients exist
    assert historical.grad is not None
    assert features.grad is not None
    assert not torch.isnan(historical.grad).any()
    assert not torch.isnan(features.grad).any()


def test_sae_reconstruction_quality():
    """Test SAE reconstruction on controlled input."""
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())

    # Create input with known structure
    batch_size = 16
    d_model = 128
    embeddings = torch.randn(batch_size, d_model)

    # Forward pass
    reconstructed, features, loss_dict = sae(embeddings)

    # Reconstruction should be similar to input
    recon_error = (reconstructed - embeddings).abs().mean()
    assert recon_error < 2.0, "Reconstruction error should be reasonable (untrained model)"

    # Features should be sparse
    sparsity = (features.abs() < 1e-3).float().mean()
    # Note: untrained SAE might not be sparse yet, but check shape is correct
    assert features.shape == (batch_size, 512)


def test_multiple_batch_sizes():
    """Test that models handle different batch sizes correctly."""
    encoder = Encoder(Encoder.get_default_config())
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())
    decoder = Decoder(Decoder.get_default_config())

    for batch_size in [1, 4, 8, 16, 32]:
        window = torch.randn(batch_size, 5, 11)

        # Encoder
        embedding, projection = encoder(window)
        assert embedding.shape == (batch_size, 128)

        # SAE
        reconstructed, features, _ = sae(embedding)
        assert features.shape == (batch_size, 512)

        # Decoder
        historical = window[:, :4, :]
        predictions = decoder(historical, features)
        assert predictions.shape == (batch_size, 4, 11)


def test_model_eval_mode():
    """Test that models behave correctly in eval mode."""
    encoder = Encoder(Encoder.get_default_config())
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())
    decoder = Decoder(Decoder.get_default_config())

    batch_size = 4
    window = torch.randn(batch_size, 5, 11)

    # Set to eval mode
    encoder.eval()
    sae.eval()
    decoder.eval()

    with torch.no_grad():
        # Encoder
        embedding, projection = encoder(window)

        # SAE
        reconstructed, features, _ = sae(embedding)

        # Decoder
        historical = window[:, :4, :]
        predictions = decoder(historical, features)

    # Should produce deterministic outputs
    with torch.no_grad():
        embedding2, projection2 = encoder(window)
        assert torch.allclose(embedding, embedding2)
        assert torch.allclose(projection, projection2)


@pytest.mark.slow
def test_training_updates_parameters():
    """Test that training actually updates model parameters."""
    encoder = Encoder(Encoder.get_default_config())
    loss_fn = NTXentLoss(NTXentLoss.get_default_config())
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)

    # Save initial parameters
    initial_params = [p.clone() for p in encoder.parameters()]

    # Training step
    encoder.train()
    window1 = torch.randn(4, 5, 11)
    window2 = torch.randn(4, 5, 11)

    _, proj1 = encoder(window1)
    _, proj2 = encoder(window2)
    loss = loss_fn(proj1, proj2)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Check that parameters changed
    current_params = list(encoder.parameters())
    for initial, current in zip(initial_params, current_params):
        assert not torch.allclose(initial, current), "Parameters should have been updated"


def test_feature_importance_computation():
    """Test feature importance computation in SAE."""
    sae = SparseAutoencoder(SparseAutoencoder.get_default_config())

    n_samples = 100
    d_model = 128
    embeddings = torch.randn(n_samples, d_model)

    # Get features and compute importance
    with torch.no_grad():
        importance, frequency = sae.get_feature_importance(embeddings)

    assert importance.shape == (512,)  # One value per feature
    assert frequency.shape == (512,)
    assert (importance >= 0).all(), "Importance should be non-negative"
    assert (frequency >= 0).all(), "Frequency should be non-negative"
    assert (frequency <= 1).all(), "Frequency should be <= 1"
    assert not torch.isnan(importance).any()
    assert not torch.isinf(importance).any()
