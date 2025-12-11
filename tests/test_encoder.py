from economi.models.encoder import Encoder
import torch


def test_encoder_forward_pass():
    """Test that encoder forward pass produces correct output shapes."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    batch_size = 8
    x = torch.randn(batch_size, 5, 11)

    embedding, projection = model(x)

    assert x.shape == (batch_size, 5, 11)
    assert embedding.shape == (batch_size, 128)
    assert projection.shape == (batch_size, 64)


def test_encoder_projection_normalized():
    """Test that encoder projection output is L2 normalized."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    batch_size = 8
    x = torch.randn(batch_size, 5, 11)

    _, projection = model(x)

    norms = projection.norm(dim=1)
    assert torch.allclose(norms, torch.ones(batch_size), atol=1e-5), "Projection should be L2 normalized"


def test_encoder_config_override():
    """Test that encoder respects config overrides."""
    config_small = Encoder.get_default_config()
    config_small.d_model = 64
    config_small.nhead = 2
    config_small.num_layers = 1
    model_small = Encoder(config_small)

    batch_size = 8
    x = torch.randn(batch_size, 5, 11)

    embedding_small, _ = model_small(x)
    assert embedding_small.shape == (batch_size, 64), "Embedding size should match d_model config"


def test_encoder_single_sample():
    """Test encoder with batch size of 1."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    x = torch.randn(1, 5, 11)
    embedding, projection = model(x)

    assert embedding.shape == (1, 128)
    assert projection.shape == (1, 64)

    # Check normalization still works
    norm = projection.norm(dim=1)
    assert torch.allclose(norm, torch.ones(1), atol=1e-5)


def test_encoder_large_batch():
    """Test encoder with large batch size."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    x = torch.randn(128, 5, 11)
    embedding, projection = model(x)

    assert embedding.shape == (128, 128)
    assert projection.shape == (128, 64)


def test_encoder_gradient_flow():
    """Test gradients flow through encoder."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    x = torch.randn(8, 5, 11, requires_grad=True)
    embedding, projection = model(x)

    loss = embedding.sum() + projection.sum()
    loss.backward()

    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_encoder_deterministic_in_eval():
    """Test encoder is deterministic in eval mode."""
    config = Encoder.get_default_config()
    model = Encoder(config)
    model.eval()

    x = torch.randn(8, 5, 11)

    with torch.no_grad():
        emb1, proj1 = model(x)
        emb2, proj2 = model(x)

    assert torch.allclose(emb1, emb2)
    assert torch.allclose(proj1, proj2)


def test_encoder_zero_input():
    """Test encoder handles zero input gracefully."""
    config = Encoder.get_default_config()
    model = Encoder(config)

    x = torch.zeros(8, 5, 11)
    embedding, projection = model(x)

    assert not torch.isnan(embedding).any()
    assert not torch.isnan(projection).any()

    # Projection should still be normalized
    norms = projection.norm(dim=1)
    assert torch.allclose(norms, torch.ones(8), atol=1e-5)
