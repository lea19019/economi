from economi.models.decoder_xattention import DecoderCrossAttention
import torch


def test_decoder_xattention_forward_pass():
    """Test DecoderCrossAttention forward pass."""
    config = DecoderCrossAttention.get_default_config()
    model = DecoderCrossAttention(config)

    batch_size = 8
    historical = torch.randn(batch_size, 4, 11)
    features = torch.randn(batch_size, 512)

    predictions = model(historical, features)

    assert predictions.shape == (batch_size, 4, 11)


def test_decoder_xattention_autoregressive():
    """Test autoregressive forecast generation with cross-attention."""
    config = DecoderCrossAttention.get_default_config()
    model = DecoderCrossAttention(config)

    batch_size = 8
    historical = torch.randn(batch_size, 4, 11)
    features = torch.randn(batch_size, 512)

    n_steps = 2
    forecast = model.generate_forecast(historical, features, n_steps=n_steps)

    assert forecast.shape == (batch_size, n_steps, 11)


def test_decoder_xattention_variable_seq_length():
    """Test decoder with different sequence lengths."""
    config = DecoderCrossAttention.get_default_config()
    model = DecoderCrossAttention(config)

    batch_size = 8
    features = torch.randn(batch_size, 512)

    for seq_len in [3, 4, 5]:
        historical = torch.randn(batch_size, seq_len, 11)
        predictions = model(historical, features)
        assert predictions.shape == (batch_size, seq_len, 11)


def test_decoder_xattention_config_override():
    """Test that decoder respects config overrides."""
    config_small = DecoderCrossAttention.get_default_config()
    config_small.d_model = 64
    config_small.nhead = 2
    config_small.num_layers = 1
    model_small = DecoderCrossAttention(config_small)

    batch_size = 8
    historical = torch.randn(batch_size, 4, 11)
    features = torch.randn(batch_size, 512)

    predictions = model_small(historical, features)
    assert predictions.shape == (batch_size, 4, 11)
