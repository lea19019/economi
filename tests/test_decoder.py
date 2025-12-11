from economi.models.decoder import Decoder, DecoderSimpleCustom
import torch


def test_decoder_forward_pass():
    """Test Decoder (PyTorch built-in) forward pass."""
    batch_size = 8
    seq_len = 4
    input_dim = 11
    sparse_dim = 512

    historical = torch.randn(batch_size, seq_len, input_dim)
    sparse_features = torch.randn(batch_size, sparse_dim)

    config = Decoder.get_default_config()
    decoder = Decoder(config)
    predictions = decoder(historical, sparse_features)

    assert predictions.shape == (batch_size, seq_len, input_dim)


def test_decoder_custom_forward_pass():
    """Test DecoderSimpleCustom (minGPT style) forward pass."""
    batch_size = 8
    seq_len = 4
    input_dim = 11
    sparse_dim = 512

    historical = torch.randn(batch_size, seq_len, input_dim)
    sparse_features = torch.randn(batch_size, sparse_dim)

    config_custom = DecoderSimpleCustom.get_default_config()
    decoder_custom = DecoderSimpleCustom(config_custom)
    predictions = decoder_custom(historical, sparse_features)

    assert predictions.shape == (batch_size, seq_len, input_dim)


def test_decoder_autoregressive_generation():
    """Test autoregressive forecast generation."""
    batch_size = 8
    seq_len = 4
    input_dim = 11
    sparse_dim = 512

    historical = torch.randn(batch_size, seq_len, input_dim)
    sparse_features = torch.randn(batch_size, sparse_dim)

    config = Decoder.get_default_config()
    decoder = Decoder(config)

    n_steps = 3
    forecast = decoder.generate_forecast(historical, sparse_features, n_steps=n_steps)

    assert forecast.shape == (batch_size, n_steps, input_dim)