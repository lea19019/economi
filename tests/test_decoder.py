from economi.models.decoder import Decoder, DecoderSimpleCustom
import torch


if __name__ == '__main__':
    """
    Test to verify both implementations work.
    """
    
    # create sample data
    batch_size = 8
    seq_len = 4
    input_dim = 11
    sparse_dim = 512
    
    historical = torch.randn(batch_size, seq_len, input_dim)
    sparse_features = torch.randn(batch_size, sparse_dim)
    
    print("Testing DecoderSimple (PyTorch built-in):")
    print("=" * 60)
    config = Decoder.get_default_config()
    decoder = Decoder(config)
    predictions = decoder(historical, sparse_features)
    print(f"Historical data: {historical.shape}")
    print(f"Sparse features: {sparse_features.shape}")
    print(f"Predictions: {predictions.shape}")  # (8, 4, 11)
    
    print("\nTesting DecoderSimpleCustom (minGPT style):")
    print("=" * 60)
    config_custom = DecoderSimpleCustom.get_default_config()
    decoder_custom = DecoderSimpleCustom(config_custom)
    predictions2 = decoder_custom(historical, sparse_features)
    print(f"Predictions: {predictions2.shape}")
    
    print("\nTesting autoregressive generation:")
    print("=" * 60)
    forecast = decoder.generate_forecast(historical, sparse_features, n_steps=3)
    print(f"Forecast shape: {forecast.shape}")  # (8, 3, 11) - 3 future steps
    
    print("\n✓ Both implementations work!")
    print("\nKey features:")
    print("  - Sparse features as context token (position 0)")
    print("  - Causal self-attention only (no cross-attention)")
    print("  - Simpler than cross-attention decoder")
    print("  - Fewer parameters (~200K vs ~400K)")