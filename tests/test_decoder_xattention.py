from economi.models.decoder_xattention import DecoderCrossAttention
import torch


if __name__ == '__main__':
    # create a model
    config = DecoderCrossAttention.get_default_config()
    model = DecoderCrossAttention(config)
    
    # create dummy inputs
    batch_size = 8
    historical = torch.randn(batch_size, 4, 11)  # years 1-4
    features = torch.randn(batch_size, 512)      # sparse features from SAE
    
    # forward pass
    predictions = model(historical, features)
    
    print(f"Historical data shape: {historical.shape}")  # (8, 4, 11)
    print(f"Sparse features shape: {features.shape}")    # (8, 512)
    print(f"Predictions shape: {predictions.shape}")      # (8, 4, 11)
    
    # test autoregressive generation
    forecast = model.generate_forecast(historical, features, n_steps=2)
    print(f"\nForecast shape: {forecast.shape}")  # (8, 2, 11) - predicts 2 steps ahead
    
    # test with different sequence length
    historical_3yr = torch.randn(batch_size, 3, 11)
    predictions_3yr = model(historical_3yr, features)
    print(f"\n3-year historical shape: {historical_3yr.shape}")
    print(f"3-year predictions shape: {predictions_3yr.shape}")  # (8, 3, 11)
    
    # test smaller model
    config_small = DecoderCrossAttention.get_default_config()
    config_small.d_model = 64
    config_small.nhead = 2
    config_small.num_layers = 1
    model_small = DecoderCrossAttention(config_small)
    
    pred_small = model_small(historical, features)
    print(f"\nSmall model predictions shape: {pred_small.shape}")
