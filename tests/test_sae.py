from economi.models import SparseAutoencoder
import torch


if __name__ == '__main__':
    # create a model
    config = SparseAutoencoder.get_default_config()
    model = SparseAutoencoder(config)
    
    # create dummy embeddings: 64 samples, 128 dims
    batch_size = 64
    x = torch.randn(batch_size, 128)
    
    # forward pass
    reconstruction, features, loss_dict = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Features shape: {features.shape}")  # (64, 512)
    print(f"Reconstruction shape: {reconstruction.shape}")  # (64, 128)
    print(f"\nLosses:")
    for k, v in loss_dict.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
    
    # test that tied weights work correctly
    config_tied = SparseAutoencoder.get_default_config()
    config_tied.tied_weights = True
    model_tied = SparseAutoencoder(config_tied)
    
    config_untied = SparseAutoencoder.get_default_config()
    config_untied.tied_weights = False
    model_untied = SparseAutoencoder(config_untied)
    
    # count parameters
    n_tied = sum(p.numel() for p in model_tied.parameters())
    n_untied = sum(p.numel() for p in model_untied.parameters())
    print(f"\nParameter count (tied): {n_tied:,}")
    print(f"Parameter count (untied): {n_untied:,}")
    print(f"Savings: {n_untied - n_tied:,} parameters ({100*(n_untied-n_tied)/n_untied:.1f}%)")
    
    # test feature importance
    large_batch = torch.randn(1000, 128)
    importance, frequency = model.get_feature_importance(large_batch)
    print(f"\nFeature statistics:")
    print(f"  Mean importance: {importance.mean():.4f} ± {importance.std():.4f}")
    print(f"  Mean frequency: {frequency.mean():.4f} ± {frequency.std():.4f}")
    print(f"  Active features: {(frequency > 0).sum().item()}/{config.hidden_dim}")
