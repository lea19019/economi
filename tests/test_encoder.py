from economi.models.encoder import Encoder
import torch


if __name__ == '__main__':
    # create a model
    config = Encoder.get_default_config()
    model = Encoder(config)
    
    # create dummy input: 8 samples, 5 years, 11 features
    batch_size = 8
    x = torch.randn(batch_size, 5, 11)
    
    # forward pass
    embedding, projection = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Embedding shape: {embedding.shape}")  # (8, 128)
    print(f"Projection shape: {projection.shape}")  # (8, 64)
    
    # verify projection is normalized
    norms = projection.norm(dim=1)
    print(f"Projection normalized: {torch.allclose(norms, torch.ones(batch_size), atol=1e-5)}")
    print(f"Projection norms: {norms}")
    
    # test config override
    config_small = Encoder.get_default_config()
    config_small.d_model = 64
    config_small.nhead = 2
    config_small.num_layers = 1
    model_small = Encoder(config_small)
    
    embedding_small, _ = model_small(x)
    print(f"\nSmall model embedding shape: {embedding_small.shape}")  # (8, 64)
