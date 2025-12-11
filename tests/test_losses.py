from economi._old._losses import NTXentLoss
import torch
import torch.nn.functional as F

if __name__ == '__main__':
    # create loss function
    config = NTXentLoss.get_default_config()
    criterion = NTXentLoss(config)
    
    # create dummy normalized projections
    batch_size = 8
    proj_dim = 64
    
    z1 = torch.randn(batch_size, proj_dim)
    z1 = F.normalize(z1, dim=1)  # L2 normalize
    
    z2 = torch.randn(batch_size, proj_dim)
    z2 = F.normalize(z2, dim=1)
    
    # compute loss
    loss = criterion(z1, z2)
    
    print(f"Batch size: {batch_size}")
    print(f"Projection dim: {proj_dim}")
    print(f"Temperature: {config.temperature}")
    print(f"Loss: {loss.item():.4f}")
    
    # test that similar vectors have lower loss
    z1_similar = z1 + torch.randn_like(z1) * 0.01  # add tiny noise
    z1_similar = F.normalize(z1_similar, dim=1)
    
    loss_similar = criterion(z1, z1_similar)
    print(f"\nLoss with similar pairs: {loss_similar.item():.4f}")
    print(f"  (should be lower than random: {loss.item():.4f})")
    
    # test with different temperatures
    print("\nTemperature effects:")
    for temp in [0.01, 0.05, 0.1, 0.5, 1.0]:
        config_temp = NTXentLoss.get_default_config()
        config_temp.temperature = temp
        criterion_temp = NTXentLoss(config_temp)
        loss_temp = criterion_temp(z1, z2)
        print(f"  τ={temp:.2f}: loss={loss_temp.item():.4f}")
