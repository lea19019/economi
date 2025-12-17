"""
Loss functions for contrastive learning and sparse autoencoders.
All losses in this single file.

References:
1) SimCLR (Chen et al., 2020) - NT-Xent contrastive loss
2) Anthropic's sparse autoencoders - L1 sparsity penalty
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from economi.utils import CfgNode as CN


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent).
    
    Used in SimCLR for contrastive learning. Pulls together positive pairs
    (two augmentations of same sample) while pushing apart negative pairs
    (different samples) on the unit hypersphere.
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.temperature = 0.15  # lower = harder negatives (typical: 0.05-0.1)
        return C

    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, z1, z2):
        """
        Compute NT-Xent loss between two sets of projections.
        
        Args:
            z1: (batch, proj_dim) - projections from first augmentation (L2 normalized)
            z2: (batch, proj_dim) - projections from second augmentation (L2 normalized)
        
        Returns:
            loss: scalar
        
        How it works:
        - For each sample i, positive pair is (z1[i], z2[i])
        - Negatives are all other samples in the batch
        - Loss = -log(exp(sim(z1[i], z2[i])) / sum_j exp(sim(z1[i], z[j])))
        """
        batch_size = z1.shape[0]
        device = z1.device
        
        # concatenate z1 and z2 to form (2*batch, proj_dim)
        z = torch.cat([z1, z2], dim=0) # cat function takes the tensors and given the specified dim it will merge them
        
        # compute pairwise cosine similarity (z is already normalized)
        # sim[i,j] = z[i] · z[j] / temperature
        sim_matrix = torch.mm(z, z.t()) / self.config.temperature
        # shape: (2*batch, 2*batch)
        
        # mask out self-similarities (diagonal)
        # we don't want to compare a sample with itself
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device) # This will create a 2*batch_size x 2*batch_size identity matrix
        sim_matrix = sim_matrix.masked_fill(mask, -1e9)
        
        # create labels for positive pairs
        # for z1[i], the positive is z2[i] which is at position i+batch
        # for z2[i], the positive is z1[i] which is at position i
        labels = torch.cat([
            torch.arange(batch_size, 2*batch_size, device=device),  # z1's positives
            torch.arange(0, batch_size, device=device)              # z2's positives
        ])
        
        # cross-entropy loss
        # this is equivalent to the log-sum-exp formulation in the paper
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss

