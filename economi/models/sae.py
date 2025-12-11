"""
Sparse Autoencoder (SAE) for decomposing encoder embeddings into interpretable features.
All implementation in this single file.

Following Anthropic's approach to mechanistic interpretability:
- Sparse overcomplete dictionary (4x-8x expansion)
- L1 penalty to encourage sparsity (10-20% activation)
- ReLU activation for monosemanticity
- Tied weights (optional) for efficiency

References:
1) Anthropic's dictionary learning work (2023-2024)
2) Sparse coding and overcomplete dictionaries (Olshausen & Field, 1996)
3) Neural superposition hypothesis
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

from economi.utils import CfgNode as CN


class SparseAutoencoder(nn.Module):
    """ Sparse Autoencoder for Feature Decomposition """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 128       # encoder embedding dimension
        C.hidden_dim = 512      # number of sparse features (4x expansion)
        C.tied_weights = True   # tie encoder/decoder weights (transpose)
        C.l1_coeff = 1e-3       # L1 penalty coefficient (tune this!)
        return C

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # encoder: input_dim → hidden_dim (no bias for true "off" state)
        # bias would prevent features from being truly zero
        self.encoder = nn.Linear(config.input_dim, config.hidden_dim, bias=False)
        
        # decoder: hidden_dim → input_dim
        if config.tied_weights:
            # decoder is transpose of encoder (fewer parameters, faster, often better)
            # decoder(h) = encoder.weight.T @ h + decoder_bias
            self.decoder = None
        else:
            self.decoder = nn.Linear(config.hidden_dim, config.input_dim, bias=False)
        
        # decoder bias (separate from encoder - allows centering)
        # this represents the "mean" embedding that features deviate from
        self.decoder_bias = nn.Parameter(torch.zeros(config.input_dim))
        
        self.apply(self._init_weights)
        
        # normalize encoder columns to unit norm (helps with sparsity)
        # each feature detector should have similar magnitude
        with torch.no_grad():
            self.encoder.weight.data = F.normalize(self.encoder.weight.data, dim=0)
        
        # report number of parameters
        n_params = sum(p.numel() for p in self.parameters())
        print("number of parameters: %.2fM" % (n_params/1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Xavier initialization: variance scales with fan-in and fan-out
            torch.nn.init.xavier_uniform_(module.weight)

    def encode(self, x):
        """
        Encode embeddings to sparse features.
        
        Args:
            x: (batch, input_dim) - encoder embeddings
        
        Returns:
            features: (batch, hidden_dim) - sparse feature activations
        """
        # linear transformation
        h = self.encoder(x)
        
        # ReLU for sparsity: negative values become 0
        # this is what makes features "sparse" and encourages monosemanticity
        # (each feature represents one thing, not a blend)
        features = F.relu(h)
        
        return features

    def decode(self, features):
        """
        Decode sparse features back to embeddings.
        
        Args:
            features: (batch, hidden_dim) - sparse feature activations
        
        Returns:
            reconstruction: (batch, input_dim) - reconstructed embeddings
        """
        if self.config.tied_weights:
            # use transposed encoder weights
            reconstruction = F.linear(features, self.encoder.weight.t(), self.decoder_bias)
        else:
            reconstruction = self.decoder(features) + self.decoder_bias
        
        return reconstruction

    def forward(self, x):
        """
        Full forward pass: encode → decode
        
        Args:
            x: (batch, input_dim) - encoder embeddings
        
        Returns:
            reconstruction: (batch, input_dim)
            features: (batch, hidden_dim) - sparse feature activations
            loss_dict: dictionary with reconstruction loss and sparsity metrics
        """
        # encode to sparse features
        features = self.encode(x)
        
        # decode back to embedding space
        reconstruction = self.decode(features)
        
        # compute losses
        # 1) reconstruction loss (MSE): how well can we reconstruct?
        recon_loss = F.mse_loss(reconstruction, x)
        
        # 2) L1 sparsity penalty: encourage most features to be zero
        # this is the key to interpretability - we want 10-20% features active
        l1_loss = self.config.l1_coeff * features.abs().mean()
        
        # total loss
        total_loss = recon_loss + l1_loss
        
        # compute sparsity metrics (for monitoring)
        with torch.no_grad():
            # L0 sparsity: percentage of non-zero features
            l0_sparsity = (features > 0).float().mean().item()
            
            # dead features: features that are never active
            # (we'll track this over batches in training)
            # here we just check this batch
            active_features = (features > 0).any(dim=0).float().mean().item()
        
        loss_dict = {
            'total': total_loss,
            'recon': recon_loss.item(),
            'l1': l1_loss.item(),
            'l0_sparsity': l0_sparsity,  # target: 0.1-0.2
            'active_features': active_features,  # target: >0.95 (few dead)
        }
        
        return reconstruction, features, loss_dict

    @torch.no_grad()
    def get_feature_importance(self, embeddings):
        """
        Compute feature importance scores for a set of embeddings.
        Used during interpretation phase to find most important features.
        
        Args:
            embeddings: (n_samples, input_dim) - encoder embeddings
        
        Returns:
            importance: (hidden_dim,) - mean activation per feature
            frequency: (hidden_dim,) - how often each feature is active
        """
        features = self.encode(embeddings)
        
        # importance: mean activation magnitude
        importance = features.mean(dim=0)
        
        # frequency: how often is feature > 0?
        frequency = (features > 0).float().mean(dim=0)
        
        return importance, frequency

