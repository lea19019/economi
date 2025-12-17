"""
Full definition of Economic Encoder, all of it in this single file.
Transforms 5-year economic time series windows into dense embeddings.

Following minGPT's philosophy: small, clean, interpretable, educational.

References:
1) Anthropic's work on sparse autoencoders and mechanistic interpretability
2) Chaouch & Stengos (2025) - competition-poverty dynamics with 5-year lags
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F

from economi.utils import CfgNode as CN


class Encoder(nn.Module):
    """ Transformer Encoder for Economic Time Series """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 11        # 11 economic features (HHI, poverty, GDP, etc.)
        C.d_model = 128         # embedding dimension
        C.nhead = 4             # number of attention heads
        C.num_layers = 2        # number of transformer layers
        C.dim_feedforward = 512 # feedforward dimension (4x d_model)
        C.dropout = 0.1
        C.max_seq_len = 5       # 5-year windows
        return C

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0, "d_model must be divisible by nhead"
        self.config = config
        
        # input projection: 11 features → d_model
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        
        # learnable positional encodings (one per timestep)
        # we use learned rather than sinusoidal since we have very few positions (5)
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len, config.d_model))
        
        # transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,  # input shape: (batch, seq, features)
            norm_first=False,  # post-norm (layer norm after residual, original transformer)
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers
        )
        
        # apply special scaled init to the residual projections
        # following GPT-2 paper recommendation
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('out_proj.weight'):  # output projection in transformer
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.num_layers))
        
        # report number of parameters
        n_params = sum(p.numel() for p in self.parameters())
        print("number of parameters: %.2fM" % (n_params/1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Parameter):
            torch.nn.init.normal_(module, std=0.02)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_dim) 
               e.g. (32, 5, 11) for 32 samples of 5-year windows with 11 features
        
        Returns:
            embedding: (batch_size, d_model) - mean-pooled sequence representation
            projection: (batch_size, proj_dim) - L2-normalized projection for contrastive loss
        """
        batch_size, seq_len, _ = x.shape
        assert seq_len <= self.config.max_seq_len, f"sequence length {seq_len} exceeds max {self.config.max_seq_len}"
        
        # project input features to embedding dimension
        x = self.input_projection(x)  # (batch, seq, d_model)
        
        # add positional encoding (broadcast across batch)
        # no need for sinusoidal encoding since we have only 5 positions
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # transformer encoding (bidirectional attention)
        # no mask needed - we want full context for representation learning
        x = self.transformer(x)  # (batch, seq, d_model)
        
        # mean pooling over sequence dimension to get fixed-size embedding
        # this is common in sentence transformers and contrastive learning
        embedding = x.mean(dim=1)  # (batch, d_model)

        return embedding

    @torch.no_grad()
    def get_attention_weights(self, x):
        """
        Extract attention weights for interpretability analysis.
        Used to visualize which timesteps the model attends to (expect t-5 peak).
        
        Args:
            x: (batch_size, seq_len, input_dim)
        
        Returns:
            attention_weights: list of (batch, nhead, seq_len, seq_len) tensors,
                             one per transformer layer
        """
        # This is a simplified version - PyTorch's TransformerEncoder doesn't
        # expose attention weights by default. For full analysis, use custom implementation
        # or hook into attention modules. See analysis/attention.py for complete version.
        raise NotImplementedError(
            "Attention weight extraction requires custom transformer or hooks. "
            "See src/analysis/attention.py for implementation."
        )
