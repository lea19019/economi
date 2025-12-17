"""
Full definition of Economic Encoder, all of it in this single file.
Transforms 5-year economic time series windows into dense embeddings.

Following minGPT's philosophy: small, clean, interpretable, educational.

References:
1) Anthropic's work on sparse autoencoders and mechanistic interpretability
2) SimCLR contrastive learning (Chen et al., 2020)
3) Chaouch & Stengos (2025) - competition-poverty dynamics with 5-year lags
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
        C.proj_dim = 64         # projection head output (for contrastive loss)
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
        
        # projection head for contrastive learning
        # two-layer MLP: d_model → d_model → proj_dim
        # this head is discarded after contrastive pretraining
        self.projection = nn.ModuleDict(dict(
            fc1 = nn.Linear(config.d_model, config.d_model),
            act = nn.ReLU(),
            fc2 = nn.Linear(config.d_model, config.proj_dim),
        ))
        proj_head = self.projection
        self.proj_forward = lambda x: F.normalize(proj_head['fc2'](proj_head['act'](proj_head['fc1'](x))), dim=1)
        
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
        
        # project to lower dimension and normalize for contrastive loss
        # L2 normalization is critical: puts all samples on unit hypersphere
        projection = self.proj_forward(embedding)  # (batch, proj_dim), normalized
        
        return embedding, projection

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

# -----------------------------------------------------------------------------
# Custom Implementation (Educational)
# -----------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism.
    This is what happens inside nn.TransformerEncoderLayer.
    """

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0, "d_model must be divisible by nhead"
        
        self.d_model = config.d_model
        self.nhead = config.nhead
        self.d_k = config.d_model // config.nhead  # dimension per head
        
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model)
        # output projection
        self.c_proj = nn.Linear(config.d_model, config.d_model)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            output: (batch, seq_len, d_model)
            attention_weights: (batch, nhead, seq_len, seq_len)
        """
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality
        
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        k = k.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        
        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # no mask needed for encoder (bidirectional attention)
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        
        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y, att


class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.d_model, config.dim_feedforward),
            c_proj  = nn.Linear(config.dim_feedforward, config.d_model),
            act     = nn.GELU(),
            dropout = nn.Dropout(config.dropout),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))  # MLP forward

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            x: (batch, seq_len, d_model)
            attention_weights: (batch, nhead, seq_len, seq_len)
        """
        attn_out, attn_weights = self.attn(self.ln_1(x))
        x = x + attn_out
        x = x + self.mlpf(self.ln_2(x))
        return x, attn_weights


class EncoderCustom(nn.Module):
    """
    Full custom implementation showing all internals.
    Use this to understand how transformers work.
    Same functionality as Encoder but with explicit building blocks.
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 11
        C.d_model = 128
        C.nhead = 4
        C.num_layers = 2
        C.dim_feedforward = 512
        C.dropout = 0.1
        C.max_seq_len = 5
        C.proj_dim = 64
        return C

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0
        self.config = config
        
        # input projection
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        
        # positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len, config.d_model))
        
        # transformer blocks
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        
        # final layer norm
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # projection head
        self.projection = nn.ModuleDict(dict(
            fc1 = nn.Linear(config.d_model, config.d_model),
            act = nn.ReLU(),
            fc2 = nn.Linear(config.d_model, config.proj_dim),
        ))
        p = self.projection
        self.proj_forward = lambda x: F.normalize(p.fc2(p.act(p.fc1(x))), dim=1)
        
        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.num_layers))
        
        # report number of parameters
        n_params = sum(p.numel() for p in self.parameters())
        print("number of parameters: %.2fM" % (n_params/1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, x, return_attention=False):
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            return_attention: if True, return attention weights from all layers
        
        Returns:
            embedding: (batch_size, d_model)
            projection: (batch_size, proj_dim)
            attention_weights: list of (batch, nhead, seq_len, seq_len) if return_attention=True
        """
        batch_size, seq_len, _ = x.shape
        assert seq_len <= self.config.max_seq_len
        
        # input projection
        x = self.input_projection(x)  # (batch, seq, d_model)
        
        # add positional encoding
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # forward through transformer blocks
        attention_weights_list = []
        for block in self.blocks:
            x, attn_weights = block(x)
            if return_attention:
                attention_weights_list.append(attn_weights)
        
        # final layer norm
        x = self.ln_f(x)
        
        # mean pooling
        embedding = x.mean(dim=1)  # (batch, d_model)
        
        # projection head
        projection = self.proj_forward(embedding)  # (batch, proj_dim), normalized
        
        if return_attention:
            return embedding, projection, attention_weights_list
        
        return embedding, projection
