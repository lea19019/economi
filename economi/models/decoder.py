"""
Economic Decoder using sparse features as context token.
All implementation in this single file.

Instead of cross-attention, sparse features are prepended to the sequence
as a context token, then standard causal self-attention is used.

"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F

from economi.utils import CfgNode as CN


class Decoder(nn.Module):
    """ 
    Simplified Forecasting Decoder.
    Treats sparse features as a context token prepended to the sequence.
    Uses only self-attention (no cross-attention needed).
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 11        # 11 economic features
        C.sparse_dim = 512      # SAE sparse feature dimension
        C.d_model = 128         # embedding dimension
        C.nhead = 4             # attention heads
        C.num_layers = 2        # transformer layers
        C.dim_feedforward = 512 # feedforward dimension
        C.dropout = 0.1
        C.max_seq_len = 5       # 5-year windows (4 historical + 1 context)
        return C

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # project sparse features to d_model (becomes context token)
        self.feature_projection = nn.Linear(config.sparse_dim, config.d_model)
        
        # project input economic data to d_model
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        
        # positional encoding (need max_seq_len+1 for context token)
        # Position 0: context token (sparse features)
        # Positions 1-4: historical years
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len + 1, config.d_model))
        
        # transformer encoder with causal masking
        # we use "encoder" architecture but with causal mask for autoregressive prediction
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers
        )
        
        # output projection: d_model → 11 features
        self.output_projection = nn.Linear(config.d_model, config.input_dim)
        
        self.apply(self._init_weights)
        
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

    def forward(self, historical_data, sparse_features):
        """
        Forecast future years using historical data and sparse features.
        
        Args:
            historical_data: (batch, seq_len, input_dim) - years 1-4
            sparse_features: (batch, sparse_dim) - from SAE decomposition
        
        Returns:
            predictions: (batch, seq_len, input_dim) - forecasted years
        
        How it works:
            1. Project sparse features → context token
            2. Project historical data → embedded sequence
            3. Concatenate: [context, year1, year2, year3, year4]
            4. Add positional encoding
            5. Apply causal self-attention (each position sees context + previous years)
            6. Remove context token from output
            7. Project to predictions
        
        Example attention pattern for year4:
            year4 can attend to: [context✓, year1✓, year2✓, year3✓, year4✓]
            year3 can attend to: [context✓, year1✓, year2✓, year3✓, year4✗]
            year2 can attend to: [context✓, year1✓, year2✓, year3✗, year4✗]
            ...
        """
        batch_size, seq_len, _ = historical_data.shape
        
        # project historical data to embedding space
        tgt = self.input_projection(historical_data)  # (batch, seq_len, d_model)
        
        # project sparse features to create context token
        # this represents the high-level patterns learned by encoder+SAE
        context = self.feature_projection(sparse_features)  # (batch, d_model)
        context = context.unsqueeze(1)  # (batch, 1, d_model)
        
        # concatenate context token at the beginning
        # sequence becomes: [context, year1, year2, year3, year4]
        x = torch.cat([context, tgt], dim=1)  # (batch, seq_len+1, d_model)
        
        # add positional encoding
        # position 0 = context token
        # positions 1-4 = historical years
        x = x + self.pos_encoding[:seq_len+1].unsqueeze(0)
        
        # create causal mask to prevent future peeking
        # each position can attend to context + previous positions
        mask = self._generate_causal_mask(seq_len + 1).to(x.device)
        
        # apply transformer with causal masking
        # this is just self-attention, but each position can see the context token
        x = self.transformer(x, mask=mask)  # (batch, seq_len+1, d_model)
        
        # remove context token from output
        # we only want predictions for the historical years
        x = x[:, 1:, :]  # (batch, seq_len, d_model)
        
        # project to output space (11 economic features)
        predictions = self.output_projection(x)  # (batch, seq_len, input_dim)
        
        return predictions

    def _generate_causal_mask(self, sz):
        """
        Generate causal mask for autoregressive decoding.
        Prevents position i from attending to positions > i.
        All positions can attend to position 0 (context token).
        
        Args:
            sz: sequence length (including context token)
        
        Returns:
            mask: (sz, sz) with -inf on upper triangle
        
        Example for sz=5 (context + 4 years):
            [[  0, -inf, -inf, -inf, -inf],   # context sees only itself
             [  0,    0, -inf, -inf, -inf],   # year1 sees context + year1
             [  0,    0,    0, -inf, -inf],   # year2 sees context + year1-2
             [  0,    0,    0,    0, -inf],   # year3 sees context + year1-3
             [  0,    0,    0,    0,    0]]   # year4 sees context + year1-4
        """
        mask = torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)
        return mask

    @torch.no_grad()
    def generate_forecast(self, historical_data, sparse_features, n_steps=1):
        """
        Autoregressively generate future forecasts.
        
        Args:
            historical_data: (batch, seq_len, input_dim) - observed years
            sparse_features: (batch, sparse_dim) - from SAE
            n_steps: how many steps into the future to forecast
        
        Returns:
            forecast: (batch, n_steps, input_dim) - predicted future years
        
        Example:
            Input: years 1-4
            Output: predicted year 5 (n_steps=1)
            
        For multi-step:
            Input: years 1-4
            Step 1: predict year 5
            Step 2: use years 2-5 to predict year 6
            Step 3: use years 3-6 to predict year 7
            ...
        """
        self.eval()  # set to evaluation mode
        
        batch_size = historical_data.shape[0]
        
        # start with historical data
        context = historical_data.clone()
        predictions = []
        
        for step in range(n_steps):
            # predict next step given current context
            pred = self.forward(context, sparse_features)  # (batch, seq_len, input_dim)
            next_pred = pred[:, -1:, :]  # (batch, 1, input_dim) - last timestep
            
            predictions.append(next_pred)
            
            # append prediction to context for next iteration
            # maintain window of last 4 years (or seq_len years)
            context = torch.cat([context, next_pred], dim=1)  # (batch, seq_len+1, input_dim)
            
            # keep only last seq_len timesteps (sliding window)
            if context.shape[1] > self.config.max_seq_len:
                context = context[:, -self.config.max_seq_len:, :]
        
        # concatenate all predictions
        forecast = torch.cat(predictions, dim=1)  # (batch, n_steps, input_dim)
        
        return forecast

# -----------------------------------------------------------------------------
# Custom Implementation (Educational)
# Shows exactly what's happening inside
# -----------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Causal self-attention from minGPT.
    Each position attends to previous positions (and context token at position 0).
    """

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0
        
        self.d_model = config.d_model
        self.nhead = config.nhead
        
        # key, query, value projections for all heads
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model)
        # output projection
        self.c_proj = nn.Linear(config.d_model, config.d_model)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # causal mask
        self.register_buffer("bias", torch.tril(torch.ones(config.max_seq_len + 1, config.max_seq_len + 1))
                                     .view(1, 1, config.max_seq_len + 1, config.max_seq_len + 1))

    def forward(self, x):
        B, T, C = x.size()  # batch, sequence length, embedding dim
        
        # calculate query, key, values for all heads
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        k = k.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.nhead, C // self.nhead).transpose(1, 2)  # (B, nh, T, hs)
        
        # causal self-attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class Block(nn.Module):
    """ Transformer block with causal self-attention """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.d_model, config.dim_feedforward),
            c_proj  = nn.Linear(config.dim_feedforward, config.d_model),
            act     = nn.GELU(),
            dropout = nn.Dropout(config.dropout),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlpf(self.ln_2(x))
        return x


class DecoderSimpleCustom(nn.Module):
    """
    Custom implementation showing all internals.
    Same as DecoderSimple but with explicit building blocks.
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 11
        C.sparse_dim = 512
        C.d_model = 128
        C.nhead = 4
        C.num_layers = 2
        C.dim_feedforward = 512
        C.dropout = 0.1
        C.max_seq_len = 5
        return C

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # projections
        self.feature_projection = nn.Linear(config.sparse_dim, config.d_model)
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len + 1, config.d_model))
        
        # transformer blocks (minGPT style)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        
        # final layer norm
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # output projection
        self.output_projection = nn.Linear(config.d_model, config.input_dim)
        
        # init weights
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.num_layers))
        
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

    def forward(self, historical_data, sparse_features):
        batch_size, seq_len, _ = historical_data.shape
        
        # project inputs
        tgt = self.input_projection(historical_data)
        context = self.feature_projection(sparse_features).unsqueeze(1)
        
        # concatenate
        x = torch.cat([context, tgt], dim=1)
        
        # add positional encoding
        x = x + self.pos_encoding[:seq_len+1].unsqueeze(0)
        
        # forward through blocks
        for block in self.blocks:
            x = block(x)
        
        # final layer norm
        x = self.ln_f(x)
        
        # remove context token
        x = x[:, 1:, :]
        
        # output projection
        predictions = self.output_projection(x)
        
        return predictions

    @torch.no_grad()
    def generate_forecast(self, historical_data, sparse_features, n_steps=1):
        """Same as DecoderSimple.generate_forecast"""
        self.eval()
        batch_size = historical_data.shape[0]
        context = historical_data.clone()
        predictions = []
        
        for step in range(n_steps):
            pred = self.forward(context, sparse_features)
            next_pred = pred[:, -1:, :]
            predictions.append(next_pred)
            context = torch.cat([context, next_pred], dim=1)
            if context.shape[1] > self.config.max_seq_len:
                context = context[:, -self.config.max_seq_len:, :]
        
        forecast = torch.cat(predictions, dim=1)
        return forecast

