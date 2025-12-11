"""
Economic Decoder for forecasting year 5 from years 1-4 + sparse features.
All implementation in this single file.

The decoder validates that sparse features capture predictive information:
if interpretation is meaningful, it should help forecasting.

References:
1) Transformer architecture (Vaswani et al., 2017)
2) Economic forecasting with neural networks
3) Chaouch & Stengos (2025) - 5-year lag validation
"""

import torch
import torch.nn as nn
import math
from torch.nn import functional as F

from economi.utils import CfgNode as CN


class DecoderCrossAttention(nn.Module):
    """ Forecasting Decoder using Sparse Features """

    @staticmethod
    def get_default_config():
        C = CN()
        C.input_dim = 11        # 11 economic features
        C.sparse_dim = 512      # SAE sparse feature dimension
        C.d_model = 128         # embedding dimension
        C.nhead = 4             # attention heads
        C.num_layers = 2        # decoder layers
        C.dim_feedforward = 512 # feedforward dimension
        C.dropout = 0.1
        C.max_seq_len = 5       # 5-year windows
        return C

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # project sparse features to d_model (these become the "memory" context)
        # sparse features encode what the encoder learned about competition-poverty dynamics
        self.feature_projection = nn.Linear(config.sparse_dim, config.d_model)
        
        # project input economic data to d_model
        self.input_projection = nn.Linear(config.input_dim, config.d_model)
        
        # learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len, config.d_model))
        
        # transformer decoder layers
        # decoder attends to sparse features (memory) and autoregressively predicts sequence
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,
        )
        
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.num_layers
        )
        
        # output projection: d_model → 11 features (poverty, GDP, HHI, etc.)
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

    def forward(self, historical_data, sparse_features):
        """
        Forecast future years using historical data and sparse features.
        
        Args:
            historical_data: (batch, seq_len, input_dim) - years 1-4
            sparse_features: (batch, sparse_dim) - from SAE decomposition
        
        Returns:
            predictions: (batch, seq_len, input_dim) - forecasted years
        
        Example:
            Input: years 1-4 of (poverty, GDP, HHI, ...)
            Output: predicted years 2-5 (or just year 5)
            
        The sparse features provide context about competition regimes, lag structures,
        and country-specific patterns learned by the encoder.
        """
        batch_size, seq_len, _ = historical_data.shape
        
        # project historical data to embedding space
        tgt = self.input_projection(historical_data)  # (batch, seq_len, d_model)
        
        # add positional encoding
        tgt = tgt + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # project sparse features to create memory context
        # memory represents high-level patterns: "this is a low-MCAP country in post-2010"
        memory = self.feature_projection(sparse_features)  # (batch, d_model)
        memory = memory.unsqueeze(1)  # (batch, 1, d_model) - single "token" of context
        
        # create causal mask to prevent future peeking
        # position i can only attend to positions <= i
        tgt_mask = self._generate_square_subsequent_mask(seq_len).to(tgt.device)
        
        # apply transformer decoder
        # tgt: what we're predicting from (historical sequence)
        # memory: context from sparse features (what encoder learned)
        # decoder uses:
        #   1. masked self-attention on tgt (past timesteps only)
        #   2. cross-attention to memory (sparse features)
        #   3. feedforward network
        output = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
        )  # (batch, seq_len, d_model)
        
        # project to output space (11 economic features)
        predictions = self.output_projection(output)  # (batch, seq_len, input_dim)
        
        return predictions

    def _generate_square_subsequent_mask(self, sz):
        """
        Generate causal mask for autoregressive decoding.
        Prevents position i from attending to positions > i.
        
        Args:
            sz: sequence length
        
        Returns:
            mask: (sz, sz) with -inf on upper triangle
        
        Example for sz=4:
            [[0, -inf, -inf, -inf],   # pos 0 sees only itself
             [0,    0, -inf, -inf],   # pos 1 sees 0,1
             [0,    0,    0, -inf],   # pos 2 sees 0,1,2
             [0,    0,    0,    0]]   # pos 3 sees all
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
        
        Note: For year-5 prediction, typically we input years 1-4 and predict year 5 directly
        rather than autoregressively. This method is for multi-step forecasting.
        """
        batch_size = historical_data.shape[0]
        
        # start with historical data
        context = historical_data.clone()
        predictions = []
        
        for step in range(n_steps):
            # predict next step given context
            pred = self.forward(context, sparse_features)  # (batch, seq_len, input_dim)
            next_pred = pred[:, -1:, :]  # (batch, 1, input_dim) - last position
            
            predictions.append(next_pred)
            
            # append prediction to context for next iteration
            context = torch.cat([context, next_pred], dim=1)  # (batch, seq_len+1, input_dim)
        
        # concatenate all predictions
        forecast = torch.cat(predictions, dim=1)  # (batch, n_steps, input_dim)
        
        return forecast


# -----------------------------------------------------------------------------
# Custom Implementation (Educational)
# -----------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head masked self-attention for decoder.
    Same as encoder attention but with causal mask.
    """

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0
        
        self.d_model = config.d_model
        self.nhead = config.nhead
        self.d_k = config.d_model // config.nhead
        
        # key, query, value projections for all heads
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model)
        # output projection
        self.c_proj = nn.Linear(config.d_model, config.d_model)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # causal mask to ensure attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
                                     .view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality
        
        # calculate query, key, values for all heads in batch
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


class CrossAttention(nn.Module):
    """
    Cross-attention: Query from decoder, Key/Value from memory (sparse features).
    This is how the decoder conditions on the encoder's sparse features.
    """

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.nhead == 0
        
        self.d_model = config.d_model
        self.nhead = config.nhead
        self.d_k = config.d_model // config.nhead
        
        # query from decoder, key/value from memory
        self.W_q = nn.Linear(config.d_model, config.d_model)
        self.W_kv = nn.Linear(config.d_model, 2 * config.d_model)
        self.c_proj = nn.Linear(config.d_model, config.d_model)
        
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, memory):
        """
        Args:
            x: (batch, tgt_len, d_model) - decoder queries
            memory: (batch, src_len, d_model) - encoder memory (sparse features)
        
        Returns:
            output: (batch, tgt_len, d_model)
        """
        B, T, C = x.size()
        _, S, _ = memory.size()  # source length
        
        # query from decoder
        q = self.W_q(x).view(B, T, self.nhead, self.d_k).transpose(1, 2)
        
        # key and value from memory
        k, v = self.W_kv(memory).split(self.d_model, dim=2)
        k = k.view(B, S, self.nhead, self.d_k).transpose(1, 2)
        v = v.view(B, S, self.nhead, self.d_k).transpose(1, 2)
        
        # attention: (B, nh, T, hs) x (B, nh, hs, S) -> (B, nh, T, S)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, S) x (B, nh, S, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class DecoderBlock(nn.Module):
    """ 
    One Transformer Decoder Block with:
    1. Masked self-attention (causal)
    2. Cross-attention to memory
    3. Feed-forward network
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.self_attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.cross_attn = CrossAttention(config)
        self.ln_3 = nn.LayerNorm(config.d_model)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.d_model, config.dim_feedforward),
            c_proj  = nn.Linear(config.dim_feedforward, config.d_model),
            act     = nn.GELU(),
            dropout = nn.Dropout(config.dropout),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

    def forward(self, x, memory):
        """
        Args:
            x: (batch, seq_len, d_model) - decoder input
            memory: (batch, mem_len, d_model) - encoder memory
        
        Returns:
            x: (batch, seq_len, d_model)
        """
        # masked self-attention
        x = x + self.self_attn(self.ln_1(x))
        # cross-attention to memory
        x = x + self.cross_attn(self.ln_2(x), memory)
        # feed-forward
        x = x + self.mlpf(self.ln_3(x))
        return x


class DecoderCustom(nn.Module):
    """
    Full custom decoder implementation showing all internals.
    Use this to understand how decoder attention works.
    Same functionality as Decoder but with explicit building blocks.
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
        self.pos_encoding = nn.Parameter(torch.randn(config.max_seq_len, config.d_model))
        
        # decoder blocks
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_layers)])
        
        # final layer norm
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # output projection
        self.output_projection = nn.Linear(config.d_model, config.input_dim)
        
        # init weights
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

    def forward(self, historical_data, sparse_features, return_attention=False):
        """
        Args:
            historical_data: (batch, seq_len, input_dim)
            sparse_features: (batch, sparse_dim)
            return_attention: if True, return attention patterns (for analysis)
        
        Returns:
            predictions: (batch, seq_len, input_dim)
            attention_patterns: optional dict with self_attn and cross_attn weights
        """
        batch_size, seq_len, _ = historical_data.shape
        
        # project inputs
        tgt = self.input_projection(historical_data)
        tgt = tgt + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # project sparse features to memory
        memory = self.feature_projection(sparse_features)
        memory = memory.unsqueeze(1)  # (batch, 1, d_model)
        
        # forward through decoder blocks
        for block in self.blocks:
            tgt = block(tgt, memory)
        
        # final layer norm
        tgt = self.ln_f(tgt)
        
        # output projection
        predictions = self.output_projection(tgt)
        
        return predictions

    @torch.no_grad()
    def generate_forecast(self, historical_data, sparse_features, n_steps=1):
        """
        Autoregressively generate future forecasts.
        Same as Decoder.generate_forecast but with custom implementation.
        """
        batch_size = historical_data.shape[0]
        context = historical_data.clone()
        predictions = []
        
        for step in range(n_steps):
            pred = self.forward(context, sparse_features)
            next_pred = pred[:, -1:, :]
            predictions.append(next_pred)
            context = torch.cat([context, next_pred], dim=1)
        
        forecast = torch.cat(predictions, dim=1)
        return forecast
