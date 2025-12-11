"""
Attention pattern analyzer for economic decoder.

Extracts and analyzes temporal attention to understand which historical years
the decoder focuses on. Uses gradient-based attribution to measure importance
of each timestep.

Usage:
    from economi.analysis.attention import AttentionAnalyzer
    
    analyzer = AttentionAnalyzer(decoder, encoder, sae, device)
    attention_patterns = analyzer.analyze_dataset(dataset)
    metrics = analyzer.compute_lag_metrics(attention_patterns)
"""

import torch
import numpy as np
from torch.utils.data import DataLoader


class AttentionAnalyzer:
    """
    Analyzes temporal attention patterns in decoder.
    
    Uses gradient-based attribution to measure which historical years
    the model focuses on when making predictions. Helps interpret the
    learned lag structure.
    """
    
    def __init__(self, decoder, encoder, sae, device):
        """
        Args:
            decoder: EconomicDecoder model
            encoder: EconomicEncoder model
            sae: SparseAutoencoder model
            device: torch device
        """
        self.decoder = decoder
        self.encoder = encoder
        self.sae = sae
        self.device = device
        
        # Set to eval mode
        self.decoder.eval()
        self.encoder.eval()
        self.sae.eval()
    
    def compute_attribution(self, historical, sparse_features):
        """
        Compute gradient-based attribution for historical timesteps.
        
        Measures how much each historical year contributes to the prediction
        by computing gradients of output w.r.t. inputs.
        
        Args:
            historical: (batch, seq_len, n_features)
            sparse_features: (batch, n_sparse)
        
        Returns:
            attribution: (batch, seq_len) normalized attribution weights
        """
        historical = historical.clone().requires_grad_(True)
        
        # Forward pass
        predictions = self.decoder(historical, sparse_features)
        
        # Backward pass to get gradients
        # Use mean of prediction as scalar loss
        loss = predictions.mean()
        loss.backward()
        
        # Attribution: magnitude of gradient per timestep
        # (batch, seq_len, n_features) -> (batch, seq_len)
        attribution = historical.grad.abs().mean(dim=-1)
        
        # Normalize per sample
        attribution = attribution / (attribution.sum(dim=-1, keepdim=True) + 1e-8)
        
        return attribution.detach()
    
    def analyze_batch(self, window, metadata):
        """
        Analyze attention patterns for a batch of windows.
        
        Args:
            window: (batch, 5, n_features) full window
            metadata: dict with 'cluster' key
        
        Returns:
            results: list of dicts with attention patterns per sample
        """
        with torch.no_grad():
            # Extract embeddings and sparse features
            embedding, _ = self.encoder(window)
            sparse_features = self.sae.encode(embedding)
        
        # Get historical portion (years 1-4)
        historical = window[:, :4, :]
        
        # Compute attribution
        attribution = self.compute_attribution(historical, sparse_features)
        
        # Package results
        results = []
        for i in range(len(window)):
            results.append({
                'attention': attribution[i].cpu().numpy(),
                'cluster': metadata['cluster'][i],
                'country': metadata['country'][i],
            })
        
        return results
    
    def analyze_dataset(self, dataset, batch_size=100):
        """
        Analyze attention patterns across entire dataset.
        
        Args:
            dataset: EconomicWindowDataset
            batch_size: batch size for processing
        
        Returns:
            attention_by_cluster: dict mapping cluster -> list of attention arrays
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Collect by cluster
        attention_by_cluster = {0: [], 1: [], 2: []}
        
        for window, _, meta in loader:
            window = window.to(self.device)
            
            # Analyze this batch
            results = self.analyze_batch(window, meta)
            
            # Group by cluster
            for result in results:
                cluster = result['cluster']
                attention_by_cluster[cluster].append(result['attention'])
        
        # Average per cluster
        averaged = {}
        for cluster in [0, 1, 2]:
            if len(attention_by_cluster[cluster]) > 0:
                averaged[cluster] = np.mean(attention_by_cluster[cluster], axis=0)
            else:
                averaged[cluster] = np.zeros(4)
        
        return averaged
    
    def compute_lag_metrics(self, attention_patterns):
        """
        Compute interpretable metrics from attention patterns.
        
        Metrics:
        - avg_lag: attention-weighted average year (1-4)
        - entropy: concentration of attention (low = focused)
        - recency_bias: ratio of recent to distant year weights
        
        Args:
            attention_patterns: dict mapping cluster -> attention array (4,)
        
        Returns:
            metrics: dict mapping cluster -> metric dict
        """
        metrics = {}
        
        for cluster in [0, 1, 2]:
            attention = attention_patterns[cluster]
            
            # Average lag (1=oldest, 4=most recent)
            years = np.arange(1, 5)
            avg_lag = np.sum(attention * years)
            
            # Entropy (how spread out is attention?)
            entropy = -np.sum(attention * np.log(attention + 1e-8))
            
            # Recency bias (year 4 vs years 1-2)
            recency = attention[3] / (attention[0] + attention[1] + 1e-8)
            
            metrics[cluster] = {
                'avg_lag': avg_lag,
                'entropy': entropy,
                'recency_bias': recency,
                'weights': attention,
            }
        
        return metrics
