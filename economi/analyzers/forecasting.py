"""
Forecast Evaluator

Tests if learned representations capture meaningful economic structure:\
1. Forecast evaluation: predict poverty with/without sparse features
2. Feature ablation: which features matter most for prediction?
3. Heterogeneity analysis: do effects differ by cluster?

Usage:
    from economi.analyzers import ForecastEvaluator
    
    # test forecasting
    evaluator = ForecastEvaluator(decoder, test_dataset, device)
    results = evaluator.evaluate_by_cluster()
"""

import torch
import numpy as np
from torch.utils.data import DataLoader

from economi.utils import CfgNode as CN


class ForecastEvaluator:
    """
    Evaluate decoder forecasting performance.
    
    Tests if sparse features improve prediction and if performance
    varies by cluster (validates heterogeneity hypothesis).
    """
    
    @staticmethod
    def get_default_config():
        C = CN()
        C.batch_size = 64
        C.poverty_indices = [0, 1, 2]  # poverty_190, _320, _550
        return C
    
    def __init__(self, decoder, encoder, sae, dataset, device, config=None):
        """
        Args:
            decoder: trained EconomicDecoder
            encoder: trained EconomicEncoder
            sae: trained SparseAutoencoder
            dataset: EconomicWindowDataset (test set)
            device: torch device
            config: optional config
        """
        self.decoder = decoder
        self.encoder = encoder
        self.sae = sae
        self.dataset = dataset
        self.device = device
        self.config = config if config else self.get_default_config()
        
        # set to eval mode
        self.decoder.eval()
        self.encoder.eval()
        self.sae.eval()
    
    def predict_batch(self, window):
        """
        Make predictions for a batch of windows.
        
        Args:
            window: (batch, 5, n_features) full window
        
        Returns:
            predictions: (batch, n_features) year 5 predictions
            targets: (batch, n_features) actual year 5 values
        """
        with torch.no_grad():
            # get embeddings and sparse features
            embedding, _ = self.encoder(window)
            sparse_features = self.sae.encode(embedding)
            
            # get historical portion (years 1-4)
            historical = window[:, :4, :]
            
            # predict year 5
            predictions = self.decoder(historical, sparse_features)
            
            # actual year 5
            targets = window[:, -1, :]
        
        return predictions, targets
    
    def evaluate_all(self):
        """
        Evaluate on entire test set.
        
        Returns:
            metrics: dict with MSE, MAE, R² overall and by poverty threshold
        """
        loader = DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        all_predictions = []
        all_targets = []
        
        for window, _, _ in loader:
            window = window.to(self.device)
            preds, targets = self.predict_batch(window)
            
            all_predictions.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
        
        predictions = np.vstack(all_predictions)
        targets = np.vstack(all_targets)
        
        # overall metrics
        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        
        # R² (coefficient of determination)
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - targets.mean(axis=0)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        
        # per-poverty-threshold metrics
        poverty_metrics = {}
        for idx, name in zip(self.config.poverty_indices, ['190', '320', '550']):
            pov_mse = np.mean((predictions[:, idx] - targets[:, idx]) ** 2)
            pov_mae = np.mean(np.abs(predictions[:, idx] - targets[:, idx]))
            
            # R² for this poverty threshold
            pov_ss_res = np.sum((targets[:, idx] - predictions[:, idx]) ** 2)
            pov_ss_tot = np.sum((targets[:, idx] - targets[:, idx].mean()) ** 2)
            pov_r2 = 1 - pov_ss_res / (pov_ss_tot + 1e-8)
            
            poverty_metrics[f'poverty_{name}'] = {
                'mse': float(pov_mse),
                'mae': float(pov_mae),
                'r2': float(pov_r2),
            }
        
        metrics = {
            'overall': {
                'mse': float(mse),
                'mae': float(mae),
                'r2': float(r2),
            },
            'poverty': poverty_metrics,
        }
        
        return metrics
    
    def evaluate_by_cluster(self):
        """
        Evaluate separately for each MCAP cluster.
        
        Tests if forecast accuracy differs across clusters (heterogeneity).
        
        Returns:
            results: dict mapping cluster -> metrics
        """
        loader = DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        # collect predictions by cluster
        by_cluster = {0: {'pred': [], 'target': []},
                      1: {'pred': [], 'target': []},
                      2: {'pred': [], 'target': []}}
        
        for window, _, meta in loader:
            window = window.to(self.device)
            preds, targets = self.predict_batch(window)
            
            # group by cluster
            for i in range(len(window)):
                cluster = meta['cluster'][i].item()
                by_cluster[cluster]['pred'].append(preds[i].cpu().numpy())
                by_cluster[cluster]['target'].append(targets[i].cpu().numpy())
        
        # compute metrics per cluster
        results = {}
        for cluster in [0, 1, 2]:
            if len(by_cluster[cluster]['pred']) == 0:
                continue
            
            preds = np.array(by_cluster[cluster]['pred'])
            targets = np.array(by_cluster[cluster]['target'])
            
            mse = np.mean((preds - targets) ** 2)
            mae = np.mean(np.abs(preds - targets))
            
            ss_res = np.sum((targets - preds) ** 2)
            ss_tot = np.sum((targets - targets.mean(axis=0)) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            
            cluster_name = ['low_mcap', 'medium_mcap', 'high_mcap'][cluster]
            results[cluster_name] = {
                'n_samples': len(preds),
                'mse': float(mse),
                'mae': float(mae),
                'r2': float(r2),
            }
        
        return results
    
    def feature_ablation(self, feature_indices):
        """
        Ablate (zero out) specific sparse features and measure impact.
        
        Tests which features are most important for forecasting.
        
        Args:
            feature_indices: list of feature indices to ablate
        
        Returns:
            metrics: dict with MSE before/after ablation
        """
        loader = DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        mse_before = []
        mse_after = []
        
        with torch.no_grad():
            for window, _, _ in loader:
                window = window.to(self.device)
                
                # get embeddings and sparse features
                embedding, _ = self.encoder(window)
                sparse_features = self.sae.encode(embedding)
                
                historical = window[:, :4, :]
                targets = window[:, -1, :]
                
                # predict with all features
                preds_before = self.decoder(historical, sparse_features)
                mse_before.append(
                    ((preds_before - targets) ** 2).mean(dim=1).cpu().numpy()
                )
                
                # ablate features
                sparse_ablated = sparse_features.clone()
                sparse_ablated[:, feature_indices] = 0
                
                # predict with ablated features
                preds_after = self.decoder(historical, sparse_ablated)
                mse_after.append(
                    ((preds_after - targets) ** 2).mean(dim=1).cpu().numpy()
                )
        
        mse_before = np.concatenate(mse_before).mean()
        mse_after = np.concatenate(mse_after).mean()
        
        return {
            'mse_before': float(mse_before),
            'mse_after': float(mse_after),
            'mse_increase': float(mse_after - mse_before),
            'relative_increase': float((mse_after - mse_before) / mse_before),
        }
    
    def print_results(self, metrics, by_cluster=None):
        """Print formatted evaluation results."""
        print(f"\n{'='*60}")
        print(f"FORECAST EVALUATION RESULTS")
        print(f"{'='*60}")
        print(f"\nOverall Performance:")
        print(f"  MSE: {metrics['overall']['mse']:.6f}")
        print(f"  MAE: {metrics['overall']['mae']:.6f}")
        print(f"  R²:  {metrics['overall']['r2']:.4f}")
        
        print(f"\nPoverty-Specific Performance:")
        for name, pov_metrics in metrics['poverty'].items():
            print(f"  {name}:")
            print(f"    MSE: {pov_metrics['mse']:.6f}")
            print(f"    R²:  {pov_metrics['r2']:.4f}")
        
        if by_cluster:
            print(f"\nPerformance by Cluster:")
            for cluster_name, cluster_metrics in by_cluster.items():
                print(f"  {cluster_name} (n={cluster_metrics['n_samples']}):")
                print(f"    MSE: {cluster_metrics['mse']:.6f}")
                print(f"    R²:  {cluster_metrics['r2']:.4f}")


