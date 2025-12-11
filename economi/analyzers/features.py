"""
SAE Feature Interpretation Module.

Automated and manual analysis of sparse autoencoder features to identify
interpretable economic concepts. Computes correlations with clusters,
temporal regimes, lags, and input variables.

Usage:
    from economi.analysis.features import FeatureAnalyzer
    
    analyzer = FeatureAnalyzer(encoder, sae, dataset, device)
    catalog = analyzer.build_feature_catalog()
    analyzer.save_catalog(catalog, './out/features.json')
"""

import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from scipy import stats

from economi.utils import CfgNode as CN


class FeatureAnalyzer:
    """
    Analyzes and interprets SAE features.
    
    For each feature, computes:
    - Cluster correlation (ANOVA): does it distinguish MCAP groups?
    - Temporal correlation: does it distinguish pre/post-2010?
    - Lag correlation: does it predict future poverty?
    - Variable importance: which inputs activate this feature?
    """
    
    @staticmethod
    def get_default_config():
        C = CN()
        C.batch_size = 100
        C.top_k_features = 50       # how many features to manually inspect
        C.activation_threshold = 0.1 # consider feature "active" if > this
        C.poverty_lag = 5            # predict poverty 5 years ahead
        return C
    
    def __init__(self, encoder, sae, dataset, device, config=None):
        """
        Args:
            encoder: trained EconomicEncoder
            sae: trained SparseAutoencoder
            dataset: EconomicWindowDataset (test set)
            device: torch device
            config: optional config (uses defaults if None)
        """
        self.encoder = encoder
        self.sae = sae
        self.dataset = dataset
        self.device = device
        self.config = config if config else self.get_default_config()
        
        # set to eval mode
        self.encoder.eval()
        self.sae.eval()
        
        # extract feature activations and metadata
        self.features, self.metadata = self._extract_features()
        
    def _extract_features(self):
        """
        Extract sparse feature activations for entire dataset.
        
        Returns:
            features: (n_samples, n_features) numpy array
            metadata: dict with 'cluster', 'year', 'country', 'poverty_future'
        """
        loader = DataLoader(
            self.dataset, 
            batch_size=self.config.batch_size, 
            shuffle=False
        )
        
        all_features = []
        all_clusters = []
        all_years = []
        all_countries = []
        all_poverty = []
        
        with torch.no_grad():
            for window, _, meta in loader:
                window = window.to(self.device)
                
                # get embeddings
                embedding, _ = self.encoder(window)
                
                # get sparse features
                sparse = self.sae.encode(embedding)
                
                all_features.append(sparse.cpu().numpy())
                all_clusters.extend(meta['cluster'].numpy())
                all_years.extend(meta['year'].numpy())
                all_countries.extend(meta['country'])
                
                # extract poverty at year 5 (target for prediction)
                poverty_t5 = window[:, -1, 0].cpu().numpy()  # poverty_190 at last year
                all_poverty.extend(poverty_t5)
        
        features = np.vstack(all_features)
        metadata = {
            'cluster': np.array(all_clusters),
            'year': np.array(all_years),
            'country': np.array(all_countries),
            'poverty_future': np.array(all_poverty),
        }
        
        return features, metadata
    
    def compute_cluster_correlation(self):
        """
        For each feature, compute ANOVA F-statistic across clusters.
        
        High F-stat means feature distinguishes low/medium/high MCAP countries.
        
        Returns:
            results: dict with 'f_stat', 'p_value' for each feature
        """
        n_features = self.features.shape[1]
        results = {
            'f_stat': np.zeros(n_features),
            'p_value': np.zeros(n_features),
        }
        
        for i in range(n_features):
            # group by cluster
            groups = [
                self.features[self.metadata['cluster'] == c, i]
                for c in [0, 1, 2]
            ]
            
            # ANOVA test
            f_stat, p_val = stats.f_oneway(*groups)
            results['f_stat'][i] = f_stat
            results['p_value'][i] = p_val
        
        return results
    
    def compute_temporal_correlation(self, cutoff_year=2010):
        """
        For each feature, test if activation differs pre vs post-2010.
        
        Uses t-test to detect regime shift effects.
        
        Args:
            cutoff_year: year to split on (default 2010 per paper)
        
        Returns:
            results: dict with 't_stat', 'p_value' for each feature
        """
        n_features = self.features.shape[1]
        results = {
            't_stat': np.zeros(n_features),
            'p_value': np.zeros(n_features),
        }
        
        pre_2010 = self.metadata['year'] < cutoff_year
        post_2010 = self.metadata['year'] >= cutoff_year
        
        for i in range(n_features):
            pre_vals = self.features[pre_2010, i]
            post_vals = self.features[post_2010, i]
            
            # skip if no variance
            if len(pre_vals) < 2 or len(post_vals) < 2:
                continue
                
            # t-test
            t_stat, p_val = stats.ttest_ind(pre_vals, post_vals)
            results['t_stat'][i] = t_stat
            results['p_value'][i] = p_val
        
        return results
    
    def compute_lag_correlation(self):
        """
        For each feature, compute correlation with future poverty.
        
        Tests if feature at time t predicts poverty at t+5 (5-year lag hypothesis).
        
        Returns:
            results: dict with 'correlation', 'p_value' for each feature
        """
        n_features = self.features.shape[1]
        results = {
            'correlation': np.zeros(n_features),
            'p_value': np.zeros(n_features),
        }
        
        for i in range(n_features):
            # correlate feature activation with future poverty
            corr, p_val = stats.pearsonr(
                self.features[:, i],
                self.metadata['poverty_future']
            )
            results['correlation'][i] = corr
            results['p_value'][i] = p_val
        
        return results
    
    def compute_variable_importance(self):
        """
        For each feature, compute gradient-based importance for input variables.
        
        Shows which economic variables (HHI, GDP, etc.) most activate each feature.
        
        Returns:
            importance: (n_features, 11) array of importance scores per input var
        """
        n_features = self.sae.config.hidden_dim
        n_vars = 11  # economic variables
        importance = np.zeros((n_features, n_vars))
        
        # sample 100 random windows for efficiency
        indices = np.random.choice(len(self.dataset), size=100, replace=False)
        
        for idx in indices:
            window, _, _ = self.dataset[idx]
            window = window.unsqueeze(0).to(self.device).requires_grad_(True)
            
            # forward pass
            embedding, _ = self.encoder(window)
            features = self.sae.encode(embedding)
            
            # for each feature, compute gradient w.r.t. inputs
            for i in range(n_features):
                if features[0, i] > 0:  # only if feature is active
                    features[0, i].backward(retain_graph=True)
                    
                    # average gradient magnitude across timesteps
                    grad = window.grad.abs().mean(dim=1).squeeze()  # (11,)
                    importance[i] += grad.cpu().numpy()
                    
                    # zero gradients for next feature
                    window.grad.zero_()
        
        # normalize by number of samples
        importance = importance / len(indices)
        
        return importance
    
    def get_top_activating_samples(self, feature_idx, top_k=10):
        """
        Get the samples where a feature is most active.
        
        Useful for manual inspection to understand what feature represents.
        
        Args:
            feature_idx: which feature to analyze
            top_k: how many top samples to return
        
        Returns:
            samples: list of dicts with country, year, cluster, activation
        """
        activations = self.features[:, feature_idx]
        top_indices = np.argsort(activations)[-top_k:][::-1]
        
        samples = []
        for idx in top_indices:
            samples.append({
                'country': self.metadata['country'][idx],
                'year': self.metadata['year'][idx],
                'cluster': int(self.metadata['cluster'][idx]),
                'activation': float(activations[idx]),
            })
        
        return samples
    
    def compute_sparsity(self):
        """
        Compute L0 sparsity (fraction of features active) per sample.
        
        Returns:
            mean_sparsity: average fraction of active features
            std_sparsity: standard deviation
        """
        active = (self.features > self.config.activation_threshold).astype(float)
        sparsity = active.mean(axis=1)  # fraction active per sample
        
        return sparsity.mean(), sparsity.std()
    
    def build_feature_catalog(self, var_names=None):
        """
        Build comprehensive feature catalog with all metrics.
        
        For each feature, compile:
        - Automated metrics (cluster, temporal, lag correlations)
        - Variable importance
        - Top activating samples
        - Interpretability score
        
        Args:
            var_names: list of 11 variable names (optional)
        
        Returns:
            catalog: dict mapping feature_idx -> feature info
        """
        if var_names is None:
            var_names = [
                'poverty_190', 'poverty_320', 'poverty_550',
                'gdp_current', 'gdp_percap', 'gdp_growth',
                'trade_pct_gdp', 'exports_pct_gdp', 'inflation',
                'market_cap_pct_gdp', 'population'
            ]
        
        print("Computing cluster correlations...")
        cluster_results = self.compute_cluster_correlation()
        
        print("Computing temporal correlations...")
        temporal_results = self.compute_temporal_correlation()
        
        print("Computing lag correlations...")
        lag_results = self.compute_lag_correlation()
        
        print("Computing variable importance (this may take a minute)...")
        var_importance = self.compute_variable_importance()
        
        print("Computing sparsity...")
        mean_sparsity, std_sparsity = self.compute_sparsity()
        
        print("Building catalog...")
        n_features = self.features.shape[1]
        catalog = {
            'metadata': {
                'n_features': n_features,
                'n_samples': len(self.features),
                'mean_sparsity': float(mean_sparsity),
                'std_sparsity': float(std_sparsity),
            },
            'features': {}
        }
        
        for i in range(n_features):
            # determine if feature is interpretable
            # criteria: strong correlation on at least one dimension
            max_cluster_corr = cluster_results['f_stat'][i]
            max_temporal_corr = abs(temporal_results['t_stat'][i])
            max_lag_corr = abs(lag_results['correlation'][i])
            
            is_interpretable = (
                (max_cluster_corr > 10 and cluster_results['p_value'][i] < 0.05) or
                (max_temporal_corr > 3 and temporal_results['p_value'][i] < 0.05) or
                (max_lag_corr > 0.3 and lag_results['p_value'][i] < 0.05)
            )
            
            # get top input variable
            top_var_idx = np.argmax(var_importance[i])
            top_var_importance = var_importance[i, top_var_idx]
            
            catalog['features'][i] = {
                'cluster': {
                    'f_stat': float(cluster_results['f_stat'][i]),
                    'p_value': float(cluster_results['p_value'][i]),
                },
                'temporal': {
                    't_stat': float(temporal_results['t_stat'][i]),
                    'p_value': float(temporal_results['p_value'][i]),
                },
                'lag': {
                    'correlation': float(lag_results['correlation'][i]),
                    'p_value': float(lag_results['p_value'][i]),
                },
                'top_variable': {
                    'name': var_names[top_var_idx],
                    'importance': float(top_var_importance),
                },
                'is_interpretable': bool(is_interpretable),
                'top_activations': self.get_top_activating_samples(i, top_k=5),
            }
        
        return catalog
    
    def get_interpretable_features(self, catalog):
        """
        Filter catalog to only interpretable features.
        
        Args:
            catalog: output from build_feature_catalog()
        
        Returns:
            interpretable: list of (feature_idx, info) tuples
        """
        interpretable = []
        for idx, info in catalog['features'].items():
            if info['is_interpretable']:
                interpretable.append((int(idx), info))
        
        # sort by strongest correlation (any dimension)
        def max_corr(item):
            _, info = item
            return max(
                info['cluster']['f_stat'] / 10,  # normalize F-stat
                abs(info['temporal']['t_stat']) / 3,  # normalize t-stat
                abs(info['lag']['correlation']) / 0.3,  # normalize correlation
            )
        
        interpretable.sort(key=max_corr, reverse=True)
        return interpretable
    
    def save_catalog(self, catalog, filepath):
        """Save catalog to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(catalog, f, indent=2)
        print(f"Saved feature catalog to {filepath}")
    
    def print_summary(self, catalog):
        """Print human-readable summary of catalog."""
        n_features = catalog['metadata']['n_features']
        n_interpretable = sum(
            1 for info in catalog['features'].values() 
            if info['is_interpretable']
        )
        
        print("\n" + "="*60)
        print("FEATURE CATALOG SUMMARY")
        print("="*60)
        print(f"Total features: {n_features}")
        print(f"Interpretable: {n_interpretable} ({100*n_interpretable/n_features:.1f}%)")
        print(f"Sparsity: {catalog['metadata']['mean_sparsity']:.1%} ± {catalog['metadata']['std_sparsity']:.1%}")
        print("\nTop 10 Interpretable Features:")
        print("-"*60)
        
        interpretable = self.get_interpretable_features(catalog)
        for rank, (idx, info) in enumerate(interpretable[:10], 1):
            print(f"\n#{rank}: Feature {idx}")
            print(f"  Cluster F-stat: {info['cluster']['f_stat']:.2f} (p={info['cluster']['p_value']:.4f})")
            print(f"  Temporal t-stat: {info['temporal']['t_stat']:.2f} (p={info['temporal']['p_value']:.4f})")
            print(f"  Lag correlation: {info['lag']['correlation']:.3f} (p={info['lag']['p_value']:.4f})")
            print(f"  Top variable: {info['top_variable']['name']} ({info['top_variable']['importance']:.3f})")
            print(f"  Top sample: {info['top_activations'][0]['country']} {info['top_activations'][0]['year']}")

