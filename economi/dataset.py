"""
Dataset for economic time series windows with contrastive augmentation.
All implementation in this single file.

Following minGPT's dataset philosophy:
- get_default_config() for hyperparameters
- get_vocab_size() and get_block_size() accessors
- Clean __getitem__ with educational comments
- Self-contained test code

For contrastive learning, we return two augmented views of each window.
"""

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

from economi.utils import CfgNode as CN

# -----------------------------------------------------------------------------

class EconomicWindowDataset(Dataset):
    """
    Emits pairs of augmented 5-year economic windows for contrastive learning.
    
    Each sample is a 5-year window of 11 economic features (HHI, poverty, GDP, etc.)
    Returns two different augmentations of the same window as positive pairs.
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.window_size = 5           # years per window
        C.augment = True            # apply data augmentation
        C.aug_strength = 0.1        # Gaussian noise std dev
        C.aug_prob_noise = 0.8      # probability of adding noise
        C.aug_prob_mask = 0.3       # probability of feature masking
        C.aug_prob_temporal = 0.2   # probability of temporal masking
        C.aug_prob_scale = 0.3      # probability of scaling
        C.aug_scale_std = 0.05      # std dev for scaling perturbation
        return C

    def __init__(self, config, csv_path):
        """
        Args:
            config: CfgNode with augmentation parameters
            csv_path: path to train/val/test.csv
        """
        self.config = config
        self.data = pd.read_csv(csv_path)
        
        # feature columns (11 economic indicators)
        # note: these should match preprocessing.py output
        self.feature_cols = [
            'poverty_190', 'poverty_320', 'poverty_550',    # poverty at 3 thresholds
            'gdp_current', 'gdp_percap', 'gdp_growth',      # GDP measures
            'trade_pct_gdp', 'exports_pct_gdp', 'inflation', # trade/inflation
            'market_cap_pct_gdp', 'population'              # MCAP, population
        ]
        
        # group data into complete windows
        self.windows = self._create_windows()
        
        print(f"loaded {len(self.windows)} complete {config.window_size}-year windows from {csv_path}")

    def _create_windows(self):
        """
        Group rows into complete 5-year windows.
        Filters out incomplete windows and those with missing data.
        """
        windows = []
        
        for window_id in self.data['window_id'].unique():
            window_data = self.data[self.data['window_id'] == window_id]
            
            # must have exactly window_size years
            if len(window_data) != self.config.window_size:
                continue
            
            # sort by year (should already be sorted, but safety check)
            window_data = window_data.sort_values('year')
            
            # extract features as (window_size, n_features) array
            features = window_data[self.feature_cols].values
            
            # skip windows with NaN (shouldn't happen after preprocessing, but check)
            if np.isnan(features).any():
                continue
            
            # store window with metadata
            windows.append({
                'features': features,
                'window_id': window_id,
                'country': window_data['country'].iloc[0],
                'cluster': window_data['cluster'].iloc[0],
                'start_year': int(window_data['year'].iloc[0]),
                'end_year': int(window_data['year'].iloc[-1]),
            })
        
        return windows

    def get_vocab_size(self):
        """
        For compatibility with minGPT-style datasets.
        In our case, "vocab" is the number of features (11).
        """
        return len(self.feature_cols)

    def get_block_size(self):
        """
        For compatibility with minGPT-style datasets.
        Block size is the sequence length (window_size = 5).
        """
        return self.config.window_size

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        """
        Returns two augmented versions of the same window.
        
        For contrastive learning:
        - Positive pair: two augmentations of same window (similar representations)
        - Negative pair: different windows (dissimilar representations)
        
        Returns:
            window1: (window_size, n_features) tensor - first augmentation
            window2: (window_size, n_features) tensor - second augmentation
            metadata: dict with window_id, country, cluster, years
        """
        window = self.windows[idx]
        features = window['features'].copy()  # (5, 11) numpy array
        
        # convert to tensor
        features_tensor = torch.FloatTensor(features)
        
        if self.config.augment:
            # create two different augmentations of the same window
            # these will be treated as "similar" by contrastive loss
            window1 = self._augment(features_tensor)
            window2 = self._augment(features_tensor)
        else:
            # no augmentation (for validation/test)
            window1 = features_tensor
            window2 = features_tensor.clone()
        
        # metadata for analysis and debugging
        metadata = {
            'window_id': window['window_id'],
            'country': window['country'],
            'cluster': window['cluster'],
            'start_year': window['start_year'],
            'end_year': window['end_year'],
        }
        
        return window1, window2, metadata

    def _augment(self, window):
        """
        Apply data augmentation to a window.
        Critical for contrastive learning with small datasets!
        
        Augmentations:
        1. Gaussian noise: simulates measurement error
        2. Feature masking: simulates missing data robustness
        3. Temporal masking: simulates missing years
        4. Scaling: simulates different measurement units
        
        Args:
            window: (window_size, n_features) tensor
        
        Returns:
            augmented: (window_size, n_features) tensor
        """
        window = window.clone()
        
        # 1. Gaussian noise (most important - simulates measurement error)
        if np.random.rand() < self.config.aug_prob_noise:
            noise = torch.randn_like(window) * self.config.aug_strength
            window = window + noise
        
        # 2. Feature masking (randomly zero out 0-2 features)
        # helps model learn robust representations when some variables missing
        if np.random.rand() < self.config.aug_prob_mask:
            n_mask = np.random.randint(0, 3)  # mask 0, 1, or 2 features
            if n_mask > 0:
                mask_features = np.random.choice(
                    window.shape[1],
                    size=n_mask,
                    replace=False
                )
                window[:, mask_features] = 0
        
        # 3. Temporal masking (zero out one random year)
        # simulates incomplete time series
        if np.random.rand() < self.config.aug_prob_temporal:
            mask_year = np.random.randint(0, window.shape[0])
            window[mask_year, :] = 0
        
        # 4. Scaling perturbation (multiply by ~1.0 ± 5%)
        # simulates different normalization or measurement units
        if np.random.rand() < self.config.aug_prob_scale:
            scale = 1.0 + np.random.randn() * self.config.aug_scale_std
            window = window * scale
        
        # clip to [0, 1] since data was min-max normalized
        window = torch.clamp(window, 0, 1)
        
        return window

    def get_cluster_indices(self):
        """
        Get window indices grouped by cluster for stratified evaluation.
        
        Returns:
            dict: {cluster_name: [list of indices]}
        
        Useful for:
        - Computing metrics per cluster (low/medium/high-MCAP)
        - Stratified sampling
        - Cluster-specific analysis
        """
        cluster_indices = {}
        
        for idx, window in enumerate(self.windows):
            cluster = window['cluster']
            if cluster not in cluster_indices:
                cluster_indices[cluster] = []
            cluster_indices[cluster].append(idx)
        
        return cluster_indices


# -----------------------------------------------------------------------------
# Quick test to verify the dataset works

if __name__ == '__main__':
    # create dataset
    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, 'data/processed/train.csv')
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Vocab size (n_features): {dataset.get_vocab_size()}")
    print(f"Block size (window_size): {dataset.get_block_size()}")
    
    # get a sample
    window1, window2, metadata = dataset[0]
    
    print(f"\nSample window:")
    print(f"  Shape: {window1.shape}")  # (5, 11)
    print(f"  Country: {metadata['country']}")
    print(f"  Cluster: {metadata['cluster']}")
    print(f"  Years: {metadata['start_year']}-{metadata['end_year']}")
    
    # show augmentation effect
    print(f"\nAugmentation effect (first year, first 3 features):")
    print(f"  Window1: {window1[0, :3]}")
    print(f"  Window2: {window2[0, :3]}")
    print(f"  Difference: {(window1 - window2)[0, :3]}")
    
    # test without augmentation
    config_no_aug = EconomicWindowDataset.get_default_config()
    config_no_aug.augment = False
    dataset_no_aug = EconomicWindowDataset(config_no_aug, 'data/processed/val.csv')
    
    w1, w2, _ = dataset_no_aug[0]
    print(f"\nWithout augmentation:")
    print(f"  Windows identical: {torch.allclose(w1, w2)}")
    
    # test cluster grouping
    cluster_indices = dataset.get_cluster_indices()
    print(f"\nClusters in dataset:")
    for cluster, indices in cluster_indices.items():
        print(f"  {cluster}: {len(indices)} windows")
