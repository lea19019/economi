"""
Visualization utilities for mechanistic interpretability analysis.

Provides clean, publication-ready plots for:
- Attention patterns across time
- Feature activation heatmaps
- Embedding visualizations (UMAP/PCA)
- Forecast accuracy comparisons
- Cluster separations

All plots follow minGPT philosophy: simple, clear, educational.

Usage:
    from economi.analysis import Plots
    
    plotter = Plots.get_default_config()
    plotter.style = 'whitegrid'
    plotter.save_dir = './out'
    plots = Plots(plotter)
    
    plots.attention_patterns(attention_by_cluster)
    plots.embedding_umap(embeddings, labels)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from economi.utils import CfgNode as CN


class Plots:
    """ Visualization utilities for model analysis """

    @staticmethod
    def get_default_config():
        C = CN()
        # style configuration
        C.style = 'whitegrid'
        C.context = 'paper'
        C.font_scale = 1.2
        C.dpi = 300
        # default save directory
        C.save_dir = None
        # color schemes
        C.cluster_colors = ['#e74c3c', '#3498db', '#2ecc71']
        C.cluster_names = ['Low MCAP', 'Medium MCAP', 'High MCAP']
        return C

    def __init__(self, config):
        self.config = config
        
        # set seaborn style
        sns.set_style(config.style)
        sns.set_context(config.context, font_scale=config.font_scale)
        
        self.cluster_colors = config.cluster_colors
        self.cluster_names = config.cluster_names

    def _get_save_path(self, filename):
        """ helper to construct save path """
        if self.config.save_dir is None:
            return None
        import os
        return os.path.join(self.config.save_dir, filename)

    def attention_patterns(self, attention_by_cluster, save_path=None):
        """
        Plot temporal attention patterns by cluster.
        
        Shows which historical years (1-4) the decoder focuses on
        when predicting year 5, separately for each MCAP cluster.
        
        Args:
            attention_by_cluster: dict mapping cluster -> attention array (4,)
            save_path: optional path to save figure (overrides config.save_dir)
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        
        years = [1, 2, 3, 4]
        
        for cluster_idx, (cluster, attention) in enumerate(attention_by_cluster.items()):
            ax.plot(years, attention, marker='o', linewidth=2.5,
                    label=self.cluster_names[cluster], 
                    color=self.cluster_colors[cluster_idx],
                    markersize=8)
        
        # reference line for uniform attention
        uniform = 0.25
        ax.axhline(uniform, color='gray', linestyle='--', linewidth=1, 
                   alpha=0.5, label='Uniform (25%)')
        
        ax.set_xlabel('Historical Year (1=oldest, 4=most recent)')
        ax.set_ylabel('Attention Weight')
        ax.set_title('Temporal Attention Patterns by Cluster')
        ax.legend(loc='best')
        ax.set_xticks(years)
        ax.set_ylim(0, max(0.5, 1.1 * max(attention_by_cluster[k].max() 
                                          for k in attention_by_cluster)))
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('attention_patterns.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved attention plot to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def embedding_umap(self, embeddings, labels, title='Embedding Space (UMAP)',
                       save_path=None, use_tsne=False):
        """
        Visualize embeddings in 2D using UMAP or t-SNE.
        
        Colors by cluster to assess separation.
        
        Args:
            embeddings: (n_samples, d_model) numpy array or tensor
            labels: (n_samples,) cluster labels (0/1/2)
            title: plot title
            save_path: optional path to save figure (overrides config.save_dir)
            use_tsne: use t-SNE instead of UMAP
        """
        # convert to numpy if needed
        if hasattr(embeddings, 'cpu'):
            embeddings = embeddings.cpu().numpy()
        if hasattr(labels, 'cpu'):
            labels = labels.cpu().numpy()
        
        # dimensionality reduction
        if use_tsne:
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            method = 't-SNE'
        else:
            # if UMAP not available, fall back to PCA
            try:
                from umap import UMAP
                reducer = UMAP(n_components=2, random_state=42, n_neighbors=15)
                method = 'UMAP'
            except ImportError:
                print("UMAP not installed, using PCA instead")
                reducer = PCA(n_components=2, random_state=42)
                method = 'PCA'
        
        print(f"Computing {method} projection...")
        embedding_2d = reducer.fit_transform(embeddings)
        
        # plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        for cluster_idx, name in enumerate(self.cluster_names):
            mask = labels == cluster_idx
            ax.scatter(embedding_2d[mask, 0], embedding_2d[mask, 1],
                      c=self.cluster_colors[cluster_idx], label=name, 
                      alpha=0.6, s=30)
        
        ax.set_xlabel(f'{method} Dimension 1')
        ax.set_ylabel(f'{method} Dimension 2')
        ax.set_title(title)
        ax.legend(loc='best')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('embedding_umap.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved embedding plot to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def feature_heatmap(self, features, metadata, feature_indices, save_path=None):
        """
        Plot heatmap of feature activations across countries/years.
        
        Useful for visualizing what conditions activate specific features.
        
        Args:
            features: (n_samples, n_features) activation matrix
            metadata: dict with 'country' and 'year' arrays
            feature_indices: list of feature indices to visualize (max 10-20)
            save_path: optional path to save figure (overrides config.save_dir)
        """
        n_features = len(feature_indices)
        
        # limit to top samples for readability
        n_samples = min(50, len(features))
        sample_indices = np.random.choice(len(features), size=n_samples, replace=False)
        
        # extract subset
        feature_matrix = features[sample_indices][:, feature_indices]
        
        # create labels
        row_labels = [
            f"{metadata['country'][i]} {metadata['year'][i]}"
            for i in sample_indices
        ]
        col_labels = [f"F{idx}" for idx in feature_indices]
        
        # plot heatmap
        fig, ax = plt.subplots(figsize=(max(8, n_features * 0.5), 
                                         min(15, n_samples * 0.3)))
        
        sns.heatmap(feature_matrix, cmap='YlOrRd', cbar_kws={'label': 'Activation'},
                    xticklabels=col_labels, yticklabels=row_labels,
                    linewidths=0.5, ax=ax)
        
        ax.set_xlabel('Feature')
        ax.set_ylabel('Sample (Country-Year)')
        ax.set_title(f'Feature Activation Heatmap ({n_features} features)')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('feature_heatmap.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved heatmap to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def sparsity_distribution(self, features, activation_threshold=0.1, save_path=None):
        """
        Plot distribution of feature sparsity (L0).
        
        Shows histogram of how many features are active per sample.
        
        Args:
            features: (n_samples, n_features) activation matrix
            activation_threshold: threshold for considering feature "active"
            save_path: optional path to save figure (overrides config.save_dir)
        """
        # compute sparsity per sample
        active = (features > activation_threshold).astype(float)
        sparsity = active.mean(axis=1)  # fraction active per sample
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ax.hist(sparsity * 100, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(sparsity.mean() * 100, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {sparsity.mean()*100:.1f}%')
        
        ax.set_xlabel('Fraction of Active Features (%)')
        ax.set_ylabel('Number of Samples')
        ax.set_title('Feature Sparsity Distribution')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('sparsity_distribution.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved sparsity plot to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def forecast_comparison(self, results_by_cluster, metric='r2', save_path=None):
        """
        Bar plot comparing forecast accuracy across clusters.
        
        Args:
            results_by_cluster: dict mapping cluster_name -> metrics dict
            metric: which metric to plot ('r2', 'mse', 'mae')
            save_path: optional path to save figure (overrides config.save_dir)
        """
        clusters = ['low_mcap', 'medium_mcap', 'high_mcap']
        values = [results_by_cluster[c][metric] for c in clusters if c in results_by_cluster]
        cluster_names = [c.replace('_', ' ').title() for c in clusters 
                         if c in results_by_cluster]
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        colors = self.cluster_colors[:len(values)]
        bars = ax.bar(cluster_names, values, color=colors, alpha=0.8, edgecolor='black')
        
        # add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=11)
        
        metric_labels = {
            'r2': 'R² Score',
            'mse': 'Mean Squared Error',
            'mae': 'Mean Absolute Error'
        }
        
        ax.set_ylabel(metric_labels.get(metric, metric))
        ax.set_title(f'Forecast Performance by Cluster ({metric.upper()})')
        
        # for MSE/MAE, lower is better, so invert y-axis labeling
        if metric in ['mse', 'mae']:
            ax.set_ylim(0, max(values) * 1.2)
        else:
            ax.set_ylim(0, 1)
            ax.axhline(0.75, color='gray', linestyle='--', alpha=0.5, 
                       label='Target (75%)')
            ax.legend()
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('forecast_comparison.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved comparison plot to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def feature_importance(self, importance_scores, top_k=20, save_path=None):
        """
        Bar plot of top-k most important features.
        
        Args:
            importance_scores: dict mapping feature_idx -> importance score
            top_k: how many features to show
            save_path: optional path to save figure (overrides config.save_dir)
        """
        # sort by importance
        sorted_features = sorted(importance_scores.items(), 
                                key=lambda x: x[1], reverse=True)[:top_k]
        
        feature_names = [f"Feature {idx}" for idx, _ in sorted_features]
        scores = [score for _, score in sorted_features]
        
        fig, ax = plt.subplots(figsize=(8, max(5, top_k * 0.3)))
        
        y_pos = np.arange(len(feature_names))
        ax.barh(y_pos, scores, color='steelblue', alpha=0.8, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names)
        ax.invert_yaxis()  # highest importance at top
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_k} Most Important Features')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('feature_importance.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved feature importance plot to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def confusion_matrix(self, cm, class_names=None, save_path=None):
        """
        Plot confusion matrix for cluster classification.
        
        Args:
            cm: (n_classes, n_classes) confusion matrix
            class_names: list of class names (default: from config)
            save_path: optional path to save figure (overrides config.save_dir)
        """
        if class_names is None:
            class_names = self.cluster_names
        
        fig, ax = plt.subplots(figsize=(7, 6))
        
        # normalize to percentages
        cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Percentage (%)'}, ax=ax)
        
        ax.set_xlabel('Predicted Class')
        ax.set_ylabel('True Class')
        ax.set_title('Cluster Classification Confusion Matrix')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('confusion_matrix.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def temporal_regime_shift(self, embeddings, years, cutoff=2010, save_path=None):
        """
        Visualize embedding distance between pre/post-2010 periods.
        
        Uses PCA to project embeddings and colors by time period.
        
        Args:
            embeddings: (n_samples, d_model) numpy array
            years: (n_samples,) year values
            cutoff: year to split on (default 2010)
            save_path: optional path to save figure (overrides config.save_dir)
        """
        # convert to numpy if needed
        if hasattr(embeddings, 'cpu'):
            embeddings = embeddings.cpu().numpy()
        if hasattr(years, 'cpu'):
            years = years.cpu().numpy()
        
        # PCA projection
        pca = PCA(n_components=2, random_state=42)
        embedding_2d = pca.fit_transform(embeddings)
        
        # split by period
        pre_mask = years < cutoff
        post_mask = years >= cutoff
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.scatter(embedding_2d[pre_mask, 0], embedding_2d[pre_mask, 1],
                  c='#e74c3c', label=f'Pre-{cutoff}', alpha=0.6, s=30)
        ax.scatter(embedding_2d[post_mask, 0], embedding_2d[post_mask, 1],
                  c='#2ecc71', label=f'Post-{cutoff}', alpha=0.6, s=30)
        
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_title(f'Temporal Regime Shift around {cutoff}')
        ax.legend(loc='best')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self._get_save_path('temporal_regime_shift.png')
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Saved regime shift plot to {save_path}")
        else:
            plt.show()
        
        plt.close()
