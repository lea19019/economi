from economi.visualizations.plots import Plots
import numpy as np
import pytest


@pytest.fixture
def plotter():
    """Create a Plots instance with non-interactive backend."""
    config = Plots.get_default_config()
    config.save_dir = None
    return Plots(config)


def test_plots_attention_patterns(plotter):
    """Test attention pattern visualization."""
    attention_by_cluster = {
        0: np.array([0.15, 0.20, 0.25, 0.40]),
        1: np.array([0.22, 0.24, 0.26, 0.28]),
        2: np.array([0.35, 0.30, 0.20, 0.15]),
    }
    # Should not raise
    plotter.attention_patterns(attention_by_cluster)


def test_plots_embedding_umap(plotter):
    """Test embedding UMAP visualization."""
    n_samples = 100
    embeddings = np.random.randn(n_samples, 128)
    labels = np.random.choice([0, 1, 2], size=n_samples)

    for cluster in [0, 1, 2]:
        mask = labels == cluster
        embeddings[mask] += np.random.randn(128) * 3

    # Should not raise
    plotter.embedding_umap(embeddings, labels, use_tsne=False)


def test_plots_feature_heatmap(plotter):
    """Test feature heatmap visualization."""
    features = np.random.rand(100, 512) * 2
    features[features < 1.5] = 0
    metadata = {
        'country': [f'CTY{i%5}' for i in range(100)],
        'year': np.random.randint(1995, 2015, size=100)
    }
    # Should not raise
    plotter.feature_heatmap(features, metadata, feature_indices=[0, 1, 2, 5, 10])


def test_plots_sparsity_distribution(plotter):
    """Test sparsity distribution plot."""
    features = np.random.rand(100, 512) * 2
    features[features < 1.5] = 0
    # Should not raise
    plotter.sparsity_distribution(features, activation_threshold=0.1)


def test_plots_forecast_comparison(plotter):
    """Test forecast comparison plot."""
    results_by_cluster = {
        'low_mcap': {'r2': 0.82, 'mse': 0.015},
        'medium_mcap': {'r2': 0.78, 'mse': 0.018},
        'high_mcap': {'r2': 0.65, 'mse': 0.025},
    }
    # Should not raise
    plotter.forecast_comparison(results_by_cluster, metric='r2')


def test_plots_confusion_matrix(plotter):
    """Test confusion matrix visualization."""
    cm = np.array([[45, 3, 2], [4, 38, 8], [1, 5, 44]])
    # Should not raise
    plotter.confusion_matrix(cm)

    