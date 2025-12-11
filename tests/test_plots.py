from economi.visualizations.plots import Plots
import numpy as np

if __name__ == '__main__':
    """
    Test visualization class with synthetic data.
    
    Usage:
        from economi.analyser import Plots
        
        config = Plots.get_default_config()
        config.save_dir = './out'
        plotter = Plots(config)
        
        plotter.attention_patterns(attention_by_cluster)
    """
    
    print("Testing Plots class...")
    
    # create plotter with default config
    config = Plots.get_default_config()
    config.save_dir = None  # display interactively
    plotter = Plots(config)
    
    # synthetic data
    np.random.seed(42)
    
    # test attention patterns
    print("\n1. Testing attention pattern plot...")
    attention_by_cluster = {
        0: np.array([0.15, 0.20, 0.25, 0.40]),  # recency bias
        1: np.array([0.22, 0.24, 0.26, 0.28]),  # uniform-ish
        2: np.array([0.35, 0.30, 0.20, 0.15]),  # distant focus
    }
    plotter.attention_patterns(attention_by_cluster)
    
    # test embedding visualization
    print("\n2. Testing embedding UMAP plot...")
    n_samples = 300
    embeddings = np.random.randn(n_samples, 128)
    labels = np.random.choice([0, 1, 2], size=n_samples)
    
    # add cluster structure
    for cluster in [0, 1, 2]:
        mask = labels == cluster
        embeddings[mask] += np.random.randn(128) * 3
    
    plotter.embedding_umap(embeddings, labels, use_tsne=False)
    
    # test feature heatmap
    print("\n3. Testing feature heatmap...")
    features = np.random.rand(100, 512) * 2  # sparse-ish
    features[features < 1.5] = 0
    metadata = {
        'country': [f'CTY{i%5}' for i in range(100)],
        'year': np.random.randint(1995, 2015, size=100)
    }
    plotter.feature_heatmap(features, metadata, feature_indices=[0, 1, 2, 5, 10])
    
    # test sparsity distribution
    print("\n4. Testing sparsity distribution plot...")
    plotter.sparsity_distribution(features, activation_threshold=0.1)
    
    # test forecast comparison
    print("\n5. Testing forecast comparison plot...")
    results_by_cluster = {
        'low_mcap': {'r2': 0.82, 'mse': 0.015},
        'medium_mcap': {'r2': 0.78, 'mse': 0.018},
        'high_mcap': {'r2': 0.65, 'mse': 0.025},
    }
    plotter.forecast_comparison(results_by_cluster, metric='r2')
    
    # test feature importance
    print("\n6. Testing feature importance plot...")
    importance_scores = {i: np.random.rand() for i in range(512)}
    plotter.feature_importance(importance_scores, top_k=10)
    
    # test confusion matrix
    print("\n7. Testing confusion matrix plot...")
    cm = np.array([[45, 3, 2], [4, 38, 8], [1, 5, 44]])
    plotter.confusion_matrix(cm)
    
    # test temporal regime shift
    print("\n8. Testing temporal regime shift plot...")
    years = np.random.randint(1995, 2017, size=n_samples)
    plotter.temporal_regime_shift(embeddings, years, cutoff=2010)
    
    print("\n✓ All visualization tests passed!")
    print("Note: Plots were displayed interactively. Set config.save_dir to save files.")

    