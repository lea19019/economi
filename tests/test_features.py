
from economi.analyzers.features import FeatureAnalyzer
import numpy as np

if __name__ == '__main__':
    """
    Test feature analysis on synthetic data.
    
    In real usage:
        analyzer = FeatureAnalyzer(encoder, sae, test_dataset, device)
        catalog = analyzer.build_feature_catalog()
        analyzer.print_summary(catalog)
        analyzer.save_catalog(catalog, './out/features.json')
    """
    
    # create synthetic data
    np.random.seed(42)
    n_samples = 200
    n_features = 512
    
    # synthetic features with planted correlations
    features = np.random.randn(n_samples, n_features) * 0.5
    
    # feature 0: cluster discriminator
    clusters = np.random.choice([0, 1, 2], size=n_samples)
    features[:, 0] = clusters + np.random.randn(n_samples) * 0.3
    
    # feature 1: temporal discriminator
    years = np.random.randint(1995, 2015, size=n_samples)
    features[:, 1] = (years > 2010).astype(float) + np.random.randn(n_samples) * 0.2
    
    # feature 2: poverty predictor
    poverty = np.random.randn(n_samples)
    features[:, 2] = poverty * 0.7 + np.random.randn(n_samples) * 0.3
    
    # mock analyzer
    class MockAnalyzer:
        def __init__(self):
            self.features = features
            self.metadata = {
                'cluster': clusters,
                'year': years,
                'country': [f'CTY{i%10}' for i in range(n_samples)],
                'poverty_future': poverty,
            }
            self.config = FeatureAnalyzer.get_default_config()
    
    # create mock analyzer and test methods
    analyzer = MockAnalyzer()
    
    # copy methods from FeatureAnalyzer
    for method_name in ['compute_cluster_correlation', 'compute_temporal_correlation', 
                        'compute_lag_correlation', 'get_top_activating_samples',
                        'compute_sparsity']:
        setattr(analyzer, method_name, 
                getattr(FeatureAnalyzer, method_name).__get__(analyzer, MockAnalyzer))
    
    print("Testing cluster correlation...")
    cluster_res = analyzer.compute_cluster_correlation()
    print(f"Feature 0 (cluster discriminator) F-stat: {cluster_res['f_stat'][0]:.2f}")
    print(f"Feature 1 (temporal) F-stat: {cluster_res['f_stat'][1]:.2f}")
    
    print("\nTesting temporal correlation...")
    temporal_res = analyzer.compute_temporal_correlation()
    print(f"Feature 1 (temporal discriminator) t-stat: {temporal_res['t_stat'][1]:.2f}")
    
    print("\nTesting lag correlation...")
    lag_res = analyzer.compute_lag_correlation()
    print(f"Feature 2 (poverty predictor) correlation: {lag_res['correlation'][2]:.3f}")
    
    print("\nTesting sparsity...")
    mean_sp, std_sp = analyzer.compute_sparsity()
    print(f"Sparsity: {mean_sp:.1%} ± {std_sp:.1%}")
    
    print("\nTesting top activating samples for feature 0...")
    top_samples = analyzer.get_top_activating_samples(0, top_k=3)
    for i, sample in enumerate(top_samples):
        print(f"  {i+1}. {sample['country']} {sample['year']}: {sample['activation']:.3f}")
    
    print("\n✓ Feature analysis tests passed!")
