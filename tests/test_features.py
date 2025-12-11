from economi.analyzers.features import FeatureAnalyzer
import numpy as np


def test_feature_analyzer_cluster_correlation():
    """Test cluster correlation computation."""
    np.random.seed(42)
    n_samples = 200
    n_features = 512

    features = np.random.randn(n_samples, n_features) * 0.5
    clusters = np.random.choice([0, 1, 2], size=n_samples)
    features[:, 0] = clusters + np.random.randn(n_samples) * 0.3

    class MockAnalyzer:
        def __init__(self):
            self.features = features
            self.metadata = {'cluster': clusters}
            self.config = FeatureAnalyzer.get_default_config()

    analyzer = MockAnalyzer()
    setattr(analyzer, 'compute_cluster_correlation',
            getattr(FeatureAnalyzer, 'compute_cluster_correlation').__get__(analyzer, MockAnalyzer))

    cluster_res = analyzer.compute_cluster_correlation()

    assert 'f_stat' in cluster_res
    assert len(cluster_res['f_stat']) == n_features
    assert cluster_res['f_stat'][0] > 1.0, "Feature 0 should have high F-statistic"


def test_feature_analyzer_temporal_correlation():
    """Test temporal correlation computation."""
    np.random.seed(42)
    n_samples = 200
    n_features = 512

    features = np.random.randn(n_samples, n_features) * 0.5
    years = np.random.randint(1995, 2015, size=n_samples)
    features[:, 1] = (years > 2010).astype(float) + np.random.randn(n_samples) * 0.2

    class MockAnalyzer:
        def __init__(self):
            self.features = features
            self.metadata = {'year': years}
            self.config = FeatureAnalyzer.get_default_config()

    analyzer = MockAnalyzer()
    setattr(analyzer, 'compute_temporal_correlation',
            getattr(FeatureAnalyzer, 'compute_temporal_correlation').__get__(analyzer, MockAnalyzer))

    temporal_res = analyzer.compute_temporal_correlation()

    assert 't_stat' in temporal_res
    assert len(temporal_res['t_stat']) == n_features


def test_feature_analyzer_sparsity():
    """Test sparsity computation."""
    np.random.seed(42)
    n_samples = 200
    n_features = 512

    features = np.random.randn(n_samples, n_features) * 0.5

    class MockAnalyzer:
        def __init__(self):
            self.features = features
            self.config = FeatureAnalyzer.get_default_config()

    analyzer = MockAnalyzer()
    setattr(analyzer, 'compute_sparsity',
            getattr(FeatureAnalyzer, 'compute_sparsity').__get__(analyzer, MockAnalyzer))

    mean_sp, std_sp = analyzer.compute_sparsity()

    assert 0 <= mean_sp <= 1, "Sparsity should be between 0 and 1"
    assert std_sp >= 0, "Standard deviation should be non-negative"


def test_feature_analyzer_top_activating_samples():
    """Test retrieval of top activating samples."""
    np.random.seed(42)
    n_samples = 200
    n_features = 512

    features = np.random.randn(n_samples, n_features) * 0.5
    countries = [f'CTY{i%10}' for i in range(n_samples)]
    years = np.random.randint(1995, 2015, size=n_samples)
    clusters = np.random.choice([0, 1, 2], size=n_samples)

    class MockAnalyzer:
        def __init__(self):
            self.features = features
            self.metadata = {'country': countries, 'year': years, 'cluster': clusters}
            self.config = FeatureAnalyzer.get_default_config()

    analyzer = MockAnalyzer()
    setattr(analyzer, 'get_top_activating_samples',
            getattr(FeatureAnalyzer, 'get_top_activating_samples').__get__(analyzer, MockAnalyzer))

    top_k = 3
    top_samples = analyzer.get_top_activating_samples(0, top_k=top_k)

    assert len(top_samples) == top_k
    assert all('country' in sample for sample in top_samples)
    assert all('year' in sample for sample in top_samples)
    assert all('activation' in sample for sample in top_samples)
