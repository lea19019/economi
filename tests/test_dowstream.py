from economi.analyzers.probing import LinearProbe
import torch
import numpy as np


def test_linear_probe():
    """Test linear probe on synthetic clustered embeddings."""
    np.random.seed(42)
    n_samples = 300
    hidden_dim = 128

    # Create embeddings with cluster structure
    embeddings = np.random.randn(n_samples, hidden_dim)
    labels = np.random.choice([0, 1, 2], size=n_samples)

    for cluster in [0, 1, 2]:
        mask = labels == cluster
        embeddings[mask] += np.random.randn(hidden_dim) * 2

    embeddings = torch.from_numpy(embeddings).float()
    labels = torch.from_numpy(labels).long()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = LinearProbe.get_default_config()
    config.epochs = 20

    probe = LinearProbe(embeddings, labels, device, config)
    results = probe.train_and_evaluate(verbose=False)

    # Check for test accuracy (API returns 'test_accuracy' not 'test_acc')
    assert 'test_accuracy' in results
    assert results['test_accuracy'] > 0.3, "Should perform better than random (33%)"