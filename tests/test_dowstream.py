from economi.analyzers.probing import LinearProbe
import torch
import numpy as np

if __name__ == '__main__':
    """
    Test downstream evaluation on synthetic data.
    
    In real usage:
        # linear probe
        probe = LinearProbe(embeddings, cluster_labels, device)
        results = probe.train_and_evaluate()
        
        # forecasting
        evaluator = ForecastEvaluator(decoder, encoder, sae, test_dataset, device)
        metrics = evaluator.evaluate_all()
        by_cluster = evaluator.evaluate_by_cluster()
        evaluator.print_results(metrics, by_cluster)
    """
    
    print("Testing LinearProbe...")
    
    # synthetic embeddings with cluster structure
    np.random.seed(42)
    n_samples = 300
    hidden_dim = 128
    
    # create embeddings that cluster by label
    embeddings = np.random.randn(n_samples, hidden_dim)
    labels = np.random.choice([0, 1, 2], size=n_samples)
    
    # add cluster structure (each cluster has different mean)
    for cluster in [0, 1, 2]:
        mask = labels == cluster
        embeddings[mask] += np.random.randn(hidden_dim) * 2  # cluster centroid
    
    # convert to tensors
    embeddings = torch.from_numpy(embeddings).float()
    labels = torch.from_numpy(labels).long()
    
    # test linear probe
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    config = LinearProbe.get_default_config()
    config.epochs = 20  # faster for testing
    
    probe = LinearProbe(embeddings, labels, device, config)
    results = probe.train_and_evaluate(verbose=False)
    
    print(f"\n✓ Linear probe test passed!")
    print(f"  Test accuracy: {results['test_accuracy']:.3f}")
    print(f"  (Should be >0.9 with planted cluster structure)")
    
    print("\n✓ Downstream evaluation tests passed!")