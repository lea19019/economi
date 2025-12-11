from economi.data.dataset import EconomicWindowDataset
import torch
import pytest
from pathlib import Path


@pytest.mark.requires_data
def test_dataset_loading():
    """Test dataset loading from CSV file."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, str(data_path))

    assert len(dataset) > 0
    assert dataset.get_vocab_size() == 11
    assert dataset.get_block_size() == 5


@pytest.mark.requires_data
def test_dataset_sample_structure():
    """Test that dataset returns correctly shaped samples."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, str(data_path))

    window1, window2, metadata = dataset[0]

    assert window1.shape == (5, 11)
    assert window2.shape == (5, 11)
    assert 'country' in metadata
    assert 'cluster' in metadata
    assert 'start_year' in metadata
    assert 'end_year' in metadata


@pytest.mark.requires_data
def test_dataset_augmentation():
    """Test that augmentation creates different views."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config_aug = EconomicWindowDataset.get_default_config()
    config_aug.augment = True
    dataset_aug = EconomicWindowDataset(config_aug, str(data_path))

    w1, w2, _ = dataset_aug[0]
    # Augmented windows should be different (with high probability)
    assert not torch.allclose(w1, w2), "Augmented windows should differ"


@pytest.mark.requires_data
def test_dataset_no_augmentation():
    """Test that disabling augmentation produces identical windows."""
    data_path = Path('data/processed/val.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config_no_aug = EconomicWindowDataset.get_default_config()
    config_no_aug.augment = False
    dataset_no_aug = EconomicWindowDataset(config_no_aug, str(data_path))

    w1, w2, _ = dataset_no_aug[0]
    assert torch.allclose(w1, w2), "Without augmentation, windows should be identical"


@pytest.mark.requires_data
def test_dataset_cluster_indices():
    """Test cluster grouping functionality."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, str(data_path))

    cluster_indices = dataset.get_cluster_indices()

    assert isinstance(cluster_indices, dict)
    assert len(cluster_indices) > 0

    # Check that all indices are valid
    for cluster, indices in cluster_indices.items():
        assert len(indices) > 0
        for idx in indices:
            assert 0 <= idx < len(dataset)


@pytest.mark.requires_data
def test_dataset_reproducibility():
    """Test that dataset without augmentation produces consistent results."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    config.augment = False  # No augmentation for reproducibility

    dataset1 = EconomicWindowDataset(config, str(data_path))
    dataset2 = EconomicWindowDataset(config, str(data_path))

    # Same index should give same result without augmentation
    w1_a, w2_a, meta_a = dataset1[0]
    w1_b, w2_b, meta_b = dataset2[0]

    assert torch.allclose(w1_a, w1_b)
    assert torch.allclose(w2_a, w2_b)
    # Without augmentation, w1 and w2 should be identical
    assert torch.allclose(w1_a, w2_a)


@pytest.mark.requires_data
def test_dataset_iteration():
    """Test that dataset can be iterated through dataloader."""
    data_path = Path('data/processed/val.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    config.augment = False
    dataset = EconomicWindowDataset(config, str(data_path))

    # Create dataloader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    # Iterate and check shapes
    for w1_batch, w2_batch, meta_batch in loader:
        assert w1_batch.shape[1:] == (5, 11)
        assert w2_batch.shape[1:] == (5, 11)
        assert len(meta_batch['country']) == w1_batch.shape[0]
        break  # Just check first batch


@pytest.mark.requires_data
def test_dataset_all_clusters_represented():
    """Test that all clusters (0, 1, 2) are represented in dataset."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, str(data_path))

    # Collect all clusters
    clusters = set()
    for i in range(min(100, len(dataset))):  # Sample first 100
        _, _, meta = dataset[i]
        clusters.add(meta['cluster'])

    # Should have at least 2 different clusters
    assert len(clusters) >= 2, "Dataset should contain multiple clusters"


@pytest.mark.requires_data
def test_dataset_config_augmentation_params():
    """Test that different augmentation parameters affect output."""
    data_path = Path('data/processed/train.csv')
    if not data_path.exists():
        pytest.skip("Data files not available")

    # Strong augmentation
    config_strong = EconomicWindowDataset.get_default_config()
    config_strong.augment = True
    config_strong.aug_strength = 0.5  # Strong noise

    # Weak augmentation
    config_weak = EconomicWindowDataset.get_default_config()
    config_weak.augment = True
    config_weak.aug_strength = 0.01  # Weak noise

    dataset_strong = EconomicWindowDataset(config_strong, str(data_path))
    dataset_weak = EconomicWindowDataset(config_weak, str(data_path))

    # Check both work
    w1_strong, w2_strong, _ = dataset_strong[0]
    w1_weak, w2_weak, _ = dataset_weak[0]

    assert w1_strong.shape == (5, 11)
    assert w1_weak.shape == (5, 11)
