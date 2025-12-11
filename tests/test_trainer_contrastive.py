import pytest
import torch
import numpy as np
from pathlib import Path

from economi.models.encoder import Encoder
from economi.trainers.contrastive import ContrastiveTrainer


class MockDataset(torch.utils.data.Dataset):
    """Mock dataset that mimics EconomicWindowDataset interface."""
    def __init__(self, n_samples=100):
        self.n_samples = n_samples
        # Each window is (5 years, 11 features)
        self.data = torch.randn(n_samples, 5, 11)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Return (window1, window2, metadata)
        # For contrastive learning, window1 and window2 are augmented views
        window = self.data[idx]
        # Simple augmentation: add small noise
        window1 = window + torch.randn_like(window) * 0.1
        window2 = window + torch.randn_like(window) * 0.1
        metadata = {'idx': idx}
        return window1, window2, metadata


def test_contrastive_trainer_initialization():
    """Test contrastive trainer can be initialized with mock data."""
    # Create mock datasets
    train_dataset = MockDataset(n_samples=100)
    val_dataset = MockDataset(n_samples=20)

    # Create encoder
    encoder_config = Encoder.get_default_config()
    encoder = Encoder(encoder_config)

    # Create trainer config
    trainer_config = ContrastiveTrainer.get_default_config()
    trainer_config.trainer.max_iters = 10
    trainer_config.trainer.num_workers = 0  # Avoid multiprocessing issues in tests

    # Should not raise
    trainer = ContrastiveTrainer(trainer_config, encoder, train_dataset, val_dataset)

    assert trainer is not None
    assert trainer.model == encoder
    assert trainer.iter_num == 0
    assert trainer.optimizer is not None
    assert trainer.criterion is not None


@pytest.mark.slow
def test_contrastive_trainer_can_run():
    """Test contrastive trainer can run a few training steps."""
    # Create mock datasets
    train_dataset = MockDataset(n_samples=100)
    val_dataset = MockDataset(n_samples=20)

    # Create encoder
    encoder_config = Encoder.get_default_config()
    encoder = Encoder(encoder_config)

    # Create trainer config
    trainer_config = ContrastiveTrainer.get_default_config()
    trainer_config.trainer.max_iters = 5  # Just a few iterations
    trainer_config.trainer.num_workers = 0
    trainer_config.trainer.batch_size = 8

    trainer = ContrastiveTrainer(trainer_config, encoder, train_dataset, val_dataset)

    # Run training
    trainer.run()

    # Basic checks
    assert trainer.iter_num > 0
    assert trainer.loss is not None
    assert isinstance(trainer.loss.item(), float)


@pytest.mark.requires_data
@pytest.mark.slow
def test_contrastive_trainer_with_real_data():
    """Integration test with real data - skipped if data not available."""
    from economi.data.dataset import EconomicWindowDataset

    train_path = Path('data/processed/train.csv')
    val_path = Path('data/processed/val.csv')

    if not train_path.exists() or not val_path.exists():
        pytest.skip("Requires data files")

    # Create real datasets
    dataset_config = EconomicWindowDataset.get_default_config()

    train_dataset = EconomicWindowDataset(dataset_config, str(train_path))
    val_dataset = EconomicWindowDataset(dataset_config, str(val_path))

    # Create encoder
    encoder_config = Encoder.get_default_config()
    encoder = Encoder(encoder_config)

    # Create trainer config
    trainer_config = ContrastiveTrainer.get_default_config()
    trainer_config.trainer.max_iters = 5  # Just a few iterations for testing
    trainer_config.trainer.num_workers = 0
    trainer_config.trainer.batch_size = 8

    # Should not raise
    trainer = ContrastiveTrainer(trainer_config, encoder, train_dataset, val_dataset)

    # Run a few iterations
    trainer.run()

    # Basic checks
    assert trainer.iter_num > 0
    assert trainer.loss is not None
    assert isinstance(trainer.loss.item(), float)
