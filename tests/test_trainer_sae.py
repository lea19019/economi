import pytest
import torch
import numpy as np

from economi.models import SparseAutoencoder
from economi.trainers.sae import SAETrainer


def test_sae_trainer_initialization():
    """Test SAE trainer can be initialized with synthetic embeddings."""
    # Create synthetic embeddings
    n_samples = 100
    d_model = 128

    train_embeddings = np.random.randn(n_samples, d_model).astype(np.float32)
    val_embeddings = np.random.randn(20, d_model).astype(np.float32)

    # Create SAE
    config = SparseAutoencoder.get_default_config()
    sae = SparseAutoencoder(config)

    # Create trainer with minimal config
    trainer_config = SAETrainer.get_default_config()
    trainer_config.trainer.max_iters = 10

    # Should not raise
    trainer = SAETrainer(trainer_config, sae, train_embeddings, val_embeddings)

    assert trainer is not None
    assert trainer.model == sae


@pytest.mark.slow
def test_sae_trainer_can_run():
    """Test SAE trainer can run a few training steps."""
    # Create synthetic embeddings
    n_samples = 100
    d_model = 128

    train_embeddings = np.random.randn(n_samples, d_model).astype(np.float32)
    val_embeddings = np.random.randn(20, d_model).astype(np.float32)

    # Create SAE
    config = SparseAutoencoder.get_default_config()
    sae = SparseAutoencoder(config)

    # Create trainer with minimal config
    trainer_config = SAETrainer.get_default_config()
    trainer_config.trainer.max_iters = 5  # Just a few iterations

    trainer = SAETrainer(trainer_config, sae, train_embeddings, val_embeddings)

    # Run a few training steps
    trainer.run()

    # Basic checks
    assert trainer.iter_num > 0
    assert 'total' in trainer.loss_dict
