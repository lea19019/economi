import pytest
import torch
import numpy as np
from pathlib import Path

from economi.models.decoder import Decoder
from economi.trainers.decoder import DecoderTrainer


def test_decoder_trainer_initialization():
    """Test decoder trainer can be initialized with synthetic data."""
    # Create synthetic features and windows
    n_train = 100
    n_val = 20
    n_features = 512  # SAE output dimension

    # Features from SAE (sparse activations)
    train_features = np.random.randn(n_train, n_features).astype(np.float32)
    val_features = np.random.randn(n_val, n_features).astype(np.float32)

    # Windows: (batch, 5 years, 11 economic indicators)
    train_windows = np.random.randn(n_train, 5, 11).astype(np.float32)
    val_windows = np.random.randn(n_val, 5, 11).astype(np.float32)

    # Create decoder
    decoder_config = Decoder.get_default_config()
    decoder = Decoder(decoder_config)

    # Create trainer config
    trainer_config = DecoderTrainer.get_default_config()
    trainer_config.trainer.max_iters = 10

    # Should not raise
    trainer = DecoderTrainer(
        trainer_config,
        decoder,
        train_features,
        train_windows,
        val_features,
        val_windows
    )

    assert trainer is not None
    assert trainer.model == decoder
    assert trainer.iter_num == 0
    assert trainer.optimizer is not None
    assert trainer.criterion is not None
    assert trainer.train_features.shape == (n_train, n_features)
    assert trainer.val_features.shape == (n_val, n_features)


@pytest.mark.slow
def test_decoder_trainer_can_run():
    """Test decoder trainer can run a few training steps."""
    # Create synthetic features and windows
    n_train = 100
    n_val = 20
    n_features = 512

    train_features = np.random.randn(n_train, n_features).astype(np.float32)
    val_features = np.random.randn(n_val, n_features).astype(np.float32)
    train_windows = np.random.randn(n_train, 5, 11).astype(np.float32)
    val_windows = np.random.randn(n_val, 5, 11).astype(np.float32)

    # Create decoder
    decoder_config = Decoder.get_default_config()
    decoder = Decoder(decoder_config)

    # Create trainer config
    trainer_config = DecoderTrainer.get_default_config()
    trainer_config.trainer.max_iters = 5  # Just a few iterations
    trainer_config.trainer.batch_size = 8

    trainer = DecoderTrainer(
        trainer_config,
        decoder,
        train_features,
        train_windows,
        val_features,
        val_windows
    )

    # Run training
    trainer.run()

    # Basic checks
    assert trainer.iter_num > 0
    assert trainer.loss is not None
    assert isinstance(trainer.loss.item(), float)

    # Test evaluation
    eval_results = trainer.evaluate()
    assert 'val_mse' in eval_results
    assert 'val_r2' in eval_results
    assert isinstance(eval_results['val_mse'], float)
    assert isinstance(eval_results['val_r2'], float)


@pytest.mark.requires_checkpoint
@pytest.mark.requires_data
def test_decoder_trainer_with_real_resources():
    """Integration test with real checkpoints and data - skipped if not available."""
    encoder_checkpoint = Path('checkpoints/encoder_best.pt')
    sae_checkpoint = Path('checkpoints/sae_best.pt')
    data_path = Path('data/processed/train.csv')

    if not encoder_checkpoint.exists():
        pytest.skip("Requires encoder checkpoint")
    if not sae_checkpoint.exists():
        pytest.skip("Requires SAE checkpoint")
    if not data_path.exists():
        pytest.skip("Requires data files")

    # Full integration test would go here
    pytest.skip("Full integration test not yet implemented")
