import pytest
import torch
import numpy as np
from pathlib import Path
import os


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seeds for reproducibility."""
    torch.manual_seed(42)
    np.random.seed(42)
    yield


@pytest.fixture(autouse=True)
def set_matplotlib_backend():
    """Set matplotlib to non-interactive backend for tests."""
    os.environ['MPLBACKEND'] = 'Agg'
    yield


@pytest.fixture
def small_batch():
    """Create a small batch of random data for quick tests."""
    return torch.randn(8, 128)


@pytest.fixture
def large_batch():
    """Create a large batch for statistical tests."""
    return torch.randn(1000, 128)


@pytest.fixture
def data_files_exist():
    """Check if required data files exist."""
    data_dir = Path("data/processed")
    required = ["train.csv", "val.csv", "test.csv"]
    return all((data_dir / f).exists() for f in required)
