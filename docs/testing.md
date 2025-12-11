# Test Coverage

## Overview

The project has comprehensive test coverage with **71 passing tests** across all core components.

## Quick Start

```bash
# Run all tests (excluding plots)
uv run pytest -k "not plot"

# Run only fast tests
uv run pytest -m "not slow"

# Run specific component
uv run pytest tests/test_encoder.py
```

## Test Categories

### Core Models (30 tests)
- **Encoder** (9 tests): Forward pass, normalization, config overrides, edge cases (batch size 1/128, zero input, gradients)
- **Sparse Autoencoder** (9 tests): Reconstruction, tied weights, feature importance, different dimensions, gradient flow
- **Decoder** (3 tests): Forward pass, autoregressive generation, custom configs
- **Decoder w/ Cross-Attention** (4 tests): Forward pass, autoregressive, variable sequence lengths
- **NT-Xent Loss** (7 tests): Basic loss, temperature effects, similar pairs

### Data Pipeline (10 tests)
- Dataset loading and structure
- Augmentation (enabled/disabled)
- Cluster grouping and indices
- DataLoader compatibility
- Reproducibility without augmentation

### Training (8 tests)
- **SAE Trainer**: Initialization, training loop
- **Contrastive Trainer**: Initialization, mock data, **real data integration**
- **Decoder Trainer**: Initialization, training + evaluation

### Analysis (5 tests)
- Feature correlation (cluster, temporal)
- Sparsity computation
- Top activating samples
- Linear probing

### Integration (9 tests)
- Full pipeline: Encoder → SAE → Decoder
- Contrastive learning integration
- Gradient flow verification
- Multi-batch size compatibility (1, 4, 8, 16, 32)
- Training parameter updates

### Infrastructure (11 tests)
- Config creation and merging
- Command-line arg parsing
- Nested configurations
- Type conversions

## Test Markers

- `@pytest.mark.slow`: Long-running tests (training loops)
- `@pytest.mark.requires_data`: Needs CSV files in `data/processed/`
- `@pytest.mark.requires_checkpoint`: Needs saved model checkpoints

## Coverage by Component

| Component | Tests | Status |
|-----------|-------|--------|
| Models | 23 | ✅ |
| Data | 10 | ✅ |
| Trainers | 8 | ✅ |
| Analyzers | 5 | ✅ |
| Utils | 11 | ✅ |
| Integration | 9 | ✅ |
| Visualizations | 6 | ✅ (excluded by default) |

## Edge Cases Covered

- Batch size = 1 (minimum)
- Large batches (128, 256)
- Zero/empty inputs
- Gradient flow validation
- Different model dimensions
- Deterministic behavior in eval mode
- Data augmentation strength variations

## Running Tests

```bash
# Full test suite
uv run pytest -k "not plot" -v

# With coverage report
uv run pytest --cov=economi --cov-report=html

# Specific patterns
uv run pytest -k "encoder"      # All encoder tests
uv run pytest -k "integration"  # Integration tests only
uv run pytest tests/test_utils.py  # Config tests
```

## Test Results

**Latest run:** 71 passed, 1 skipped, 6 deselected

All core functionality validated including:
- ✅ Model initialization and forward passes
- ✅ Trainer initialization and training loops
- ✅ Data loading and augmentation
- ✅ Loss computation
- ✅ Feature analysis
- ✅ Real data integration (contrastive trainer)
