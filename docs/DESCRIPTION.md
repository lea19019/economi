# Mechanistic Interpretability for Economic Dynamics

## 🎯 Core Objective

Train neural networks to discover how market competition affects poverty, then **interpret what they learned** using mechanistic interpretability (sparse autoencoders + attention analysis) and **validate understanding through forecasting**.

## 📄 Reference Paper

**Chaouch & Stengos (2025)** - "Market competition and poverty dynamics: Short and long run effects across financial development levels"
📎 [arXiv:2511.13875](https://arxiv.org/abs/2511.13875) | 📋 [Paper Summary](./docs/PAPER_SUMMARY.md) | 📊 [Evaluation Metrics](./docs/EVALUATION_METRICS.md)

**Key findings to discover automatically**:

- 5-year lag in competition effects on poverty
- 2010 temporal regime shift (harmful → pro-poor)
- Three-cluster heterogeneity by financial development (MCAP)
- Pro-poor effects in low/medium-MCAP, neutral in high-MCAP

## 📊 Current Status

✅ **Data Ready**: 97 countries, ~6,000 windows (5-year), train/val/test splits by country
✅ **Code Structure**: Encoder, SAE, Decoder models implemented
✅ **Testing**: 71 tests passing with comprehensive coverage
⏳ **Next**: Train models and interpret features

---

## 🏗️ Three-Phase Architecture

### Phase 1: Encoder (Contrastive Learning)

**Goal**: Learn 128-dim embeddings that capture competition-poverty dynamics

**Model**: `EconomicEncoder`

- Input: 5-year windows (5 timesteps × 11 features)
- Architecture: Positional encoding → 2-layer Transformer (4 heads, 128 dim) → Mean pool → 128-dim embedding
- Projection head: 128→64 (for contrastive loss, discarded after training)

**Training**: `economi/trainers/contrastive.py`

- Loss: NT-Xent (SimCLR-style contrastive)
- Positive pairs: same country overlapping windows, augmented versions
- Negative pairs: different countries, different clusters
- Augmentation: temporal jitter, Gaussian noise, variable masking
- Hyperparams: batch 32, τ=0.07, AdamW, 5000 iters, grad clip 1.0

**Validation**:

- Linear probe: classify MCAP clusters (target >75% accuracy)
- Attention analysis: does model attend to t-5? (5-year lag hypothesis)
- UMAP: do embeddings separate by cluster/time period?

**Files**:

- Model: [economi/models/encoder.py](economi/models/encoder.py)
- Dataset: [economi/data/dataset.py](economi/data/dataset.py) (returns augmented pairs)
- Training: [economi/trainers/contrastive.py](economi/trainers/contrastive.py)
- Analysis: [economi/analyzers/attention.py](economi/analyzers/attention.py), [economi/analyzers/probing.py](economi/analyzers/probing.py)

---

### Phase 2: Sparse Autoencoder (SAE)

**Goal**: Decompose embeddings into 512 sparse, interpretable features

**Model**: `SparseAutoencoder`

- Input: 128-dim frozen embeddings from encoder
- Architecture: 128 → 512 (ReLU, no bias) → 128 reconstruction
- Target sparsity: 10-20% L0 (each feature active for 10-20% of examples)

**Training**: `economi/trainers/sae.py`

- Loss: MSE(reconstruction) + λ·L1(activations)
- Default λ = 0.001, tune for target sparsity
- Hyperparams: batch 64, lr 3e-4, 5000 iters

**Interpretation**: `economi/analyzers/features.py`

- **Automated**: For each of 512 features, compute:
  - Cluster correlation (ANOVA): does it distinguish high/medium/low-MCAP?
  - Temporal correlation (t-test): does it distinguish pre/post-2010?
  - Lag correlation: does it predict poverty at t+5?
  - Variable importance (gradients): which inputs activate this feature?

- **Manual**: For top 20-50 features:
  - Top 10 activating country-years → identify pattern
  - Heatmaps (countries × time)
  - Propose human-readable names (e.g., "Post-liberalization adjustment," "High HHI regime")
  - Validate against economic theory

**Success Metrics**:

- Reconstruction MSE <0.01
- 10-20% sparsity
- ≥30% of features are interpretable
- Features align with paper's findings (5-year lag, 2010 regime shift, cluster heterogeneity)

**Files**:

- Model: [economi/models/sae.py](economi/models/sae.py)
- Training: [economi/trainers/sae.py](economi/trainers/sae.py)
- Analysis: [economi/analyzers/features.py](economi/analyzers/features.py)

---

### Phase 3: Decoder (Forecasting)

**Goal**: Predict year 5 from years 1-4 + sparse features → validate that understanding helps prediction

**Model**: `EconomicDecoder`

- Input:
  - Historical data (years 1-4): 4 timesteps × 11 features
  - Sparse features (512-dim) from SAE
- Architecture:
  - Transformer Decoder with cross-attention to sparse features
  - 2 decoder layers, 4 heads, 128 hidden dim
  - Output: year 5 predictions (11 features)

**Training**: `economi/trainers/decoder.py`

- Loss: MSE on year 5 predictions
- Encoder frozen, SAE frozen
- Hyperparams: batch 32, lr 3e-4, 5000 iters

**Evaluation**:

1. **Forecast accuracy**: MSE by cluster (high/medium/low-MCAP), by time period (pre/post-2010)
2. **Feature importance**: Which sparse features matter most? (ablation + gradient analysis)
3. **Understanding helps prediction?**: Compare decoder with vs without sparse features
4. **Baseline comparison**: Decoder with raw embeddings vs sparse features

**Key Research Questions**:

- Q1: Do sparse features improve forecasting over raw embeddings?
- Q2: Which features are most important for prediction? (top 10-20)
- Q3: Does forecasting performance vary by cluster? (validates heterogeneity)
- Q4: Can we do counterfactuals? ("What if HHI was 20% lower?")

**Files**:

- Model: [economi/models/decoder.py](economi/models/decoder.py), [economi/models/decoder_xattention.py](economi/models/decoder_xattention.py)
- Training: [economi/trainers/decoder.py](economi/trainers/decoder.py)
- Analysis: [economi/analyzers/forecasting.py](economi/analyzers/forecasting.py)

---

## 🔬 Key Research Questions & Validation

### From Encoder

1. **Does model learn 5-year lag?** → Check attention weights at t-5
2. **Does model learn clusters?** → Linear probe accuracy + UMAP separation
3. **Does model learn 2010 regime shift?** → Embedding distance pre vs post-2010

### From SAE

4. **Are features interpretable?** → Manual inspection + automated metrics
5. **Do features align with theory?** → Compare to paper's findings
6. **What novel patterns emerge?** → Features that don't match paper

### From Decoder

7. **Does understanding help prediction?** → Forecast accuracy with vs without sparse features
8. **Which features matter most?** → Feature importance ranking
9. **Does heterogeneity emerge?** → Forecast accuracy varies by cluster?
10. **Can we do policy analysis?** → Counterfactuals ("lower HHI by 20%")

---

## 📦 Repository Structure

```txt
├── data/
│   ├── processed/
│   │   ├── train.csv, val.csv, test.csv      # ✅ Ready (97 countries, ~6k windows)
│   │   └── scaler.pkl                         # Normalization params
│   ├── download_data.py                       # World Bank data fetcher
│   └── preprocess_data.py                     # Data cleaning pipeline
│
├── economi/                                   # Main package
│   ├── __init__.py                           # Package exports
│   ├── utils.py                              # ✅ CfgNode, logging, seed
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py                        # ✅ EconomicWindowDataset
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py                        # ✅ EconomicEncoder (2-layer transformer)
│   │   ├── sae.py                            # ✅ SparseAutoencoder (128→512→128)
│   │   ├── decoder.py                        # ✅ EconomicDecoder (basic)
│   │   ├── decoder_xattention.py             # ✅ Decoder with cross-attention
│   │   └── losses.py                         # ✅ NTXentLoss (contrastive)
│   ├── trainers/
│   │   ├── __init__.py
│   │   ├── contrastive.py                    # ✅ ContrastiveTrainer
│   │   ├── sae.py                            # ✅ SAETrainer
│   │   └── decoder.py                        # ✅ DecoderTrainer
│   ├── analyzers/
│   │   ├── __init__.py
│   │   ├── features.py                       # ✅ FeatureAnalyzer (SAE interpretation)
│   │   ├── attention.py                      # ✅ AttentionAnalyzer (temporal patterns)
│   │   ├── forecasting.py                    # ✅ ForecastEvaluator (decoder eval)
│   │   └── probing.py                        # ✅ LinearProbe (embedding eval)
│   └── visualizations/
│       ├── __init__.py
│       └── plots.py                          # ✅ Visualization helpers
│
├── tests/                                     # ✅ 71 tests passing
│   ├── conftest.py                           # Pytest fixtures
│   ├── test_encoder.py                       # 9 tests (encoder + edge cases)
│   ├── test_sae.py                           # 9 tests (SAE + edge cases)
│   ├── test_decoder.py                       # 3 tests
│   ├── test_decoder_xattention.py            # 4 tests
│   ├── test_losses.py                        # 7 tests (NT-Xent loss)
│   ├── test_dataset.py                       # 10 tests (loading + augmentation)
│   ├── test_trainer_contrastive.py           # 3 tests (incl. real data!)
│   ├── test_trainer_sae.py                   # 2 tests
│   ├── test_trainer_decoder.py               # 3 tests
│   ├── test_features.py                      # 4 tests (feature analysis)
│   ├── test_dowstream.py                     # 1 test (linear probe)
│   ├── test_plots.py                         # 6 tests (visualizations)
│   ├── test_utils.py                         # 11 tests (config system)
│   └── test_integration.py                   # 9 tests (full pipeline)
│
├── docs/
│   ├── testing.md                            # ✅ Test coverage documentation
│   ├── SUMMARY.md                            # Project overview
│   ├── PAPER_SUMMARY.md                      # Reference paper details
│   └── EVALUATION_METRICS.md                 # Success metrics
│
├── pyproject.toml                            # ✅ Dependencies + pytest config
└── README.md                                 # This file
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/econ_mechanistic_interpretability.git
cd econ_mechanistic_interpretability

# Install dependencies with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Running Tests

```bash
# Run all tests (excluding plots)
uv run pytest -k "not plot"

# Run only fast tests
uv run pytest -m "not slow"

# Run specific component
uv run pytest tests/test_encoder.py -v

# With coverage
uv run pytest --cov=economi --cov-report=html
```

See [docs/testing.md](docs/testing.md) for detailed test documentation.

### Training Models

```bash
# 1. Train contrastive encoder
uv run python -c "
from economi.models.encoder import Encoder
from economi.trainers.contrastive import ContrastiveTrainer
from economi.data.dataset import EconomicWindowDataset

# Load data
config = EconomicWindowDataset.get_default_config()
train_data = EconomicWindowDataset(config, 'data/processed/train.csv')
val_data = EconomicWindowDataset(config, 'data/processed/val.csv')

# Create model and trainer
encoder = Encoder(Encoder.get_default_config())
trainer_config = ContrastiveTrainer.get_default_config()
trainer = ContrastiveTrainer(trainer_config, encoder, train_data, val_data)

# Train
trainer.run()
"

# 2. Train SAE (after encoder converges)
# Extract embeddings, then train SAE

# 3. Train decoder (after SAE converges)
# Extract sparse features, then train decoder
```

---

## 🎯 Success Metrics

### Minimum (Passing)

- ✓ Encoder converges, linear probe >60%
- ✓ SAE produces ≥10 interpretable features
- ✓ Decoder forecasts with MSE < naive baseline
- ✓ 2-page report with honest assessment

### Target (Strong)

- ✓ Linear probe >75%
- ✓ Attention shows evidence of t-5 lag
- ✓ ≥30% of SAE features interpretable
- ✓ Features validate paper's main findings (lag, regime shift, clusters)
- ✓ Sparse features improve forecasting accuracy
- ✓ ≥1 novel discovery beyond paper

### Stretch (Exceptional)

- ✓ Linear probe >85%
- ✓ 50%+ features interpretable
- ✓ Counterfactual analysis reveals policy insights
- ✓ Multiple novel hypotheses with economic significance

---

## 🚧 Key Challenges & Solutions

### Small dataset (6,000 windows)

**Solution**: Contrastive learning (data-efficient), heavy augmentation, small models

### Feature interpretability uncertain

**Solution**: Try multiple sparsity levels, manual + automated analysis, document what doesn't work

### No ground truth for features

**Solution**: Triangulate via correlations + visualizations + theory, compare to paper, honest uncertainty

---

## 📊 Variables in Data (11 features)

1. `poverty_190`, `poverty_320`, `poverty_550` (3 poverty thresholds)
2. `gdp_current`, `gdp_percap`, `gdp_growth` (GDP measures)
3. `trade_pct_gdp`, `exports_pct_gdp` (trade openness)
4. `inflation` (price stability)
5. `market_cap_pct_gdp` (financial development - cluster variable)
6. `population` (country size)

**Note**: HHI (market concentration) is derived from the data preprocessing.

**Target**: Predict all 11 features at year 5 (especially poverty measures)

---

## 🎓 Expected Findings

### From Paper (to validate)

- 5-year lag effect in competition → poverty
- 2010 regime shift (pro-poor after, harmful before)
- Heterogeneity by MCAP clusters

### Novel Discoveries (to explore)

- Which specific features capture the 5-year lag?
- Are there other regime shifts beyond 2010?
- Do features reveal mechanisms beyond MCAP clustering?
- Which variables interact in unexpected ways?

---

## 📚 Documentation

- **[Testing Guide](docs/testing.md)** - Comprehensive test coverage (71 tests)
- **[Project Summary](docs/SUMMARY.md)** - High-level overview and motivation
- **[Paper Summary](docs/PAPER_SUMMARY.md)** - Detailed summary of reference paper
- **[Evaluation Metrics](docs/EVALUATION_METRICS.md)** - Success criteria and benchmarks

## 🎓 Key References

- **Chaouch & Stengos (2025)** - Competition-poverty dynamics ([arXiv:2511.13875](https://arxiv.org/abs/2511.13875))
- **SimCLR** - Contrastive learning (Chen et al., 2020)
- **Anthropic SAE** - Mechanistic interpretability (2023-2025)
- **minGPT** - Clean PyTorch training patterns (Karpathy, 2020)

---

**Hardware**: Single GPU (Colab free tier sufficient, ~2-3M params total)
**Expected training time**: ~7-10 GPU hours total (3h encoder + 2h SAE + 2h decoder + analysis)
