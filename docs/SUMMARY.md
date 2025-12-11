# Mechanistic Interpretability of Economic Dynamics — Project Summary

## 🎯 Core Objective

Apply mechanistic interpretability techniques (from LLM research) to economic time series to **automatically discover and interpret latent features** that explain how market competition affects poverty across countries and time periods. Move beyond hand-crafted features and analyst-specified clusters to let neural networks discover patterns, then interpret what they've learned.

## 🔬 Motivation & Context

**Economic Finding (Chaouch & Stengos 2025)**: Competition's effect on poverty is:

- **Time-varying**: Pro-poor after 2010, but increased poverty during 1990s-2000s structural adjustment
- **Lagged**: Effects persist ~5 years
- **Heterogeneous**: Different impacts across financial development levels (MCAP clusters)

**ML Opportunity**: If neural networks can predict poverty from competition trajectories, they must learn representations of competition regimes, lag structures, and country-specific mechanisms. Can we decompose these into **interpretable features** like we do with language models?

## ❓ Research Questions

1. Can NNs discover interpretable economic concepts (e.g., "post-liberalization adjustment," "crisis regime," "5-year lagged shock")?
2. Do learned attention patterns reveal the 5-year lag without being explicitly programmed?
3. Do embeddings naturally separate countries by financial development, or discover alternative groupings?
4. Do discovered features align with economic theory or reveal new patterns?
5. Can mechanistic interpretability transfer from language/vision to temporal economic data?

---

## 🏗️ Technical Architecture (3 Phases)

### Phase 1: Contrastive Encoder

**Goal**: Learn 128-dim embeddings where similar competition-poverty dynamics cluster together.

**Model**: 2-layer transformer (4 heads, 128 hidden, 512 FFN)
**Training**: NT-Xent contrastive loss with augmentation pairs
**Evaluation**: Linear probe (>75% target), UMAP cluster separation, attention patterns

### Phase 2: Sparse Autoencoder (SAE)

**Goal**: Decompose embeddings into 512 sparse, interpretable features.

**Architecture**: 128→512 expansion with L1 sparsity penalty (10-20% L0)
**Analysis**: Automated correlations (cluster, temporal, lag) + manual inspection
**Output**: Feature catalog with economic interpretations

### Phase 3: Forecasting Decoder

**Goal**: Validate that sparse features capture predictive information.

**Model**: Takes years 1-4 + sparse features → predicts year 5 poverty
**Training**: MSE loss on future poverty prediction
**Validation**:

- R² within 10% of paper's baseline
- Feature importance: which SAE features matter most?
- Ablation studies: remove features → measure impact

**Why forecasting?** If SAE features are meaningful, they should help predict future outcomes. This validates that interpretability doesn't sacrifice utility.

---

## 📊 Data & Preprocessing

### Sources

- **World Bank WDI**: Poverty ratios ($1.90, $3.20, $5.50), GDP, trade, inflation, growth
- **Firm databases**: HHI (market concentration), MCAP (% of GDP)

### Panel structure

- 97 countries × 27 years (1991-2017)
- ~6,000 complete 5-year windows after preprocessing
- Train/val/test splits by country (70/15/15), stratified by MCAP cluster

### Preprocessing pipeline

1. **Country selection**: Keep countries with ≥70% completeness
2. **Imputation**: Forward/backfill small gaps (<2 years), never impute poverty
3. **Normalization**: Min-max [0,1] per variable on training set
4. **Sliding windows**: 5-year sequences, stride 1, exclude windows with any missing years
5. **Train/val/test split**: By country (not time), stratified by MCAP cluster

### Data augmentation (critical for small dataset)

**Temporal**: ±1 year jitter, sliding windows
**Feature**: variable masking, Gaussian noise (σ=0.05-0.1), scaling perturbations
**Result**: Expand ~700 base windows → 6,000+ training pairs with augmentation

---

## 🛠️ Implementation Status

### ✅ Module 1: Data Infrastructure

**Files**: `data/download_data.py`, `economi/data/dataset.py`
**Status**: Complete - train/val/test splits ready (97 countries, ~6k windows)

### ✅ Module 2: Contrastive Encoder

**Files**: `economi/models/encoder.py`, `economi/trainers/contrastive.py`
**Status**: Code complete with 9 tests passing
**Deliverables**: Ready for training - embeddings, linear probe, UMAP visualizations

### ✅ Module 3: Sparse Autoencoder

**Files**: `economi/models/sae.py`, `economi/trainers/sae.py`
**Status**: Code complete with 9 tests passing
**Deliverables**: Ready for training - feature activations, interpretability metrics

### ✅ Module 4: Forecasting Decoder

**Files**: `economi/models/decoder.py`, `economi/trainers/decoder.py`
**Status**: Code complete with 7 tests passing (basic + cross-attention variants)
**Deliverables**: Ready for training - R² metrics, feature importance, ablation studies

### ✅ Module 5: Feature Interpretation

**Files**: `economi/analyzers/{features,attention,probing}.py`
**Status**: Complete with 4 tests passing
**Deliverables**: Automated metrics (correlations, ANOVA), visualization tools

### ✅ Module 6: Validation & Reporting

**Files**: `economi/analyzers/forecasting.py`, documentation
**Status**: Framework complete
**Deliverables**: Comparison tools, evaluation metrics from [EVALUATION_METRICS.md](./EVALUATION_METRICS.md)

---

## 📈 Success Metrics

See [EVALUATION_METRICS.md](./EVALUATION_METRICS.md) for detailed quantitative tests.

### Minimum (Passing)

- All models train and converge
- Linear probe >60%, SAE sparsity 10-30%
- ≥10 interpretable features

### Target (Strong)

- Linear probe >75%
- ≥30% interpretable features
- Evidence of 5-year lag in attention
- Validate paper's main findings (see [PAPER_SUMMARY.md](./PAPER_SUMMARY.md))

### Stretch (Exceptional)

- Linear probe >85%
- ≥50% interpretable features
- Decoder R² matches/exceeds paper's forecasts
- Novel economic discoveries beyond paper

---

## 🧪 Testing

**Status**: ✅ **71 tests passing** across all components

See [testing.md](./testing.md) for comprehensive test coverage documentation.

**Coverage**:

- Models: 23 tests (encoder, SAE, decoder, losses)
- Data: 10 tests (loading, augmentation, reproducibility)
- Trainers: 8 tests (initialization + training loops)
- Analyzers: 5 tests (features, probing)
- Utils: 11 tests (config system)
- Integration: 9 tests (full pipeline validation)
- Visualizations: 6 tests

**Edge cases tested**: Batch size 1, large batches (256), zero inputs, gradient flow, different dimensions

---

## 🚧 Expected Challenges & Mitigations

### Small dataset (~6,000 windows)

**Mitigation**: Heavy augmentation, contrastive learning (data-efficient), small model, strong regularization
**Fallback**: Reduce to 4-year windows, use 1-layer transformer, increase dropout

### Feature interpretability

**Mitigation**: Try multiple sparsity levels, manual inspection of many features, cross-reference economic theory
**Fallback**: Use PCA on embeddings, focus on attention patterns, cluster analysis

### Validation without ground truth

**Mitigation**: Triangulate (correlations, visualizations, theory), compare to paper's findings, honest uncertainty statements
**Strategy**: Always provide alternative interpretations, show evidence for and against

---

## 📦 Key Files

- **[README.md](../README.md)** - Complete project documentation with quickstart
- **[testing.md](./testing.md)** - Test coverage and execution guide
- **[PAPER_SUMMARY.md](./PAPER_SUMMARY.md)** - Comprehensive summary of Chaouch & Stengos (2025) findings
- **[EVALUATION_METRICS.md](./EVALUATION_METRICS.md)** - Quantitative tests to validate discoveries

## 🎓 Key References

- **Chaouch & Stengos (2025)** - Competition-poverty dynamics ([arXiv:2511.13875](https://arxiv.org/abs/2511.13875))
- **SimCLR** - Contrastive learning (Chen et al., 2020)
- **Anthropic SAE** - Mechanistic interpretability (2023-2025)
- **minGPT** - Clean PyTorch training patterns (Karpathy, 2020)

---

## 🚀 Current Status

✅ **Data ready**: 97 countries, ~6,000 5-year windows, train/val/test splits
✅ **Code complete**: All models, trainers, and analyzers implemented
✅ **Testing complete**: 71 tests passing with comprehensive coverage
⏳ **Next steps**: Train models and interpret features

See [README.md](../README.md) for training instructions and quick start guide.
