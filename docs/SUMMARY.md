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

- 48 countries × 27 years (1991-2017) = 1,296 theoretical observations
- **High missingness**: Poverty 60-67%, HHI 13%, MCAP 31%
- **Expected usable data**: ~30-35 countries with ≥70% completeness → ~700-800 complete 5-year windows

### Preprocessing pipeline

1. **Country selection**: Keep countries with ≥70% completeness
2. **Imputation**: Forward/backfill small gaps (<2 years), never impute poverty
3. **Normalization**: Min-max [0,1] per variable on training set
4. **Sliding windows**: 5-year sequences, stride 1, exclude windows with any missing years
5. **Train/val/test split**: 70/15/15 by country (not time), stratified by MCAP cluster

### Data augmentation (critical for small dataset)

**Temporal**: random cropping (3-7 years), ±1 year jitter, sliding windows  
**Feature**: variable masking (0-2 vars), Gaussian noise (σ=0.05-0.1), scaling perturbations  
**Synthetic**: within-cluster interpolation, bootstrap resampling  
**Result**: Expand ~700 base windows → 5,000-10,000 training pairs (5-10× augmentation)

---

## 🛠️ Implementation Plan (6 Modules)

### Module 1: Data Infrastructure

**Files**: `data/download.py`, `src/data/{preprocessing,augmentation,loader}.py`  
**Status**: ✅ Complete (train/val/test splits ready)

### Module 2: Contrastive Encoder

**Files**: `src/models/encoder.py`, `src/training/contrastive.py`  
**Status**: ⏳ Code ready, needs training  
**Deliverables**: Embeddings, linear probe >75%, UMAP visualizations

### Module 3: Sparse Autoencoder

**Files**: `src/models/sae.py`, `src/training/sae_train.py`  
**Status**: ⏳ Code ready, needs training  
**Deliverables**: Feature activations, ≥30% interpretable features, feature catalog

### Module 4: Forecasting Decoder

**Files**: `src/models/decoder.py`, `src/training/decoder_train.py`  
**Status**: ⏳ Code ready, needs training  
**Deliverables**: R² within 10% of paper, feature importance ranking, ablation results

### Module 5: Feature Interpretation

**Files**: `src/analysis/{features,attention}.py`, `notebooks/04_sae_interpretation.ipynb`  
**Status**: ⏳ Partially complete  
**Deliverables**: Feature catalog, attention visualizations, validation against paper findings

### Module 6: Validation & Reporting

**Files**: `src/analysis/downstream.py`, final report  
**Status**: ⏳ Template ready  
**Deliverables**: Comparison to [PAPER_SUMMARY.md](./PAPER_SUMMARY.md) findings, see [EVALUATION_METRICS.md](./EVALUATION_METRICS.md)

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

## 🚧 Expected Challenges & Mitigations

### Small dataset (700-800 windows)

**Mitigation**: Heavy augmentation (5-10×), contrastive learning (data-efficient), small model, strong regularization  
**Fallback**: Reduce to 4-year windows, use 1-layer transformer, increase dropout

### Feature interpretability

**Mitigation**: Try multiple sparsity levels, manual inspection of many features, cross-reference economic theory  
**Fallback**: Use PCA on embeddings, focus on attention patterns, cluster analysis

### High missingness (60%+ poverty data)

**Mitigation**: Strict completeness requirements, document exclusions, analyze if missingness is systematic  
**Fallback**: Relax to 4-year windows, multiple imputation, train on complete cases

### Validation without ground truth

**Mitigation**: Triangulate (correlations, visualizations, theory), compare to paper's findings, honest uncertainty statements  
**Strategy**: Always provide alternative interpretations, show evidence for and against

---

## 📦 Key Files

- **[PAPER_SUMMARY.md](./PAPER_SUMMARY.md)** - Comprehensive summary of Chaouch & Stengos (2025) findings
- **[EVALUATION_METRICS.md](./EVALUATION_METRICS.md)** - Quantitative tests to validate discoveries
- **[UNIFIED_PLAN.md](./UNIFIED_PLAN.md)** - Full technical implementation plan
- **README.md** - Complete project documentation

## 🎓 Key References

- **Chaouch & Stengos (2025)** - Competition-poverty dynamics ([arXiv:2511.13875](https://arxiv.org/abs/2511.13875))
- **SimCLR** - Contrastive learning (Chen et al., 2020)
- **Anthropic SAE** - Mechanistic interpretability (2023-2025)

---

## 🚀 Quick Start

✅ **Data ready**: 97 countries, ~6,000 5-year windows, train/val/test splits  
✅ **Code structure**: Encoder, SAE, Decoder models implemented  
⏳ **Next steps**: Train models and interpret features

See README.md for full implementation details.
