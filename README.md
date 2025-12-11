# Unified Project Plan: Mechanistic Interpretability for Economic Dynamics

## 🎯 Core Objective

Train neural networks to discover how market competition affects poverty, then **interpret what they learned** using mechanistic interpretability (sparse autoencoders + attention analysis) and **validate understanding through forecasting**.

## 📄 Reference Paper

**Chaouch & Stengos (2025)** - "Market competition and poverty dynamics: Short and long run effects across financial development levels"  
📎 [arXiv:2511.13875](https://arxiv.org/abs/2511.13875) | 📋 [Paper Summary](./PAPER_SUMMARY.md) | 📊 [Evaluation Metrics](./EVALUATION_METRICS.md)

**Key findings to discover automatically**:

- 5-year lag in competition effects on poverty
- 2010 temporal regime shift (harmful → pro-poor)
- Three-cluster heterogeneity by financial development (MCAP)
- Pro-poor effects in low/medium-MCAP, neutral in high-MCAP

## 📊 Current Status

✅ **Data Ready**: 97 countries, ~6,000 windows (5-year), train/val/test splits by country  
✅ **Code Structure**: Encoder, SAE, Decoder models implemented  
⏳ **Next**: Train models and interpret features

---

## 🏗️ Three-Phase Architecture

### Phase 1: Encoder (Contrastive Learning)

**Goal**: Learn 128-dim embeddings that capture competition-poverty dynamics

**Model**: `EconomicEncoder`

- Input: 5-year windows (5 timesteps × 11 features)
- Architecture: Positional encoding → 2-layer Transformer (4 heads, 128 dim) → Mean pool → 128-dim embedding
- Projection head: 128→64 (for contrastive loss, discarded after training)

**Training**: `src/training/contrastive.py`

- Loss: NT-Xent (SimCLR-style contrastive)
- Positive pairs: same country overlapping windows, augmented versions
- Negative pairs: different countries, different clusters
- Augmentation: temporal jitter, Gaussian noise, variable masking (6k → 30k samples)
- Hyperparams: batch 64, τ=0.07, AdamW, 500 epochs, cosine LR decay

**Validation**:

- Linear probe: classify MCAP clusters (target >75% accuracy)
- Attention analysis: does model attend to t-5? (5-year lag hypothesis)
- UMAP: do embeddings separate by cluster/time period?

**Files**:

- Model: `src/models/encoder.py`
- Dataset: `src/data/dataset.py` (returns augmented pairs)
- Training: `src/training/contrastive.py`
- Analysis: `src/analysis/attention.py`, `src/analysis/downstream.py`

---

### Phase 2: Sparse Autoencoder (SAE)

**Goal**: Decompose embeddings into 512 sparse, interpretable features

**Model**: `SparseAutoencoder`

- Input: 128-dim frozen embeddings from encoder
- Architecture: 128 → 512 (ReLU, no bias) → 128 reconstruction
- Target sparsity: 10-20% L0 (each feature active for 10-20% of examples)

**Training**: `src/training/sae_train.py`

- Loss: MSE(reconstruction) + λ·L1(activations)
- Tune λ ∈ {1e-4, 1e-3, 1e-2} for target sparsity
- Hyperparams: batch 128, lr 1e-3, 300 epochs

**Interpretation**: `src/analysis/features.py`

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

- Model: `src/models/sae.py`
- Training: `src/training/sae_train.py`
- Analysis: `src/analysis/features.py`

---

### Phase 3: Decoder (Forecasting)

**Goal**: Predict year 5 from years 1-4 + sparse features → validate that understanding helps prediction

**Model**: `EconomicDecoder`

- Input:
  - Historical data (years 1-4): 4 timesteps × 11 features
  - Sparse features (512-dim) from SAE
- Architecture:
  - Project sparse features → 128-dim
  - Project historical data → 128-dim
  - 2-layer Transformer Decoder (causal masking)
  - Output: year 5 predictions (11 features)

**Training**: `src/training/decoder_train.py`

- Loss: MSE on year 5 predictions
- Encoder frozen, SAE frozen
- Hyperparams: batch 64, lr 1e-3, 200 epochs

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

- Model: `src/models/decoder.py`
- Training: `src/training/decoder_train.py`
- Analysis: `src/analysis/downstream.py`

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

## 📦 Repository Structure (Current)

```txt
├── data/
│   ├── processed/
│   │   ├── train.csv, val.csv, test.csv      # ✅ Ready
│   │   ├── clean_panel.csv                    # Full dataset
│   │   ├── scaler.pkl                         # Normalization
│   │   └── windows_metadata.csv               # Window info
│   ├── download_data.py                       # ✅ Complete
│   └── preprocess_data.py                     # ✅ Complete
│
├── src/
│   ├── utils.py                              # ✅ CfgNode, logging, seed
│   ├── data/
│   │   ├── dataset.py                        # ✅ EconomicWindowDataset
│   │   └── dataset_v2.py                     # ✅ Refactored (minGPT style)
│   ├── models/
│   │   ├── encoder.py, encoder_v2.py         # ✅ EconomicEncoder
│   │   ├── sae.py, sae_v2.py                 # ✅ SparseAutoencoder
│   │   ├── decoder.py, decoder_v2.py         # ✅ EconomicDecoder
│   │   └── losses.py, losses_v2.py           # ✅ NTXentLoss
│   ├── training/
│   │   ├── contrastive.py, contrastive_v2.py # ⏳ Ready to train
│   │   ├── sae_train.py, sae_v2.py           # ⏳ Ready to train
│   │   └── decoder_train.py, decoder_v2.py   # ⏳ Ready to train
│   └── analysis/
│       ├── features.py                       # ✅ Feature interpretation
│       ├── attention.py                      # ✅ Attention visualization
│       ├── downstream.py                     # ✅ Linear probe, forecasting
│       └── plots.py                          # ✅ Visualization helpers
│
├── train_contrastive_example.py              # ✅ Complete training example
├── complete_analysis.py                      # ✅ End-to-end analysis pipeline
├── CODE_STYLE_GUIDE.md                       # ✅ minGPT style guide
├── REFACTORING_SUMMARY.md                    # ✅ Refactoring docs
├── ANALYSIS_IMPLEMENTATION.md                # ✅ Analysis module docs
└── README.md                                 # This file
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

**Solution**: Contrastive learning (data-efficient), heavy augmentation (30k pairs), small models

### Feature interpretability uncertain

**Solution**: Try multiple sparsity levels, manual + automated analysis, document what doesn't work

### No ground truth for features

**Solution**: Triangulate via correlations + visualizations + theory, compare to paper, honest uncertainty

---

## 📊 Variables in Data (11 features)

1. `poverty_190`, `poverty_320`, `poverty_550` (3 poverty thresholds)
2. `gdp_per_capita` (economic development)
3. `trade_pct_gdp` (trade openness)
4. `inflation` (price stability)
5. `hhi` (market concentration - key predictor)
6. `mcap_pct_gdp` (financial development - cluster variable)
7. `population` (country size)
8. `gov_consumption_pct_gdp` (government size)
9. `gdp_growth` (economic dynamism)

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

## 🚀 Quick Start (Next Steps)

1. **Train encoder** (3h GPU time):

   ```bash
   python src/training/contrastive.py --epochs 500 --batch_size 64
   ```

2. **Validate encoder** (1h):
   - Linear probe on frozen embeddings
   - Extract attention weights, plot t-5 emphasis
   - Generate UMAP colored by cluster

3. **Train SAE** (2h GPU time):

   ```bash
   python src/training/sae_train.py --lambda_sparse 1e-3 --epochs 300
   ```

4. **Interpret features** (3h analysis):
   - Run automated metrics (correlations, ANOVA)
   - Manual inspection of top 50 features
   - Create feature catalog

5. **Train decoder** (2h GPU time):

   ```bash
   python src/training/decoder_train.py --epochs 200
   ```

6. **Evaluate forecasting** (2h analysis):
   - Forecast accuracy by cluster
   - Feature importance ranking
   - Ablation studies

---

**Hardware**: Single GPU (Colab free tier sufficient, ~2-3M params total)  
**Expected training time**: ~7-10 GPU hours total (3h encoder + 2h SAE + 2h decoder + analysis)
