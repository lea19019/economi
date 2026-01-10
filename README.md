# Interpretable Economic Forecasting with Sparse Autoencoders

> Applying mechanistic interpretability from LLM research to economic time series

**Author:** V. Adrian Castillo | **Course:** CS 674 Advanced Deep Learning

**tl;dr:** Sparse Autoencoders automatically discover economic patterns—5-year poverty delays, 2010 regime shifts, financial development heterogeneity—validating findings from Chaouch & Stengos (2025) without manual feature engineering.

[![Tests](https://img.shields.io/badge/tests-71%20passing-brightgreen)]() [![Python](https://img.shields.io/badge/python-3.12%2B-blue)]() [![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-orange)]()

---

## Introduction

[Chaouch & Stengos (2025)](https://arxiv.org/abs/2511.13875) found that market competition affects poverty with a **5-year delay**, effects **vary by financial development level**, and there was a **regime shift around 2010**. Can neural networks automatically discover these patterns without being told what to look for?

This project applies **Sparse Autoencoders (SAEs)**—a mechanistic interpretability technique from AI safety—to economic time series. Rather than building a black-box predictor, I open up the model to see what it learned. Result: **48.4% of learned features align with established theory**, discovering the 5-year lag structure on its own.

---

## Architecture

**Forecasting:** Encoder-decoder trained end-to-end (years 1-4 → year 5)

*Encoder (420K params):*
- 2-layer Transformer, 128-dim embeddings, 4 attention heads, 512-dim feedforward
- Bidirectional attention (full context), mean pooling, GPT-2 initialization
- Input: 4 timesteps × 11 features → Output: single 128-dim embedding

*Decoder (20K params):*
- 2-layer MLP: 128 → ReLU → Dropout → 128 → 11 outputs

*Training:*
- MSE loss, AdamW (lr=3×10⁻⁴, weight_decay=0.1, grad_clip=1.0)
- 3000 iterations, batch_size=32
- **val_loss (0.00154) < train_loss (0.00271)** = genuine learning
- Fast convergence (500 iters), stable thereafter

**Interpretability:** SAE trained on frozen encoder embeddings
- 128 → 512 → 128 (4x overcomplete), ReLU + L1(λ=0.001)
- Monosemantic features: one feature = one concept
- Result: 32% sparsity, 44.5% dead features, 0.00003 reconstruction MSE
- 248/512 features (48.4%) interpretable against theory

---

## Experimental Journey

### Contrastive Learning: Failed

**Approach:** SimCLR-style self-supervised learning with data augmentation

**Results:**
- Training loss: 1.24 | Validation loss: 3.15
- Accuracy: ~22% (memorization, not learning)

**Root cause:** SimCLR requires 10,000+ samples. With 650 windows, complete failure.

![Contrastive Failure](project_report/contrastive_training.png)

See [contrastive_experiments.ipynb](contrastive_experiments.ipynb)

### Supervised Forecasting: Success

**Pivot:** Direct prediction—years 1-4 → year 5

**Results:**
- Training loss: 0.00271 | Validation loss: 0.00154
- RMSE: ~3.9% on normalized features
- **Validation < Training = genuine learning, not memorization**

![Forecasting Success](project_report/Forecasting_training.png)

See [forecasting_experiments.ipynb](forecasting_experiments.ipynb)

### SAE Interpretability: Validated

After freezing the encoder:
- 512 features (4x expansion)
- 284 alive (55.5%) | 228 dead (44.5%)
- Reconstruction MSE: 0.00003
- **248 features (48.4%) interpretable**

---

## Results

### 5-Year Lag Discovery (140 Features)

Model discovered temporal delays without being programmed for it.

- 140/512 features predict poverty 5 years ahead (|r| > 0.3)
- Only 13% trivial autocorrelation
- **87% use real mechanisms**: MCAP → poverty, GDP → poverty, trade → poverty

**Example:** Feature 281 (r=0.45, p<0.000001) driven by market cap, not poverty variables, also discriminates financial clusters (F=338.8)

### 2010 Regime Shift (56 Features)

Detects temporal changes without being told about the shift.

- 40 features decreased post-2010 (harmful patterns weakened)
- 16 features increased post-2010 (pro-poor patterns emerged)
- **Asymmetry:** transition = pattern reduction > emergence

**Example:** Feature 346 (t=-4.76, p<0.0001) driven by GDP, decreased post-2010

### Financial Development Heterogeneity (54 Features)

Strongest statistical signals—MCAP became primary learned axis.

- F-statistics: 50 to 377.6
- Model learned effects vary dramatically by development level

**Example:** Feature 321 (F=377.6) activates on Chile/South Asia (high MCAP)

### Multi-Signal Features (45 Features)

Most interpretable features pass multiple tests simultaneously.

- Feature 66: Cluster (F=280) + Lag (r=0.46)
- Feature 67: Temporal (t=-3.47) + Lag (r=0.36)

---

## Validation

Mapping to [Chaouch & Stengos (2025)](https://arxiv.org/abs/2511.13875):

| Paper Finding | Neural Discovery | Evidence |
|---------------|------------------|----------|
| 5-year lag structure | 140 features (\|r\| > 0.3) | ✓ Very Strong (87% non-trivial) |
| 2010 regime shift | 56 features (\|t\| > 2) | ✓ Strong (40 decreased, 16 increased) |
| Financial heterogeneity | 54 features (F > 50) | ✓ Very Strong (F up to 377.6) |

**Overall:** 260 validations / 512 features × 4 tests = 51% alignment among interpretable features

---

## Lessons

**Engineering:**
- Dataset size dictates method (contrastive needs 10K+, supervised works with 650)
- Validation < Training indicates genuine learning
- Dead features normal with strong sparsity (44% with L1=0.001)

**Science:**
- Temporal structure emerges from supervised forecasting alone
- Heterogeneity dominates learned representations (MCAP = primary axis)
- Models learn mechanisms, not shortcuts (87% non-trivial lag features)
- SAEs transfer beyond NLP to time series

**Method:**
- Automated validation pipeline: 4 tests × 512 features = 2048 systematic checks
- Discovery focus: interpret learned relationships, not just predict
- Asymmetric shifts detectable (40 decreased vs 16 increased post-2010)

---

## Getting Started

```bash
# Install
git clone <repo>
cd econ_mechanistic_interpretability
uv sync  # or: pip install -e .

# Data
python data/download_data.py      # World Bank
python data/preprocess_data.py    # 650 train, 137 val windows

# Train (see notebooks)
jupyter notebook forecasting_experiments.ipynb

# Test
uv run pytest -k "not plot"  # 71 tests
```

**Dataset:** 97 countries, 1991-2017, 11 indicators (poverty, GDP, trade, MCAP, etc.)

**Models:** 510K params (420K encoder + 70K SAE + 20K decoder)

**Training:** AdamW, lr=3×10⁻⁴, 3000 iters forecasting + 5000 iters SAE

---

## References

- [Chaouch & Stengos (2025)](https://arxiv.org/abs/2511.13875) - Competition-poverty dynamics
- [Anthropic SAE Research](https://transformer-circuits.pub/) - Mechanistic interpretability
- [SimCLR (Chen et al., 2020)](https://arxiv.org/abs/2002.05709) - Contrastive learning
- [World Bank Open Data](https://data.worldbank.org/) - Economic indicators

---

**Note:** Academic research project. Results validate existing theory but should not be used for policy decisions without proper economic analysis.
