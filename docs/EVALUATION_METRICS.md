# Evaluation Metrics & Benchmarks

This document defines how we evaluate our mechanistic interpretability approach against the findings from Chaouch & Stengos (2025).

## 🎯 Core Validation Questions

Our model should **automatically discover** these patterns without being explicitly programmed:

1. ✓ Time-varying effects (2010 regime shift)
2. ✓ 5-year lag structure
3. ✓ Three-cluster heterogeneity by MCAP
4. ✓ Pro-poor effects in low/medium-MCAP, neutral in high-MCAP

## 📈 Baseline Data from Test Set

**Important**: The paper provides **qualitative findings** (regime shifts, lag persistence, cluster heterogeneity) but does **not report specific R² values, classification accuracies, or quantitative thresholds** that we can directly compare against.

Our evaluation strategy:
1. **Qualitative validation**: Do our discovered features align with paper's narrative findings?
2. **Internal consistency**: Do test set predictions validate learned representations?
3. **Effect direction**: Do we recover pro-poor vs. neutral patterns by cluster?
4. **Temporal patterns**: Do attention weights and lag correlations match 5-year structure?

The test dataset (`data/processed/test.csv`) serves as our held-out benchmark. Since the paper uses functional regression (infinite-dimensional) rather than neural forecasting, we cannot directly compare R² values. Instead, we validate that:
- Our model discovers similar *patterns* (attention peaks, feature clusters, temporal regimes)
- Predictions on test set show similar *heterogeneity* across MCAP groups
- Feature interpretations match *economic mechanisms* described in paper

---

## 📊 Quantitative Evaluation Metrics

### 1. Temporal Regime Detection

**Paper Finding**: Competition effects shifted around 2010 (from poverty-increasing to poverty-reducing)

**Our Metrics**:

- **Embedding distance**: Euclidean distance between pre-2010 and post-2010 embeddings for same countries
  - Target: Significant difference (Cohen's d > 0.5)
  
- **Feature activation shift**: For each SAE feature, compute mean activation pre vs post-2010
  - Target: ≥20% of features show significant difference (t-test p < 0.05)
  
- **Linear probe (regime classification)**: Train classifier to predict pre/post-2010 from embeddings
  - Target: >70% accuracy (random baseline = 50%)

**Pass criteria**: At least 2 of 3 metrics show significant temporal separation

---

### 2. Lag Structure Recovery

**Paper Finding**: Competition effects persist ~5 years

**Our Metrics**:

- **Attention weight distribution**: Average attention to position t-5 across all samples
  - Target: Attention(t-5) > uniform baseline (20%) by ≥5 percentage points
  - Statistical test: One-sample t-test against 20%
  
- **Feature-lag correlation**: For each SAE feature, correlate activation at time t with poverty change from t to t+5
  - Target: ≥15% of features have |correlation| > 0.3
  
- **Granger causality test**: Do embeddings at t-5 help predict poverty at t?
  - Target: Significant improvement over using only contemporaneous data

**Pass criteria**: Attention shows t-5 peak AND ≥10% of features correlate with t+5 poverty

---

### 3. Cluster Separation

**Paper Finding**: Three distinct groups by MCAP (low/medium/high) with different competition-poverty dynamics

**Our Metrics**:

- **Linear probe (cluster classification)**: Predict MCAP cluster from embeddings
  - Metric: 3-way classification accuracy
  - Baseline: Random = 33%, k-means on raw data = ~60%
  - Target: >75% accuracy (strong), >70% acceptable
  
- **Silhouette score**: Measure cluster cohesion and separation in embedding space
  - Target: >0.3 (moderate separation)
  
- **UMAP visualization**: Qualitative assessment
  - Target: Visible separation of three clusters, minimal overlap
  
- **Cluster feature importance**: Do specific features distinguish clusters?
  - ANOVA F-statistic for each feature across clusters
  - Target: ≥25% of features have F-stat with p < 0.05

**Pass criteria**: Linear probe >70% AND (silhouette >0.3 OR clear UMAP separation)

---

### 4. Heterogeneous Effects by Cluster

**Paper Finding**: Pro-poor in low/medium-MCAP, insignificant/negative in high-MCAP

**Our Metrics**:

- **Forecast accuracy by cluster**: Train decoder, measure MSE separately for each cluster
  - Compute poverty prediction R² for low-MCAP, medium-MCAP, high-MCAP
  - Target: R² should differ across clusters (ANOVA p < 0.05)
  
- **Feature importance by cluster**: Which features matter for each cluster?
  - Run feature ablation separately for each cluster
  - Target: Different top-10 features for low vs high-MCAP
  
- **Effect direction recovery**:
  - Correlate "HHI" feature activation with poverty change, by cluster
  - Target: Negative correlation (pro-poor) in low/medium, neutral in high

**Pass criteria**: Forecast accuracy differs by cluster AND feature importance rankings differ

---

### 5. Poverty Prediction Accuracy

**Paper Finding**: Functional regression achieves R² of [baseline from paper]

**Our Metrics**:

- **Overall R²**: Predict poverty at year 5 using sparse features
  - Baseline 1: Linear regression on raw variables
  - Baseline 2: Decoder with raw embeddings (no SAE)
  - Target: Within 10% of paper's functional regression R²
  
- **Poverty-specific R²**: Separate R² for each poverty threshold ($1.90, $3.20, $5.50)
  - Target: Maintain reasonable accuracy across all thresholds
  
- **MSE by time period**: Prediction error pre-2010 vs post-2010
  - Target: MSE should differ, reflecting regime shift

**Pass criteria**: Overall R² within 15% of paper's baseline AND sparse features improve over raw embeddings

---

## 🔬 Qualitative Evaluation Criteria

### 6. Feature Interpretability

**Goal**: SAE features should correspond to meaningful economic concepts

**Evaluation process**:

1. **Automated metrics**: For each feature, compute:
   - Cluster correlation (ANOVA)
   - Temporal correlation (t-test)
   - Lag correlation (with t+5 poverty)
   - Variable importance (gradients)

2. **Manual inspection**: For top 50 features:
   - Examine top-10 activating country-years
   - Identify common patterns
   - Propose human-readable name

3. **Interpretability score**: Feature is "interpretable" if:
   - Max correlation > 0.4 (cluster, temporal, or lag)
   - OR clear pattern in top-activating examples
   - OR aligns with known economic theory

**Target**:

- **Minimum**: ≥20% of features interpretable (100+ features)
- **Strong**: ≥30% interpretable (150+ features)
- **Exceptional**: ≥50% interpretable (250+ features)

**Pass criteria**: ≥20% interpretable AND top-10 features have clear economic meanings

---

### 7. Attention Pattern Analysis

**Goal**: Attention weights should reflect temporal dependencies

**Metrics**:

- **Temporal distribution**: Plot average attention across 5 positions
  - Visual inspection: Is t-5 elevated?
  
- **Head specialization**: Do different heads attend to different aspects?
  - Entropy analysis per head
  - Correlation of head outputs with different variables
  
- **Cluster-specific patterns**: Do attention patterns differ by MCAP?
  - Compare attention distributions for low vs high-MCAP
  
- **Attention-feature correlation**: Do certain features correspond to specific attention patterns?

**Pass criteria**: At least one clear pattern emerges (t-5 emphasis OR head specialization OR cluster differences)

---

## 📈 Success Tier Definitions

### Tier 1: Minimum Viable (Passing)

- [x] Encoder converges, loss decreases
- [ ] Linear probe (cluster) >60% accuracy
- [ ] ≥10 interpretable SAE features
- [ ] Attention shows some non-uniform pattern
- [ ] Decoder forecasts with MSE < naive baseline

### Tier 2: Target (Strong)

- [ ] Linear probe (cluster) >75% accuracy
- [ ] ≥30% of SAE features interpretable
- [ ] Attention shows t-5 peak (≥5 pp above uniform)
- [ ] Features validate ≥3 of paper's main findings (lag, regime, clusters, heterogeneity)
- [ ] Poverty prediction R² within 10% of paper
- [ ] Sparse features improve forecasting over raw embeddings

### Tier 3: Stretch (Exceptional)

- [ ] Linear probe >85% accuracy
- [ ] ≥50% of features interpretable
- [ ] Multiple novel discoveries (new patterns not in paper)
- [ ] Counterfactual analysis reveals policy insights
- [ ] Feature ablation identifies minimal predictive set
- [ ] Activation patching validates causal claims

---

## 🧪 Specific Tests to Run

### Test 1: Temporal Regime Shift

```python
# Split embeddings by time period
pre_2010 = embeddings[years < 2010]
post_2010 = embeddings[years >= 2010]

# Statistical test
from scipy.stats import ttest_ind
t_stat, p_value = ttest_ind(pre_2010, post_2010, axis=0)

# Effect size
cohen_d = (pre_2010.mean(0) - post_2010.mean(0)) / pooled_std

# Pass: cohen_d > 0.5, p < 0.05
```

### Test 2: Lag Detection

```python
# Extract attention weights for position t-5
attention_t5 = attention_weights[:, :, 0]  # Position 0 = t-5

# Test against uniform (20%)
from scipy.stats import ttest_1samp
t_stat, p_value = ttest_1samp(attention_t5.mean(1), 0.2)

# Pass: mean(attention_t5) > 0.25, p < 0.05
```

### Test 3: Cluster Classification

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

probe = LogisticRegression()
scores = cross_val_score(probe, embeddings, cluster_labels, cv=5)

# Pass: scores.mean() > 0.75
```

### Test 4: Feature-Lag Correlation

```python
# For each feature
for i in range(512):
    feature_at_t = features[:, i]
    poverty_change_t_to_t5 = poverty[t+5] - poverty[t]
    
    corr, p_val = pearsonr(feature_at_t, poverty_change_t_to_t5)
    
    if abs(corr) > 0.3 and p_val < 0.05:
        interpretable_features.append(i)

# Pass: len(interpretable_features) / 512 > 0.15
```

### Test 5: Heterogeneous Forecasting

```python
# Forecast poverty for each cluster separately
for cluster in ['low_mcap', 'med_mcap', 'high_mcap']:
    data_cluster = data[data.cluster == cluster]
    predictions = decoder(data_cluster)
    r2_cluster[cluster] = r2_score(data_cluster.poverty_t5, predictions)

# Test cluster differences
f_stat, p_val = f_oneway(r2_low, r2_med, r2_high)

# Pass: p_val < 0.05 (clusters differ significantly)
```

---

## 📊 Reporting Template

For final report, include tables like:

### Table 1: Core Metrics

| Metric | Target | Our Result | Pass? |
|--------|--------|------------|-------|
| Linear probe accuracy | >75% | [TODO] | ❌/✅ |
| Attention at t-5 | >25% | [TODO] | ❌/✅ |
| Interpretable features | >30% | [TODO] | ❌/✅ |
| Poverty R² | Within 10% | [TODO] | ❌/✅ |

### Table 2: Paper Validation

| Finding | Paper Result | Our Discovery | Validated? |
|---------|--------------|---------------|------------|
| 5-year lag | Yes | [TODO] | ❌/✅ |
| 2010 regime shift | Yes | [TODO] | ❌/✅ |
| 3 MCAP clusters | Yes | [TODO] | ❌/✅ |
| Pro-poor in low-MCAP | Yes | [TODO] | ❌/✅ |

### Table 3: Novel Discoveries

| Discovery | Evidence | Economic Interpretation |
|-----------|----------|------------------------|
| [TODO] | [TODO] | [TODO] |

---

**Note**: This is a living document. Update as we discover what works and what doesn't. Honest reporting of failures is valuable for understanding limits of mechanistic interpretability in economics.
