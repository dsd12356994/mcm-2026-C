# Modeling Framework Review

## 1. Framework Assessment

### 1.1 Modifications Needed

**Moderate modifications** required, mainly for data structure and implementation details:

| Aspect | Original | Suggested | Reason |
|--------|----------|-----------|--------|
| **Target** | Generic \(y_{it}\) | This data: avg weekly score `avg_score` | Wide format, one row per celebrity-season; non-zero mean of weekly scores as continuous target |
| **Mixed Effects** | MixedLM | Fallback to Ridge on convergence failure | Small season groups, MixedLM often fails to converge |
| **synergistic_analysis** | Includes `calculate_oob_error_by_permutation` | Remove or simplify | Permutation importance is heavy and requires y parameter |
| **Parallel** | n_jobs=-1 | Set n_jobs=1 | Multiprocessing may fail in sandbox/restricted environments |

### 1.2 Redundancy

**Minor redundancy**, does not affect use:

1. **integrated_modeling_pipeline vs fail_safe_modeling**: Overlapping logic, merged into single flow + try-except
2. **Formula duplication**: Repeated math formulas, keep in docs only, not in code
3. **stability_accuracy_tradeoff**: Overlaps with synergistic_analysis but provides different view (cross-fold vs tree-level stability), keep

### 1.3 Core Design Retained

- Triple model parallel: Mixed Effects + XGBoost + Random Forest
- Triple feature importance estimation and integration
- Friedman test + Kendall's W consistency analysis
- XGB-RF synergy analysis (correlation, discrepancy features, stability)
- Fallback mechanism (MixedLM->Ridge, XGBoost->GradientBoosting)

---

## 2. Data Adaptation

### 2.1 Data Structure

- **Raw data**: `processed_data_with_weight_副本.csv`, 421 rows x 78 columns
- **Features**: `age_normalized`, `season`, `state_weight`, `partner_mean_score`, `industry_*` (11 industry dummies)
- **Target**: `avg_score` = non-zero mean of weekly `week*_total_score`

### 2.2 Model Adaptation

- **Mixed Effects**: season as group variable; use Ridge if not convergent
- **XGBoost**: Use sklearn `GradientBoostingRegressor` if libomp unavailable
- **Random Forest**: `max_features='sqrt'`, `oob_score=True`

---

## 3. Output Description

After running `python integrated_modeling_pipeline.py`, `outputs/` contains:

| File | Content |
|------|---------|
| 01_triple_importance.png | Triple model feature importance bar chart |
| 02_integrated_importance.png | Integrated importance + consistency metrics |
| 03_xgb_rf_correlation.png | XGB vs RF importance scatter |
| 04_stability_accuracy.png | Stability-accuracy tradeoff |
| 05_rf_stability.png | RF tree-level importance stability |
| 06_model_performance.png | Triple model R² comparison |
| 07_rank_heatmap.png | Feature importance rank heatmap |
| 08_discrepancy_features.png | High-discrepancy features (XGB vs RF) |
| 09_dashboard.png | Summary dashboard |

---

## 4. Run Instructions

```bash
# Create venv (recommended)
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# If XGBoost fails on Mac, install libomp first
# brew install libomp

# Run
python integrated_modeling_pipeline.py
```
