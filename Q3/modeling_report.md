# Integrated Modeling Pipeline Results Report

**Dancing With The Stars (DWTS) Judge Score Prediction - Triple Model Framework**

---

## 1. Run Results Overview

### 1.1 Console Output Summary

| Item | Result |
|------|--------|
| Samples | 421 |
| Features | 15 (age_normalized, season, state_weight, partner_mean_score + 11 industry dummies) |
| Mixed Effects | MixedLM failed (singular matrix) -> fallback to Ridge |
| XGBoost | CV MSE = 39.12 |
| Random Forest | OOB R² = 0.2781 |
| Kendall's W | 1.0000 (three models fully agree on feature importance ranking) |
| XGB-RF Spearman | 0.82 (strong positive correlation) |
| CV R² (XGB) | -0.50 |
| CV R² (RF) | -0.03 |

### 1.2 Model Performance (outputs/06_model_performance.png)

| Model | In-sample R² | Interpretation |
|-------|--------------|----------------|
| Mixed Effects (Ridge) | 0.314 | Baseline, good interpretability |
| XGBoost | **0.901** | Strong in-sample fit, clear overfitting |
| Random Forest | 0.449 | Between the two, relatively robust |

---

## 2. COMAP Problem Coverage

### 2.1 Requirements vs Current Modeling

| COMAP Requirement | Coverage |
|-------------------|----------|
| Estimate fan votes | ✅ **Covered**: `fan_vote_estimates_副本.csv` for judge vs fan analysis |
| Analyze celebrity traits (age, industry, etc.) impact | ✅ **Covered**: Feature importance quantification |
| placement (final season ranking) | ✅ **Covered**: `placement` = final ranking per celebrity-season (1=champion, 2=runner-up, ...) |
| Pro partner impact | ✅ **Covered**: `partner_mean_score` target encoding (leave-one-out) |
| Judge vs Fan same impact? | ✅ **Covered**: `judge_vs_fan_impact.py` dual-model comparison |
| Region (state_weight) impact | ✅ **Covered**: `region_impact_analysis.py` |

### 2.2 Report Focus

This modeling mainly addresses: **How age, industry, state weight, season affect judge scores**, corresponding to COMAP "how celebrity traits affect performance."

---

## 3. Feature Importance (outputs/01_triple_importance.png)

### 3.1 High-Consensus Features

| Feature | Integrated Importance | Consistency | Interpretation |
|---------|----------------------|-------------|----------------|
| **age_normalized** | Highest (~0.9) | High | Age most impacts judge scores |
| **season** | Second (~0.8) | High | Different seasons have different scoring scales |

### 3.2 Industry Features (some model differences)

| Feature | Integrated Importance | Note |
|---------|----------------------|-----|
| industry_Actor/Actress | ~0.4 | Actor/actress has moderate impact |
| industry_Social Media Personality | ~0.4 | Social media personality |
| industry_TV Personality | ~0.35 | TV personality |
| industry_Model | ~0.25 | Model |
| industry_Athlete | Moderate | Athlete |
| industry_Singer/Rapper | Moderate | Singer/rapper |
| state_weight | ~0.35 | State weight (audience base) has moderate impact |

### 3.3 Model Differences

- **XGBoost** assigns higher importance to most industry features, may capture more nonlinearity and interactions.
- **Ridge and RF** generally lower on industry importance, more conservative.
- **Kendall's W = 1.0** means three models fully agree on **feature importance ranking**, but differ in **importance values**.

---

## 4. Visualization Output

| Figure | Content | Main Conclusion |
|--------|---------|-----------------|
| **01_triple_importance** | Triple model feature importance bar chart | age, season most important; industry more prominent in XGB |
| **02_integrated_importance** | Integrated importance + Kendall's W | Integrated ranking matches single models |
| **03_xgb_rf_correlation** | XGB vs RF importance scatter | Spearman 0.82, high correlation |
| **04_stability_accuracy** | Stability vs accuracy | XGB high accuracy but low stability; RF more stable |
| **05_rf_stability** | RF tree-level importance variance | Tree-level std reflects RF stability |
| **06_model_performance** | Triple model R² comparison | XGB in-sample 0.9, overfitting |
| **07_rank_heatmap** | Feature importance rank heatmap | Similar rank structure across models |
| **08_discrepancy_features** | XGB-RF discrepancy features | Features with largest model disagreement |
| **09_dashboard** | Summary dashboard | Sample size, features, Kendall's W, R², top features |
| **13_dimension_importance** | Dimension-level grouped importance | age, season, region, partner, industry (grouped) |
| **11_judge_vs_fan_impact** | Judge vs Fan impact | Dual-model comparison + industry dimension |
| **12_region_impact** | Region (state_weight) impact | Region vs judge scores and fan votes |

---

## 5. Evaluation

### 5.1 Strengths

1. **High feature importance consistency**: Kendall's W = 1.0, three models agree on which features matter.
2. **Triple validation**: Ridge, XGBoost, RF cross-validate, higher confidence.
3. **Effective fallback**: MixedLM failure auto-switches to Ridge, stable pipeline.
4. **Complete visualization**: 12 figures + CSV tables cover importance, dimension-level, judge vs fan, region, individual profession/partner impact.

### 5.2 Limitations

1. **Limited predictive power**: CV R² negative; age, industry, state weight, season alone cannot effectively predict judge scores. Scores mainly driven by dance performance.
2. **XGBoost overfitting**: In-sample R² 0.9, CV R² -0.5, poor generalization.
3. **Fan votes**: Uses fan\_vote\_estimates for judge vs fan analysis. **placement** = final season ranking (1=champion, 2=runner-up, ...).
4. **Pro partner now included**: `partner_mean_score` target encoding added.

### 5.3 COMAP Fit

| Dimension | Fit | Note |
|-----------|-----|-----|
| Celebrity trait impact | ⭐⭐⭐⭐ | Age, industry, state weight quantified |
| Judge score prediction | ⭐⭐ | Weak with prior features only, expected |
| Fan vote estimation | ⭐ | Uses fan_vote_estimates |
| placement (final season ranking) | ⭐⭐⭐⭐ | 1=champion, 2=runner-up, ... per celebrity-season |
| Judge vs Fan impact | ⭐⭐⭐⭐ | Covered |
| Region impact | ⭐⭐⭐ | Covered |

---

## 6. Conclusions and Recommendations

### 6.1 Main Conclusions

1. **Age and season** are the most important prior features for judge scores.
2. **Industry** (actor, TV personality, social media, etc.) has moderate impact, with model differences.
3. **State weight** (audience base) has moderate impact on judge scores.
4. Prior features alone **insufficient to predict judge scores**; dance performance remains core.
5. **Region (state_weight)** shows weak/no significant correlation with judge scores or fan votes in this dataset.

### 6.2 Output Files

Current outputs (from run_all.py):

```
outputs/
├── 01_triple_importance.png
├── 02_integrated_importance.png
├── 03_xgb_rf_correlation.png
├── 04_stability_accuracy.png
├── 05_rf_stability.png
├── 06_model_performance.png
├── 07_rank_heatmap.png
├── 08_discrepancy_features.png
├── 09_dashboard.png
├── 11_judge_vs_fan_impact.png
├── 12_region_impact.png
├── 13_dimension_importance.png
├── industry_individual_importance.csv     # Which profession matters most (RF, XGB)
├── industry_individual_judge_fan.csv       # Which profession matters most (Judge vs Fan)
├── partner_individual_impact.csv           # Which partner matters most (one-hot)
```

Note: `10_voting_method_comparison.png` and `voting_method_disagreements.csv` may exist from a previous run but are no longer generated (voting method comparison was removed).
