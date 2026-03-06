# DWTS Mathematical Modeling Paper Outline

**Dancing With The Stars: Fan Vote Estimation, Voting Methods, and Impact Analysis**

---

## 1. Introduction

### 1.1 Problem Background
- DWTS rules: Judge scores + fan votes → combined elimination decision
- Fan votes are confidential; must be estimated via modeling
- Two voting combination methods: Rank (Seasons 1, 2, 28–34) vs Percent (Seasons 3–27)

### 1.2 Research Questions
1. How to estimate fan votes? Do estimates match elimination outcomes?
2. How do pro partners and celebrity traits (age, industry, etc.) affect performance?
3. Do these factors impact judge scores and fan votes in the same way?

### 1.3 Data Overview
- `processed_data_with_weight_副本.csv`: Celebrity info, judge scores, industry, state weight (421 celebrity-season records)
- `fan_vote_estimates_副本.csv`: Fan vote/share estimates validated against elimination outcomes; used for judge vs fan impact analysis

---

## 2. Fan Vote Estimation

### 2.1 Methodology
- Infer fan votes from judge scores and elimination outcomes
- Constraint: Estimated fan votes + judge scores → consistent with actual eliminations

### 2.2 Output
- Per-week per-contestant: `fan_share`, `fan_votes`, `judge_share`
- Consistency metrics: `consistency`, `certainty`

### 2.3 Validation
- Estimates reproduce weekly eliminations
- **placement**: Final season ranking (1 = champion, 2 = runner-up, 3 = 3rd, …) per celebrity-season in `processed_data`

### 2.4 Note on Voting Methods
- Rank vs Percent comparison is not performed in this pipeline
- **placement** column = final season ranking per celebrity-season; used when ranking/outcome reference is needed
- Fan vote estimates are used for judge vs fan impact analysis (Section 5)

---

## 3. Impact of Pro Dancers and Celebrity Characteristics

### 3.1 Framework: Triple-Model Integration

```
                    ┌─────────────────┐
                    │  Mixed Effects  │  ← Statistical inference, interpretability
                    │  (Ridge fallback)│
                    └────────┬────────┘
                             │
  Features (X) ──────────────┼──────────────────→ Target (y)
  · age_normalized           │                    · avg_score (judge score)
  · season                   │
  · state_weight             ├──────────────────→
  · partner_mean_score       │
  · industry_* (11)          │
                             │
                    ┌────────┴────────┐
                    │    XGBoost      │  ← High accuracy, nonlinear
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │ Random Forest  │  ← Robustness, variance estimation
                    └────────────────┘
```

### 3.2 Feature Engineering

| Feature | Type | Description |
|---------|------|-------------|
| age_normalized | Continuous | Age standardized (z-score) |
| season | Continuous | Season number |
| state_weight | Continuous | Celebrity home state population share (regional audience base) |
| partner_mean_score | Continuous | Pro partner target encoding (leave-one-out) |
| industry_* | Dummy | 11 one-hot encoded professions |

### 3.3 Model Fitting
- Mixed Effects: MixedLM (Ridge fallback on singular matrix)
- XGBoost: GridSearchCV + TimeSeriesSplit
- Random Forest: OOB evaluation + GridSearchCV

### 3.4 Feature Importance

**Individual feature importance**: Each model yields importance per feature; we normalize to [0,1] and average across models.

**Dimension-level grouped importance**: Features are grouped into five dimensions for interpretability:
- **age**: age_normalized
- **season**: season
- **region**: state_weight
- **partner**: partner_mean_score
- **industry**: sum of all 11 industry dummy importances

For dimension D with feature indices I_D: Imp_D^RF = sum of Imp_j^RF over all j in I_D (sum of individual feature importances within that dimension).

**Individual profession table**: Separate table ranks professions by importance (which profession matters most for judge scores).

### 3.5 Results
- Samples: 421, Features: 15
- MixedLM failed (singular matrix) → Ridge fallback
- XGBoost: CV MSE ≈ 34.88
- RF OOB R² ≈ 0.30 (out-of-sample)
- Kendall's W = 1.0: Three models fully agree on feature importance ranking
- XGB–RF Spearman correlation ≈ 0.87
- **Dimension-level importance (RF)**: age > partner > season > region > industry
- Industry (actor, TV personality, social media, etc.) has moderate impact; dimension-level grouping shows industry as a single interpretable block

---

## 4. Judge Scores vs Fan Votes: Same Impact?

### 4.1 Question
Do age, industry, and pro dancers impact judge scores and fan votes in the same way?

### 4.2 Methodology
- **Model A (Judge)**: Predict avg_score → feature importance
- **Model B (Fan)**: Predict mean_fan_share → feature importance
- **Compare**: Spearman correlation of importance vectors; industry dimension grouped importance; individual profession and partner tables

### 4.3 Results
- Judge model R² ≈ 0.91, Fan model R² ≈ 0.87
- Feature importance Spearman correlation ≈ 0.88 (high agreement)
- **Industry dimension grouped importance**: Judge ≈ 0.13, Fan ≈ 0.11 (Judge > Fan)
- **Individual profession table**: Which profession matters most for Judge vs Fan (separate table)
- **Partner one-hot table**: Which specific pro partner matters most (one-hot encoding; separate table)
- **Judges favor**: partner_mean, industry_Social Media Personality, age_normalized
- **Fans favor**: season, industry_Model, industry_Singer/Rapper

### 4.4 Conclusion
- **Partially same**: Spearman ρ ≈ 0.88 indicates strong consensus on which features matter
- **Partially different**: Pro partner and age more important for judges; season and some industries (Model, Singer/Rapper) more for fans

---

## 5. Region Impact Analysis

### 5.1 Hypothesis
- Higher state_weight (larger regional audience) → more potential fan votes
- Same-region affinity → regional viewers more likely to vote for hometown celebrities

### 5.2 Methodology
1. **Correlation**: Pearson and Spearman between state_weight and avg_score / mean_fan_share, with p-value
2. **Simple linear regression**: Marginal effect of state_weight +0.01 on outcomes
3. **RF feature importance**: state_weight importance in Judge and Fan models (controlling for age, season, partner, industry)

### 5.3 Results
| Metric | Judge Score | Fan Share |
|--------|-------------|-----------|
| Pearson r | -0.0647 | -0.0810 |
| p-value | 0.1855 (n.s.) | 0.1139 (n.s.) |
| Spearman ρ | -0.0503 | -0.0954 |
| Regression (state_weight +0.01) | avg_score ≈ -0.086 | mean_fan_share ≈ -0.0009 |
| RF importance | 0.1319 | 0.1322 |

### 5.4 Conclusion
- state_weight has **no significant** correlation with judge scores or fan votes (p > 0.05)
- Marginal effects are small and negative (contrary to "hometown advantage" hypothesis)
- RF importance ≈ 13% in both models; similar impact, not stronger for fan votes

---

## 6. Summary of Modeling Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA INPUT                                 │
│  processed_data (placement = final season ranking) + fan_vote_estimates│
└───────────────────────────┬─────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌───────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ 1. Integrated │  │ 2. Judge vs Fan │  │ 3. Region       │
│    Modeling   │  │    Impact       │  │    Impact       │
└───────┬───────┘  └────────┬────────┘  └────────┬────────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ · Pro partner │  │ · Same impact?  │  │ · Correlation   │
│ · Celebrity   │  │ · Spearman 0.88  │  │ · RF importance │
│ · Triple model│  │ · Industry dim  │  │ · Weak effect   │
│ · Dim-level   │  │ · Partner one-hot│  │                 │
└───────────────┘  └─────────────────┘  └─────────────────┘
```

---

## 7. Output Files Reference

| Figure/File | Content |
|-------------|---------|
| 01_triple_importance | Triple model feature importance comparison |
| 02_integrated_importance | Integrated importance + Kendall's W |
| 03_xgb_rf_correlation | XGB vs RF correlation |
| 04_stability_accuracy | Stability–accuracy tradeoff |
| 05_rf_stability | RF tree-level stability |
| 06_model_performance | Triple model R² comparison |
| 07_rank_heatmap | Feature importance rank heatmap |
| 08_discrepancy_features | XGB–RF discrepancy features |
| 09_dashboard | Summary dashboard |
| 11_judge_vs_fan_impact | Judge vs Fan impact + industry dimension |
| 12_region_impact | Region (state_weight) impact |
| 13_dimension_importance | Dimension-level grouped importance |
| industry_individual_importance.csv | Which profession matters most (RF, XGB) |
| industry_individual_judge_fan.csv | Which profession matters most (Judge vs Fan) |
| partner_individual_impact.csv | Which partner matters most (one-hot) |

---

## 8. Key Conclusions

1. **Fan votes**: Estimated (fan_vote_estimates); used for judge vs fan impact analysis.
2. **Placement**: `placement` column = final season ranking (1 = champion, 2 = runner-up, …) per celebrity-season.
3. **Pro partner**: Significant impact on judge scores; RF OOB R² ≈ 0.30 with partner_mean_score; partner one-hot identifies which specific partners matter most.
4. **Celebrity traits**: Age, season, industry affect performance; three models agree (Kendall's W = 1.0); dimension-level grouping treats industry as a single interpretable dimension.
5. **Judge vs Fan**: Strong agreement (Spearman ρ ≈ 0.88); partner and age more for judges; season, Model, Singer/Rapper more for fans; industry dimension slightly higher for judges.
6. **Region (state_weight)**: No significant correlation (p > 0.05); RF importance ≈ 13% in both models; weak/negative marginal effects.
