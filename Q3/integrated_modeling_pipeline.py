"""
Integrated Modeling Pipeline: XGBoost + Random Forest + Mixed Effects
Dancing With The Stars - Judge Score Prediction

Framework adaptations:
- Target: Average weekly judge score (continuous performance metric)
- Features: age_normalized, industry dummies, state_weight, season
- Simplified: Mixed Effects uses LinearRegression with Ridge regularization as fallback
  (statsmodels MixedLM can have convergence issues with small groups)
"""

import os
# Matplotlib config dir (avoids permission issues on some systems)
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)) or '.', '.mplconfig'))
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import spearmanr, kendalltau
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except (ImportError, Exception):
    HAS_XGB = False

warnings.filterwarnings('ignore')

# =============================================================================
# Configuration
# =============================================================================
# Cross-platform: script directory
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) or os.getcwd()
DATA_PATH = os.path.join(_SCRIPT_DIR, 'processed_data_with_weight_副本.csv')
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'outputs')
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# =============================================================================
# Data Preparation
# =============================================================================

def _ensure_state_weight(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a numeric `state_weight` column exists.

    Expected by downstream analyses. If missing, build a lightweight proxy from
    `celebrity_homestate` frequency within this dataset (NOT population share).
    """
    if 'state_weight' in df.columns:
        df['state_weight'] = pd.to_numeric(df['state_weight'], errors='coerce')
        return df

    if 'celebrity_homestate' in df.columns:
        s = df['celebrity_homestate'].astype(str).str.strip()
        counts = s.value_counts(dropna=True)
        weights = (counts / counts.sum()).to_dict()
        fallback = float((counts / counts.sum()).mean()) if len(counts) else 0.0
        df = df.copy()
        df['state_weight'] = s.map(weights).astype(float).fillna(fallback)
        print("[warn] `state_weight` not found; created proxy from `celebrity_homestate` frequency.")
        return df

    df = df.copy()
    df['state_weight'] = 0.0
    print("[warn] `state_weight` not found; set to 0.0 (no region signal).")
    return df


def _compute_partner_mean_score_fold(train_df, test_df, target_col='avg_score',
                                     partner_col='ballroom_partner', min_count=3):
    """
    Compute partner_mean_score without CV leakage.

    - Train: leave-one-out mean within TRAIN fold (with smoothing for rare partners)
    - Test: mean learned from TRAIN fold only (with smoothing + global fallback)
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    global_mean = float(train_df[target_col].mean())
    grp_sum = train_df.groupby(partner_col)[target_col].transform('sum')
    grp_cnt = train_df.groupby(partner_col)[target_col].transform('count')

    # Leave-one-out for training rows
    loo = np.where(grp_cnt > 1, (grp_sum - train_df[target_col]) / (grp_cnt - 1), global_mean)
    train_feat = loo.astype(float)
    train_feat = np.where(grp_cnt >= min_count, train_feat, (train_feat + global_mean) / 2.0)

    # Mapping for test rows (train means only)
    train_means = train_df.groupby(partner_col)[target_col].mean()
    train_counts = train_df.groupby(partner_col)[target_col].count()

    test_mean = test_df[partner_col].map(train_means).astype(float)
    test_cnt = test_df[partner_col].map(train_counts).fillna(0).astype(float)
    test_feat = test_mean.fillna(global_mean).values
    test_feat = np.where(test_cnt.values >= min_count, test_feat, (test_feat + global_mean) / 2.0)

    return train_feat, test_feat


def _evaluate_train_cv_r2(df, feature_cols, y, cv, xgb_result, rf_result, me_result, random_state=42):
    """
    Compute in-sample R² and CV test-fold R² (mean/std) for each model.
    CV evaluation uses fold-wise partner_mean_score to reduce target leakage.
    """
    # Build full X from df using existing feature_cols, but we may override partner feature per fold.
    X_full = df[feature_cols].copy().fillna(df[feature_cols].median())

    # In-sample R²
    # Mixed Effects
    if me_result['type'] == 'Ridge':
        pred_me = me_result['model'].predict(me_result['scaler'].transform(X_full.values))
    else:
        from statsmodels.tools.tools import add_constant
        X_const = add_constant(X_full.values, has_constant='add')
        pred_me = me_result['model'].predict(exog=X_const)

    pred_xgb = xgb_result['model'].predict(X_full.values)
    pred_rf = rf_result['model'].predict(X_full.values)

    in_sample = {
        'mixed_effects': float(r2_score(y, pred_me)),
        'xgboost': float(r2_score(y, pred_xgb)),
        'random_forest': float(r2_score(y, pred_rf)),
    }

    # CV test-fold R²
    cv_scores = {'mixed_effects': [], 'xgboost': [], 'random_forest': []}

    has_partner = ('ballroom_partner' in df.columns) and ('partner_mean_score' in feature_cols)

    # Instantiate CV estimators (use best params found earlier; still report CV to align plots)
    # Mixed Effects: use Ridge for stability in CV
    me_alpha = 1.0

    if HAS_XGB:
        xgb_params = dict(xgb_result.get('best_params', {}))
        xgb_cv_model = xgb.XGBRegressor(
            random_state=random_state,
            n_jobs=1,
            objective='reg:squarederror',
            **xgb_params
        )
    else:
        xgb_params = dict(xgb_result.get('best_params', {}))
        xgb_cv_model = GradientBoostingRegressor(random_state=random_state, loss='squared_error', **xgb_params)

    rf_params = dict(rf_result.get('best_params', {}))
    rf_cv_model = RandomForestRegressor(
        max_features='sqrt',
        min_samples_leaf=5,
        bootstrap=True,
        oob_score=False,
        n_jobs=1,
        random_state=random_state,
        **rf_params
    )

    for train_idx, test_idx in cv.split(X_full.values):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        X_train = train_df[feature_cols].copy()
        X_test = test_df[feature_cols].copy()

        # Fold-wise partner target encoding (override existing column)
        if has_partner:
            tr_feat, te_feat = _compute_partner_mean_score_fold(
                train_df, test_df, target_col='avg_score', partner_col='ballroom_partner', min_count=3
            )
            X_train['partner_mean_score'] = tr_feat
            X_test['partner_mean_score'] = te_feat

        # Impute using train medians only
        train_median = X_train.median(numeric_only=True)
        X_train = X_train.fillna(train_median)
        X_test = X_test.fillna(train_median)

        # Mixed Effects (Ridge fallback)
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_train.values)
        Xte_s = scaler.transform(X_test.values)
        ridge = Ridge(alpha=me_alpha, random_state=random_state)
        ridge.fit(Xtr_s, y_train)
        cv_scores['mixed_effects'].append(float(r2_score(y_test, ridge.predict(Xte_s))))

        # XGB / GBR
        xgb_cv_model.fit(X_train.values, y_train)
        cv_scores['xgboost'].append(float(r2_score(y_test, xgb_cv_model.predict(X_test.values))))

        # RF
        rf_cv_model.fit(X_train.values, y_train)
        cv_scores['random_forest'].append(float(r2_score(y_test, rf_cv_model.predict(X_test.values))))

    cv_summary = {}
    for k, vals in cv_scores.items():
        vals = np.array(vals, dtype=float) if len(vals) else np.array([np.nan], dtype=float)
        cv_summary[k] = {
            'mean': float(np.nanmean(vals)),
            'std': float(np.nanstd(vals)),
            'n_splits': int(len(vals)) if len(vals) else 0
        }

    return {
        'in_sample_r2': in_sample,
        'cv_r2': cv_summary,
    }


def load_and_prepare_data():
    """Load data and create modeling-ready features and target."""
    # Encoding: utf-8, utf-8-sig (BOM), gbk fallback
    try:
        df = pd.read_csv(DATA_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
        except UnicodeDecodeError:
            df = pd.read_csv(DATA_PATH, encoding='gbk')
    
    # Ensure required columns exist / normalize
    df = _ensure_state_weight(df)

    # Target: Average weekly total score (excluding zeros = weeks not participated)
    week_cols = [c for c in df.columns if c.startswith('week') and c.endswith('_total_score')]
    week_scores = df[week_cols]
    week_scores_masked = week_scores.replace(0, np.nan)
    df['avg_score'] = week_scores_masked.mean(axis=1)
    
    # Drop rows with missing target
    df = df.dropna(subset=['avg_score'])
    
    # Pro partner feature: target encoding (partner_mean_score)
    # Mean score per partner (leave-one-out to avoid leakage), reflects partner impact
    if 'ballroom_partner' in df.columns:
        global_mean = df['avg_score'].mean()
        partner_sum = df.groupby('ballroom_partner')['avg_score'].transform('sum')
        partner_count = df.groupby('ballroom_partner')['avg_score'].transform('count')
        # Leave-one-out: (sum - self) / (count - 1), use global mean when count=1
        loo_mean = np.where(partner_count > 1,
                            (partner_sum - df['avg_score']) / (partner_count - 1),
                            global_mean)
        df['partner_mean_score'] = loo_mean
        # Smooth rare partners
        df['partner_mean_score'] = np.where(
            partner_count >= 3,
            df['partner_mean_score'],
            (df['partner_mean_score'] + global_mean) / 2
        )
    
    # Industry feature (Scheme B):
    # Use the raw categorical column `celebrity_industry` as the single source of truth,
    # and generate one-hot columns `industry_*` on the fly (ignore any precomputed industry_* in CSV).
    industry_dummies = pd.DataFrame(index=df.index)
    if 'celebrity_industry' in df.columns:
        ind_raw = df['celebrity_industry'].fillna('Other').astype(str)
        ind_raw = ind_raw.replace({'Unknown': 'Other', 'nan': 'Other', 'None': 'Other'})
        industry_dummies = pd.get_dummies(ind_raw, prefix='industry')
        # Remove any precomputed industry_* columns to avoid duplication/conflicts
        precomputed = [c for c in df.columns if c.startswith('industry_')]
        if precomputed:
            df = df.drop(columns=precomputed)
        df = pd.concat([df, industry_dummies], axis=1)
    
    # Feature columns: age, industry dummies, state_weight, season, partner
    feature_cols = ['age_normalized', 'season', 'state_weight']
    if 'partner_mean_score' in df.columns:
        feature_cols.append('partner_mean_score')
    industry_cols = list(industry_dummies.columns) if len(industry_dummies.columns) else [c for c in df.columns if c.startswith('industry_')]
    feature_cols = feature_cols + industry_cols
    
    # Ensure all feature cols exist
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    X = df[feature_cols].copy()
    y = df['avg_score'].values
    groups = df['season'].values  # For mixed effects
    
    # Handle any remaining NaN
    X = X.fillna(X.median())
    # Ensure numeric dtype for downstream models (esp. statsmodels MixedLM)
    X = X.astype(float)
    
    return X, y, groups, feature_cols, df


# =============================================================================
# Model Fitting
# =============================================================================

def fit_mixed_effects(X, y, groups):
    """
    Mixed effects: Ridge regression with season as fixed effect (simplified).
    Full MixedLM often has convergence issues with small group sizes.
    """
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM
        from statsmodels.tools.tools import add_constant
        
        X_const = add_constant(X)
        model = MixedLM(y, X_const, groups=groups)
        result = model.fit(method='lbfgs', disp=False)
        
        # Check convergence - fallback to Ridge if failed
        if not result.converged:
            raise ValueError("MixedLM did not converge")
        
        coef = result.fe_params
        se = result.bse_fe
        importance = np.abs(coef[1:]) / (se[1:] + 1e-10)
        importance = np.nan_to_num(importance, nan=0.0, posinf=0.0, neginf=0.0).astype(float)

        # Sanity-check predictive behavior; MixedLM can be numerically unstable on small/collinear groups.
        try:
            X_pred = add_constant(X, has_constant='add')
            pred = result.predict(exog=X_pred)
            r2_in = float(r2_score(y, pred))
            if (not np.isfinite(r2_in)) or (r2_in < -1.0):
                raise ValueError(f"MixedLM unstable R2={r2_in}")
        except Exception as e:
            raise ValueError(f"MixedLM prediction check failed: {e}")

        return {
            'model': result,
            'importance': importance,
            'success': True,
            'type': 'MixedLM'
        }
    except Exception as e:
        print(f"  MixedLM failed ({e}), using Ridge regression as fallback")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
        model.fit(X_scaled, y)
        importance = np.abs(model.coef_)
        return {
            'model': model,
            'scaler': scaler,
            'importance': importance,
            'success': True,
            'type': 'Ridge'
        }


def fit_xgboost(X, y, cv_strategy):
    """XGBoost or GradientBoostingRegressor (fallback) with time-series CV."""
    if HAS_XGB:
        param_grid = {
            'n_estimators': [100],
            'max_depth': [5],
            'learning_rate': [0.1],
        }
        base_model = xgb.XGBRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            objective='reg:squarederror'
        )
    else:
        param_grid = {
            'n_estimators': [100],
            'max_depth': [5],
            'learning_rate': [0.1],
        }
        base_model = GradientBoostingRegressor(
            random_state=RANDOM_STATE,
            loss='squared_error'
        )
    grid_search = GridSearchCV(
        base_model, param_grid, cv=cv_strategy,
        scoring='neg_mean_squared_error', n_jobs=1, verbose=0
    )
    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_
    return {
        'model': best_model,
        'importance': best_model.feature_importances_,
        'best_params': grid_search.best_params_,
        'cv_score': -grid_search.best_score_,
        'type': 'XGBoost' if HAS_XGB else 'GradientBoosting'
    }


def fit_random_forest(X, y, cv_strategy):
    """Random Forest with OOB and grid search."""
    param_grid = {
        'n_estimators': [100],
        'max_depth': [10],
        'min_samples_split': [5],
    }
    rf_base = RandomForestRegressor(
        max_features='sqrt',
        min_samples_leaf=5,
        bootstrap=True,
        oob_score=True,
        n_jobs=1,
        random_state=RANDOM_STATE
    )
    grid_search = GridSearchCV(
        rf_base, param_grid, cv=cv_strategy,
        scoring='neg_mean_squared_error', n_jobs=1, verbose=0
    )
    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_
    return {
        'model': best_model,
        'importance': best_model.feature_importances_,
        'oob_score': best_model.oob_score_,
        'best_params': grid_search.best_params_,
        'cv_score': -grid_search.best_score_
    }


# =============================================================================
# Consistency & Synergistic Analysis
# =============================================================================

def analyze_consistency(importance_dict, feature_names):
    """Friedman test and Kendall's W for ranking consistency."""
    # Build rank matrix: rows=features, cols=models
    imp_matrix = np.column_stack([
        importance_dict['mixed_effects'],
        importance_dict['xgboost'],
        importance_dict['random_forest']
    ])
    # Guard against NaN/Inf importance (e.g., unstable SE from MixedLM)
    imp_matrix = np.nan_to_num(imp_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Rank within each column (model)
    ranks = np.zeros_like(imp_matrix)
    for j in range(imp_matrix.shape[1]):
        ranks[:, j] = stats.rankdata(-imp_matrix[:, j])  # Higher = better rank 1
    
    # Kendall's W (agreement among models on feature ranks)
    # NOTE: R_i must sum ranks across models for each feature (axis=1).
    n, k = ranks.shape  # n=features, k=models
    R_i = ranks.sum(axis=1)
    R_bar = k * (n + 1) / 2.0
    S = np.sum((R_i - R_bar) ** 2)
    W = 12.0 * S / (k ** 2 * (n ** 3 - n)) if n > 1 else 0.0
    W = float(np.clip(W, 0.0, 1.0))

    # Friedman test on ranks (chi-square approximation)
    try:
        friedman_stat, friedman_p = stats.friedmanchisquare(*[ranks[:, j] for j in range(k)])
        friedman_stat = float(friedman_stat)
        friedman_p = float(friedman_p)
    except Exception:
        friedman_stat, friedman_p = 0.0, 1.0
    
    # Integrated weights (inverse variance of ranks)
    rank_std = ranks.std(axis=1) + 1e-10
    weights = (1 / rank_std) / (1 / rank_std).sum()
    
    return {
        'friedman_stat': friedman_stat,
        'friedman_p': friedman_p,
        'kendall_w': W,
        'ranks': ranks,
        'weights': weights,
        'integrated_importance': np.average(imp_matrix, axis=1, weights=[1/3, 1/3, 1/3])
    }


def synergistic_analysis(xgb_model, rf_model, X, y, feature_names):
    """Compare XGBoost and Random Forest: correlation, discrepancy, stability."""
    xgb_imp = xgb_model['importance']
    rf_imp = rf_model['importance']
    
    correlation = {
        'pearson': np.corrcoef(xgb_imp, rf_imp)[0, 1] if len(xgb_imp) > 1 else 0,
        'spearman': spearmanr(xgb_imp, rf_imp).correlation if len(xgb_imp) > 1 else 0,
        'kendall': kendalltau(xgb_imp, rf_imp).correlation if len(xgb_imp) > 1 else 0,
    }
    
    imp_diff = xgb_imp - rf_imp
    threshold = np.percentile(np.abs(imp_diff), 90)
    high_discrepancy_idx = np.where(np.abs(imp_diff) >= threshold)[0]
    
    # RF tree-level stability
    tree_importances = np.array([t.feature_importances_ for t in rf_model['model'].estimators_])
    stability = {
        'mean_importance': np.mean(tree_importances, axis=0),
        'std_importance': np.std(tree_importances, axis=0),
        'cv_importance': np.std(tree_importances, axis=0) / (np.mean(tree_importances, axis=0) + 1e-10),
    }
    
    return {
        'importance_correlation': correlation,
        'discrepancy_features': {
            'indices': high_discrepancy_idx,
            'names': [feature_names[i] for i in high_discrepancy_idx],
            'xgb_imp': xgb_imp[high_discrepancy_idx],
            'rf_imp': rf_imp[high_discrepancy_idx],
        },
        'stability': stability,
        'oob_score': rf_model.get('oob_score', None),
    }


def stability_accuracy_tradeoff(X, y, cv_splits=5, dim_indices=None):
    """Compare XGB vs RF across CV folds: accuracy and importance stability.

    If dim_indices is provided, also compute stability on aggregated big-dim importances.
    """
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    xgb_scores, rf_scores = [], []
    xgb_imps, rf_imps = [], []
    
    xgb_m = (xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
             if HAS_XGB else GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=RANDOM_STATE))
    rf_m = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=RANDOM_STATE)
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        xgb_m.fit(X_train, y_train)
        rf_m.fit(X_train, y_train)
        
        xgb_scores.append(r2_score(y_test, xgb_m.predict(X_test)))
        rf_scores.append(r2_score(y_test, rf_m.predict(X_test)))
        xgb_imps.append(xgb_m.feature_importances_)
        rf_imps.append(rf_m.feature_importances_)
    
    xgb_imps = np.array(xgb_imps)
    rf_imps = np.array(rf_imps)
    
    def _agg_fold_imps(imps_2d):
        # imps_2d: folds x features
        if not dim_indices:
            return None
        dim_names = list(dim_indices.keys())
        out = np.zeros((imps_2d.shape[0], len(dim_names)), dtype=float)
        for j, d in enumerate(dim_names):
            idx = dim_indices.get(d, [])
            if idx:
                out[:, j] = np.sum(imps_2d[:, idx], axis=1)
        return out
    
    out = {
        'xgb_accuracy_mean': np.mean(xgb_scores),
        'xgb_accuracy_std': np.std(xgb_scores),
        'rf_accuracy_mean': np.mean(rf_scores),
        'rf_accuracy_std': np.std(rf_scores),
        'xgb_stability': np.std(xgb_imps, axis=0).mean(),
        'rf_stability': np.std(rf_imps, axis=0).mean(),
        'stability_ratio': np.std(rf_imps, axis=0).mean() / (np.std(xgb_imps, axis=0).mean() + 1e-10),
        'accuracy_ratio': np.mean(xgb_scores) / (np.mean(rf_scores) + 1e-10),
    }
    
    xgb_dim_imps = _agg_fold_imps(xgb_imps)
    rf_dim_imps = _agg_fold_imps(rf_imps)
    if xgb_dim_imps is not None and rf_dim_imps is not None:
        out.update({
            'xgb_stability_dim': float(np.std(xgb_dim_imps, axis=0).mean()),
            'rf_stability_dim': float(np.std(rf_dim_imps, axis=0).mean()),
        })
    return out


# =============================================================================
# Integrated Pipeline
# =============================================================================

def integrated_modeling_pipeline():
    """Main pipeline: load data, fit models, analyze, visualize."""
    print("=" * 60)
    print("Integrated Modeling Pipeline: XGBoost + RF + Mixed Effects")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load data
    print("\n[1] Loading and preparing data...")
    X, y, groups, feature_names, df = load_and_prepare_data()
    X_arr = X.values
    print(f"    Samples: {len(y)}, Features: {len(feature_names)}")
    
    # Define 5 big dimensions early (used by plots/diagnostics)
    big_dims = ['age_normalized', 'partner_mean_score', 'season', 'state_weight', 'industry']
    industry_idx = [i for i, c in enumerate(feature_names) if c.startswith('industry_')]
    dim_indices = {
        'age_normalized': [i for i, c in enumerate(feature_names) if c == 'age_normalized'],
        'partner_mean_score': [i for i, c in enumerate(feature_names) if c == 'partner_mean_score'],
        'season': [i for i, c in enumerate(feature_names) if c == 'season'],
        'state_weight': [i for i, c in enumerate(feature_names) if c == 'state_weight'],
        'industry': industry_idx,
    }
    
    # 2. Cross-validation strategy
    n_splits = max(2, min(5, len(y) // 20))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # 3. Fit models (with fail-safe)
    print("\n[2] Fitting models...")
    
    me_result = fit_mixed_effects(X_arr, y, groups)
    importance_me = me_result['importance']
    print(f"    Mixed Effects: {me_result['type']} OK")
    
    xgb_result = fit_xgboost(X_arr, y, tscv)
    print(f"    XGBoost: CV MSE = {xgb_result['cv_score']:.4f}")
    
    rf_result = fit_random_forest(X_arr, y, tscv)
    print(f"    Random Forest: OOB R2 = {rf_result['oob_score']:.4f}")
    
    # 4. Feature importance
    importance_dict = {
        'mixed_effects': importance_me,
        'xgboost': xgb_result['importance'],
        'random_forest': rf_result['importance'],
    }
    
    # Normalize to [0,1] for comparison
    def z_norm(x):
        x = np.nan_to_num(np.array(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        return (x - x.min()) / (x.max() - x.min() + 1e-10)
    
    imp_norm = {k: z_norm(v) for k, v in importance_dict.items()}
    
    # 5. Consistency analysis (feature-level; kept for diagnostics)
    print("\n[3] Consistency analysis...")
    consistency = analyze_consistency(importance_dict, feature_names)
    print(f"    Kendall's W (feature-level): {consistency['kendall_w']:.4f}")
    
    # 6. Synergistic analysis
    synergy = synergistic_analysis(xgb_result, rf_result, X_arr, y, feature_names)
    print(f"    XGB-RF Spearman correlation: {synergy['importance_correlation']['spearman']:.4f}")
    
    # 7. Stability-accuracy tradeoff
    tradeoff = stability_accuracy_tradeoff(X_arr, y, cv_splits=n_splits, dim_indices=dim_indices)
    print(f"    XGB R2: {tradeoff['xgb_accuracy_mean']:.4f}, RF R2: {tradeoff['rf_accuracy_mean']:.4f}")

    # 7b. Performance summary (train vs CV, with fold-wise partner encoding)
    perf = _evaluate_train_cv_r2(
        df=df,
        feature_cols=feature_names,
        y=y,
        cv=tscv,
        xgb_result=xgb_result,
        rf_result=rf_result,
        me_result=me_result,
        random_state=RANDOM_STATE
    )
    
    # 8. Dimension-level grouped importance (5 big feature groups)
    # Mixed Effects/Ridge: standardized linear strength (MixedLM approx |beta|/SE)
    # XGBoost: split-loss decrease proxy via feature_importances_
    # Random Forest: impurity decrease via feature_importances_
    # (big_dims, industry_idx, dim_indices already defined above)
    
    def _agg_to_dims(imp_vec):
        imp_vec = np.asarray(imp_vec, dtype=float)
        out = []
        for d in big_dims:
            idx = dim_indices.get(d, [])
            out.append(float(np.sum(imp_vec[idx])) if len(idx) else 0.0)
        return np.array(out, dtype=float)
    
    dim_raw = {
        'mixed_effects': _agg_to_dims(importance_dict['mixed_effects']),
        'xgboost': _agg_to_dims(importance_dict['xgboost']),
        'random_forest': _agg_to_dims(importance_dict['random_forest']),
    }
    dim_consistency = analyze_consistency(dim_raw, big_dims)
    print(f"    Kendall's W (dimension-level): {dim_consistency['kendall_w']:.4f}")
    
    # 8b. Integrated importance (dimension-level; final reported importance)
    w1, w2, w3 = 1/3, 1/3, 1/3
    if dim_consistency['kendall_w'] > 0.7:
        w1, w2, w3 = 0.4, 0.35, 0.25  # Slight boost to ME when consistent at dimension level

    dim_norm = {k: z_norm(v) for k, v in dim_raw.items()}
    integrated_dim = w1 * dim_norm['mixed_effects'] + w2 * dim_norm['xgboost'] + w3 * dim_norm['random_forest']
    
    # Also keep a feature-level integrated importance for downstream (non-dimension) plots
    integrated = w1 * imp_norm['mixed_effects'] + w2 * imp_norm['xgboost'] + w3 * imp_norm['random_forest']
    
    dim_table = pd.DataFrame({
        'dimension': big_dims,
        'me_norm': dim_norm['mixed_effects'],
        'xgb_norm': dim_norm['xgboost'],
        'rf_norm': dim_norm['random_forest'],
        'integrated_importance': integrated_dim,
        'me_raw': dim_raw['mixed_effects'],
        'xgb_raw': dim_raw['xgboost'],
        'rf_raw': dim_raw['random_forest'],
    }).sort_values('integrated_importance', ascending=False)
    
    dim_table.to_csv(os.path.join(OUTPUT_DIR, 'dimension_integrated_importance.csv'), index=False)
    print("\n[Dimension-level integrated importance]:")
    print(dim_table[['dimension', 'integrated_importance']].to_string(index=False))
    print("    Saved: dimension_integrated_importance.csv")
    
    # Save individual industry importance table (which profession matters most)
    if industry_idx:
        # Industry-only small-dimension analysis (profession-level; one-hot columns only)
        # IMPORTANT: This analysis is performed within the industry subspace only
        # (i.e., normalization/aggregation does NOT mix with the 5 big dimensions).
        ind_feat = [feature_names[i] for i in industry_idx]
        ind_prof = [n.replace('industry_', '') for n in ind_feat]
        
        me_ind_raw = np.asarray(importance_dict['mixed_effects'], dtype=float)[industry_idx]
        xgb_ind_raw = np.asarray(importance_dict['xgboost'], dtype=float)[industry_idx]
        rf_ind_raw = np.asarray(importance_dict['random_forest'], dtype=float)[industry_idx]
        
        # Normalize within industry-only subset for fair comparison
        me_ind_norm = z_norm(me_ind_raw)
        xgb_ind_norm = z_norm(xgb_ind_raw)
        rf_ind_norm = z_norm(rf_ind_raw)
        
        # Optionally adjust weights based on industry-only consistency
        ind_consistency = analyze_consistency(
            {'mixed_effects': me_ind_raw, 'xgboost': xgb_ind_raw, 'random_forest': rf_ind_raw},
            ind_prof
        )
        w1_ind, w2_ind, w3_ind = 1/3, 1/3, 1/3
        if ind_consistency.get('kendall_w', 0.0) > 0.7:
            w1_ind, w2_ind, w3_ind = 0.4, 0.35, 0.25
        
        ind_integrated = w1_ind * me_ind_norm + w2_ind * xgb_ind_norm + w3_ind * rf_ind_norm
        
        industry_only_table = pd.DataFrame({
            'feature': ind_feat,
            'profession': ind_prof,
            'me_raw': me_ind_raw,
            'xgb_raw': xgb_ind_raw,
            'rf_raw': rf_ind_raw,
            'me_norm': me_ind_norm,
            'xgb_norm': xgb_ind_norm,
            'rf_norm': rf_ind_norm,
            'integrated_industry_only': ind_integrated,
        }).sort_values('integrated_industry_only', ascending=False)
        
        industry_only_table.to_csv(os.path.join(OUTPUT_DIR, 'industry_only_integrated_importance.csv'), index=False)
        print("    Saved: industry_only_integrated_importance.csv (industry-only profession importance)")
        
        ind_imp = pd.DataFrame({
            'feature': ind_feat,
            'importance_me': me_ind_raw,
            'importance_rf': rf_ind_raw,
            'importance_xgb': xgb_ind_raw,
        })
        ind_imp = ind_imp.sort_values('importance_rf', ascending=False)
        ind_imp.to_csv(os.path.join(OUTPUT_DIR, 'industry_individual_importance.csv'), index=False)
        print(f"    Saved: industry_individual_importance.csv (which profession matters most)")
    
    # 9. Visualizations
    print("\n[4] Generating visualizations...")
    create_visualizations(
        importance_dict, imp_norm, feature_names, consistency, synergy, tradeoff,
        integrated, X_arr, y, xgb_result, rf_result, me_result,
        dim_importance=dim_table,
        dim_imp_norm=dim_norm,
        dim_names=big_dims,
        dim_consistency=dim_consistency,
        dim_integrated=integrated_dim,
        dim_indices=dim_indices,
        industry_only_table=industry_only_table if industry_idx else None,
        perf_summary=perf
    )
    
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    return {
        'me_result': me_result,
        'xgb_result': xgb_result,
        'rf_result': rf_result,
        'consistency': consistency,
        'synergy': synergy,
        'tradeoff': tradeoff,
    }


# =============================================================================
# Visualizations
# =============================================================================

def create_visualizations(imp_dict, imp_norm, feature_names, consistency, synergy, tradeoff,
                          integrated, X, y, xgb_result, rf_result, me_result,
                          dim_importance=None, dim_imp_norm=None, dim_names=None,
                          dim_consistency=None, dim_integrated=None,
                          industry_only_table=None,
                          dim_indices=None,
                          perf_summary=None):
    """Create rich, publication-quality visualizations."""
    
    # Style: modern, clean, colorblind-friendly
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'figure.dpi': 120,
        'savefig.dpi': 150,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    
    colors = {
        'me': '#2E86AB',      # Blue
        'xgb': '#E94F37',     # Red-orange
        'rf': '#44AF69',      # Green
        'integrated': '#7B2CBF',  # Purple
    }
    
    # --- Figure 1: Triple Importance (dimension-level, 5 groups) ---
    _dim_names = dim_names if dim_names is not None else ['age_normalized', 'partner_mean_score', 'season', 'state_weight', 'industry']
    _dim_imp_norm = dim_imp_norm
    if _dim_imp_norm is None:
        # Safety fallback: show feature-level normalized importances if dimension-level not provided
        _dim_names = feature_names
        _dim_imp_norm = imp_norm
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(_dim_names))
    width = 0.27
    ax1.bar(x - width, _dim_imp_norm['mixed_effects'], width, label='Mixed Effects', color=colors['me'], alpha=0.9)
    ax1.bar(x, _dim_imp_norm['xgboost'], width, label='XGBoost', color=colors['xgb'], alpha=0.9)
    ax1.bar(x + width, _dim_imp_norm['random_forest'], width, label='Random Forest', color=colors['rf'], alpha=0.9)
    ax1.set_ylabel('Normalized Importance')
    ax1.set_xlabel('Feature Groups' if _dim_imp_norm is dim_imp_norm else 'Features')
    ax1.set_title('Triple Model Importance Comparison', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(_dim_names, rotation=30 if _dim_imp_norm is dim_imp_norm else 45, ha='right')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, 1.1)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, '01_triple_importance.png'), bbox_inches='tight')
    plt.close(fig1)
    
    # --- Figure 2: Integrated Importance + Consistency (dimension-level, 5 groups) ---
    _cons = dim_consistency if dim_consistency is not None else consistency
    _names_for_integrated = dim_names if dim_names is not None else feature_names
    _integrated_for_plot = dim_integrated if dim_integrated is not None else integrated
    _integrated_for_plot = np.asarray(_integrated_for_plot, dtype=float)
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))
    sorted_idx = np.argsort(_integrated_for_plot)[::-1]
    ax2a.barh(range(len(_names_for_integrated)), _integrated_for_plot[sorted_idx], color=colors['integrated'], alpha=0.8)
    ax2a.set_yticks(range(len(_names_for_integrated)))
    ax2a.set_yticklabels([_names_for_integrated[i] for i in sorted_idx])
    ax2a.set_xlabel('Integrated Importance')
    ax2a.set_title('Integrated Feature Importance (5 Groups)', fontweight='bold')
    ax2a.invert_yaxis()
    metrics = ["Kendall's W", "Friedman χ²"]
    values = [
        float(_cons.get('kendall_w', 0.0)),
        float(min(_cons.get('friedman_stat', 0.0), 50.0)),
    ]
    bars = ax2b.bar(metrics, values, color=[colors['me'], colors['xgb']], alpha=0.8)
    ax2b.set_ylabel('Value')
    ax2b.set_title('Model Consistency Metrics', fontweight='bold')
    for b, v in zip(bars, values):
        ax2b.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{v:.3f}', ha='center', fontsize=10)
    ax2b.text(0.5, 0.92, f"Friedman p={_cons.get('friedman_p', 1.0):.3g}",
              transform=ax2b.transAxes, ha='center', fontsize=10, alpha=0.9)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, '02_integrated_importance.png'), bbox_inches='tight')
    plt.close(fig2)
    
    # --- Figure 13: Dimension-level integrated importance (5 big groups) ---
    if dim_importance is not None and len(dim_importance) > 0:
        fig13, ax13 = plt.subplots(figsize=(8, 5))
        # Accept either DataFrame (preferred) or dict-like
        if isinstance(dim_importance, pd.DataFrame):
            tmp = dim_importance.copy()
            if 'dimension' in tmp.columns and 'integrated_importance' in tmp.columns:
                tmp = tmp.sort_values('integrated_importance', ascending=True)
                dim_names = tmp['dimension'].tolist()
                dim_vals = tmp['integrated_importance'].astype(float).tolist()
            else:
                dim_names, dim_vals = [], []
        else:
            # Fallback: assume mapping dimension -> value
            dim_names = list(dim_importance.keys())
            dim_vals = [float(dim_importance[d]) for d in dim_names]
        ax13.barh(dim_names, dim_vals, color=colors['integrated'], alpha=0.8)
        ax13.set_xlabel('Integrated Importance (dimension-level)')
        ax13.set_title('Dimension-Level Integrated Importance', fontweight='bold')
        ax13.invert_yaxis()
        fig13.tight_layout()
        fig13.savefig(os.path.join(OUTPUT_DIR, '13_dimension_importance.png'), bbox_inches='tight')
        plt.close(fig13)
    
    # --- Figure 14: Industry-only integrated importance (profession-level; one-hot) ---
    if industry_only_table is not None and len(industry_only_table) > 0:
        ind_df = industry_only_table.copy()
        # Show top-K to keep readability
        top_k = int(min(12, len(ind_df)))
        ind_df = ind_df.sort_values('integrated_industry_only', ascending=False).head(top_k)
        ind_df = ind_df.iloc[::-1]
        
        fig14, ax14 = plt.subplots(figsize=(10, 6))
        ax14.barh(ind_df['profession'], ind_df['integrated_industry_only'],
                  color=colors['integrated'], alpha=0.85)
        ax14.set_xlabel('Integrated Importance (industry-only)')
        ax14.set_title('Industry-only Profession Importance (one-hot, top-K)', fontweight='bold')
        fig14.tight_layout()
        fig14.savefig(os.path.join(OUTPUT_DIR, '14_industry_only_importance.png'), bbox_inches='tight')
        plt.close(fig14)
        
        # --- Figure 15: Industry-only model comparison heatmap (top-K) ---
        fig15, ax15 = plt.subplots(figsize=(8, 6))
        mat = ind_df[['me_norm', 'xgb_norm', 'rf_norm']].to_numpy(dtype=float)
        im = ax15.imshow(mat, aspect='auto', cmap='viridis', vmin=0.0, vmax=1.0)
        ax15.set_yticks(range(len(ind_df)))
        ax15.set_yticklabels(ind_df['profession'])
        ax15.set_xticks([0, 1, 2])
        ax15.set_xticklabels(['ME/Ridge', 'XGBoost', 'RF'])
        ax15.set_title('Industry-only Importance by Model (one-hot, top-K)', fontweight='bold')
        plt.colorbar(im, ax=ax15, label='Normalized importance (industry-only)')
        fig15.tight_layout()
        fig15.savefig(os.path.join(OUTPUT_DIR, '15_industry_only_heatmap.png'), bbox_inches='tight')
        plt.close(fig15)
        
        # --- Figure 16: Industry-only table (top-K) ---
        # A compact, report-friendly table view of the same ranking.
        fig16, ax16 = plt.subplots(figsize=(9, 0.55 * (top_k + 2)))
        ax16.axis('off')
        
        table_df = ind_df.copy()
        table_df = table_df[['profession', 'integrated_industry_only', 'me_norm', 'xgb_norm', 'rf_norm']]
        table_df = table_df.rename(columns={
            'profession': 'Profession',
            'integrated_industry_only': 'Integrated',
            'me_norm': 'ME/Ridge',
            'xgb_norm': 'XGBoost',
            'rf_norm': 'RF',
        })
        # Format numbers for display
        for c in ['Integrated', 'ME/Ridge', 'XGBoost', 'RF']:
            table_df[c] = table_df[c].map(lambda v: f"{float(v):.3f}")
        
        tbl = ax16.table(
            cellText=table_df.values,
            colLabels=table_df.columns.tolist(),
            loc='center',
            cellLoc='center',
            colLoc='center'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1, 1.35)
        ax16.set_title('Industry-only Profession Importance (table, top-K)', fontweight='bold', pad=12)
        
        fig16.tight_layout()
        fig16.savefig(os.path.join(OUTPUT_DIR, '16_industry_only_table.png'), bbox_inches='tight')
        plt.close(fig16)
    
    # --- Figure 3: XGB vs RF Correlation Scatter (dimension-level) ---
    _dim_names = dim_names if dim_names is not None else ['age_normalized', 'partner_mean_score', 'season', 'state_weight', 'industry']
    # Prefer raw dimension importances from dim_importance table; fallback to normalized arrays.
    if isinstance(dim_importance, pd.DataFrame) and {'dimension', 'xgb_raw', 'rf_raw'}.issubset(set(dim_importance.columns)):
        m = dim_importance.set_index('dimension')
        xgb_v = np.array([float(m.loc[d, 'xgb_raw']) if d in m.index else 0.0 for d in _dim_names], dtype=float)
        rf_v = np.array([float(m.loc[d, 'rf_raw']) if d in m.index else 0.0 for d in _dim_names], dtype=float)
    else:
        xgb_v = np.asarray((dim_imp_norm or {}).get('xgboost', np.zeros(len(_dim_names))), dtype=float)
        rf_v = np.asarray((dim_imp_norm or {}).get('random_forest', np.zeros(len(_dim_names))), dtype=float)
    sp = spearmanr(xgb_v, rf_v).correlation if len(xgb_v) > 1 else 0.0
    fig3, ax3 = plt.subplots(figsize=(8, 7))
    ax3.scatter(xgb_v, rf_v, c=colors['xgb'], alpha=0.8, s=220, edgecolors='white')
    for i, d in enumerate(_dim_names):
        ax3.annotate(d, (xgb_v[i], rf_v[i]), fontsize=10, alpha=0.9, xytext=(6, 6), textcoords='offset points')
    lim_max = float(max(np.max(xgb_v), np.max(rf_v)) * 1.15 + 1e-12)
    lims = [0.0, lim_max]
    ax3.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
    ax3.set_xlim(lims)
    ax3.set_ylim(lims)
    ax3.set_xlabel('XGBoost Importance (dimension-level)')
    ax3.set_ylabel('Random Forest Importance (dimension-level)')
    ax3.set_title(f"XGB vs RF Importance (5 Dimensions, Spearman r={sp:.3f})", fontweight='bold')
    ax3.legend()
    ax3.set_aspect('equal')
    fig3.tight_layout()
    fig3.savefig(os.path.join(OUTPUT_DIR, '03_xgb_rf_correlation.png'), bbox_inches='tight')
    plt.close(fig3)
    
    # --- Figure 4: Stability-Accuracy Tradeoff ---
    fig4, ax4 = plt.subplots(figsize=(8, 6))
    # Prefer dimension-level stability if available
    xgb_stab = float(tradeoff.get('xgb_stability_dim', tradeoff.get('xgb_stability', 0.0)))
    rf_stab = float(tradeoff.get('rf_stability_dim', tradeoff.get('rf_stability', 0.0)))
    ax4.scatter(tradeoff['xgb_accuracy_mean'], xgb_stab, s=200, c=colors['xgb'], 
               label='XGBoost', alpha=0.8, edgecolors='black')
    ax4.scatter(tradeoff['rf_accuracy_mean'], rf_stab, s=200, c=colors['rf'],
               label='Random Forest', alpha=0.8, edgecolors='black')
    ax4.set_xlabel('Mean R2 (Accuracy)')
    ax4.set_ylabel('Importance Std (Instability)')
    ax4.set_title('Stability vs Accuracy Tradeoff (dimension-level)', fontweight='bold')
    ax4.legend()
    fig4.tight_layout()
    fig4.savefig(os.path.join(OUTPUT_DIR, '04_stability_accuracy.png'), bbox_inches='tight')
    plt.close(fig4)
    
    # --- Figure 5: RF Tree-Level Stability (dimension-level) ---
    tree_imps = np.array([t.feature_importances_ for t in rf_result['model'].estimators_])
    if dim_indices:
        _dim_names = list(dim_indices.keys())
        dim_tree = np.zeros((tree_imps.shape[0], len(_dim_names)), dtype=float)
        for j, d in enumerate(_dim_names):
            idx = dim_indices.get(d, [])
            if idx:
                dim_tree[:, j] = np.sum(tree_imps[:, idx], axis=1)
        mean_imp = dim_tree.mean(axis=0)
        std_imp = dim_tree.std(axis=0)
        labels = _dim_names
    else:
        mean_imp = tree_imps.mean(axis=0)
        std_imp = tree_imps.std(axis=0)
        labels = feature_names
    fig5, ax5 = plt.subplots(figsize=(9, 5.5))
    x_pos = np.arange(len(labels))
    ax5.bar(x_pos, mean_imp, 0.6, yerr=std_imp, capsize=3, color=colors['rf'], alpha=0.8, label='Mean +/- Std')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(labels, rotation=30 if dim_indices else 45, ha='right')
    ax5.set_ylabel('Importance')
    ax5.set_title('Random Forest: Tree-Level Importance Stability (dimension-level)', fontweight='bold')
    fig5.tight_layout()
    fig5.savefig(os.path.join(OUTPUT_DIR, '05_rf_stability.png'), bbox_inches='tight')
    plt.close(fig5)
    
    # --- Figure 6: Model Performance Comparison (Train vs CV) ---
    fig6, ax6 = plt.subplots(figsize=(10, 5))

    model_keys = ['mixed_effects', 'xgboost', 'random_forest']
    model_labels = ['Mixed Effects', 'XGBoost', 'Random Forest']
    train_r2 = []
    cv_mean = []
    cv_std = []

    if perf_summary is not None:
        for k in model_keys:
            train_r2.append(float(perf_summary['in_sample_r2'].get(k, np.nan)))
            cv_mean.append(float(perf_summary['cv_r2'].get(k, {}).get('mean', np.nan)))
            cv_std.append(float(perf_summary['cv_r2'].get(k, {}).get('std', 0.0)))
    else:
        # Fallback: show in-sample only (legacy)
        if me_result['type'] == 'Ridge':
            pred_me = me_result['model'].predict(me_result['scaler'].transform(X))
        else:
            from statsmodels.tools.tools import add_constant
            X_const = add_constant(X, has_constant='add')
            pred_me = me_result['model'].predict(exog=X_const)
        pred_xgb = xgb_result['model'].predict(X)
        pred_rf = rf_result['model'].predict(X)
        train_r2 = [r2_score(y, pred_me), r2_score(y, pred_xgb), r2_score(y, pred_rf)]
        cv_mean = [np.nan, np.nan, np.nan]
        cv_std = [0.0, 0.0, 0.0]

    x_pos = np.arange(len(model_labels))
    width = 0.35
    bars_train = ax6.bar(x_pos - width/2, train_r2, width, label='Train (in-sample)',
                         color=[colors['me'], colors['xgb'], colors['rf']], alpha=0.85)
    bars_cv = ax6.bar(x_pos + width/2, cv_mean, width, yerr=cv_std, capsize=4,
                      label='CV test (mean+/-std)', color='gray', alpha=0.6)

    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(model_labels)
    ax6.set_ylabel('R2 Score')
    ax6.set_title('Model Performance: Train vs Cross-Validation', fontweight='bold')
    ax6.axhline(0, color='black', linewidth=0.6, alpha=0.5)
    ax6.legend()
    for b in bars_train:
        v = b.get_height()
        if np.isfinite(v):
            ax6.text(b.get_x() + b.get_width()/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
    for b in bars_cv:
        v = b.get_height()
        if np.isfinite(v):
            ax6.text(b.get_x() + b.get_width()/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    fig6.tight_layout()
    fig6.savefig(os.path.join(OUTPUT_DIR, '06_model_performance.png'), bbox_inches='tight')
    plt.close(fig6)
    
    # --- Figure 7: Heatmap - Importance Ranks (dimension-level) ---
    fig7, ax7 = plt.subplots(figsize=(8, 5.5))
    if isinstance(dim_importance, pd.DataFrame) and {'dimension', 'me_raw', 'xgb_raw', 'rf_raw'}.issubset(set(dim_importance.columns)):
        m = dim_importance.set_index('dimension')
        me_v = np.array([float(m.loc[d, 'me_raw']) if d in m.index else 0.0 for d in _dim_names], dtype=float)
        xgb_v = np.array([float(m.loc[d, 'xgb_raw']) if d in m.index else 0.0 for d in _dim_names], dtype=float)
        rf_v = np.array([float(m.loc[d, 'rf_raw']) if d in m.index else 0.0 for d in _dim_names], dtype=float)
    else:
        me_v = np.asarray((dim_imp_norm or {}).get('mixed_effects', np.zeros(len(_dim_names))), dtype=float)
        xgb_v = np.asarray((dim_imp_norm or {}).get('xgboost', np.zeros(len(_dim_names))), dtype=float)
        rf_v = np.asarray((dim_imp_norm or {}).get('random_forest', np.zeros(len(_dim_names))), dtype=float)
    rank_matrix = np.column_stack([
        stats.rankdata(-me_v),
        stats.rankdata(-xgb_v),
        stats.rankdata(-rf_v),
    ])
    im = ax7.imshow(rank_matrix, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=len(_dim_names))
    ax7.set_xticks([0, 1, 2])
    ax7.set_xticklabels(['Mixed Effects', 'XGBoost', 'RF'])
    ax7.set_yticks(range(len(_dim_names)))
    ax7.set_yticklabels(_dim_names)
    ax7.set_title('Importance Ranks by Model (5 Dimensions, 1=Most Important)', fontweight='bold')
    plt.colorbar(im, ax=ax7, label='Rank')
    fig7.tight_layout()
    fig7.savefig(os.path.join(OUTPUT_DIR, '07_rank_heatmap.png'), bbox_inches='tight')
    plt.close(fig7)
    
    # --- Figure 8: Discrepancy (XGB vs RF, dimension-level) ---
    # Show all 5 dimensions side-by-side to avoid confusion with industry_* dummies.
    fig8, ax8 = plt.subplots(figsize=(9, 4.8))
    # Use normalized for readability
    xgb_n = np.asarray((dim_imp_norm or {}).get('xgboost', np.zeros(len(_dim_names))), dtype=float)
    rf_n = np.asarray((dim_imp_norm or {}).get('random_forest', np.zeros(len(_dim_names))), dtype=float)
    x_pos = np.arange(len(_dim_names))
    width = 0.35
    ax8.bar(x_pos - width/2, xgb_n, width, label='XGBoost', color=colors['xgb'], alpha=0.8)
    ax8.bar(x_pos + width/2, rf_n, width, label='Random Forest', color=colors['rf'], alpha=0.8)
    ax8.set_xticks(x_pos)
    ax8.set_xticklabels(_dim_names, rotation=30, ha='right')
    ax8.set_ylabel('Normalized Importance (dimension-level)')
    ax8.set_title('XGB vs RF: Dimension-level Importance Discrepancy', fontweight='bold')
    ax8.legend()
    fig8.tight_layout()
    fig8.savefig(os.path.join(OUTPUT_DIR, '08_discrepancy_features.png'), bbox_inches='tight')
    plt.close(fig8)
    
    # --- Figure 9: Summary Dashboard ---
    fig9 = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig9, hspace=0.35, wspace=0.3)
    
    ax9a = fig9.add_subplot(gs[0, 0])
    ax9a.text(0.5, 0.9, 'Pipeline Summary', ha='center', fontsize=14, fontweight='bold')
    if perf_summary is not None:
        me_cv = perf_summary['cv_r2'].get('mixed_effects', {})
        xgb_cv = perf_summary['cv_r2'].get('xgboost', {})
        rf_cv = perf_summary['cv_r2'].get('random_forest', {})
        summary_text = f"""
    Samples: {len(y)}   Features: {len(feature_names)}

    Kendall's W: {consistency.get('kendall_w', 0):.3f}
    XGB-RF Spearman (importance): {synergy['importance_correlation']['spearman']:.3f}

    Train R2:
      ME={perf_summary['in_sample_r2'].get('mixed_effects', np.nan):.3f}
      XGB={perf_summary['in_sample_r2'].get('xgboost', np.nan):.3f}
      RF={perf_summary['in_sample_r2'].get('random_forest', np.nan):.3f}

    CV R2 (mean+/-std):
      ME={me_cv.get('mean', np.nan):.3f} ({me_cv.get('std', 0.0):.3f})
      XGB={xgb_cv.get('mean', np.nan):.3f} ({xgb_cv.get('std', 0.0):.3f})
      RF={rf_cv.get('mean', np.nan):.3f} ({rf_cv.get('std', 0.0):.3f})

    OOB R2 (RF train): {rf_result.get('oob_score', np.nan):.3f}
    """
    else:
        summary_text = f"""
    Samples: {len(y)}
    Features: {len(feature_names)}
    
    Kendall's W: {consistency.get('kendall_w', 0):.3f}
    XGB-RF Spearman: {synergy['importance_correlation']['spearman']:.3f}
    
    XGB R2: {tradeoff['xgb_accuracy_mean']:.3f}
    RF R2: {tradeoff['rf_accuracy_mean']:.3f}
    RF OOB R2: {rf_result['oob_score']:.3f}
    """
    ax9a.text(0.05, 0.82, summary_text, fontsize=9, family='monospace',
              verticalalignment='top', clip_on=True)
    ax9a.axis('off')
    
    ax9b = fig9.add_subplot(gs[0, 1])
    # Dashboard top chart: use 5 big dimensions
    dash_names = _dim_names
    dash_vals = _integrated_for_plot if dim_integrated is not None else np.asarray(dim_integrated or _integrated_for_plot, dtype=float)
    top_k = min(5, len(dash_names))
    top_idx = np.argsort(dash_vals)[::-1][:top_k]
    ax9b.barh(range(top_k), dash_vals[top_idx], color=colors['integrated'], alpha=0.8)
    ax9b.set_yticks(range(top_k))
    ax9b.set_yticklabels([dash_names[i] for i in top_idx])
    ax9b.set_xlabel('Integrated Importance')
    ax9b.set_title('Top Dimensions', fontweight='bold')
    ax9b.invert_yaxis()
    
    ax9c = fig9.add_subplot(gs[1, :])
    ax9c.bar([0], [float((dim_consistency or consistency).get('kendall_w', 0.0))],
             color=colors['me'], alpha=0.8, label="Kendall's W")
    ax9c.bar([1], [synergy['importance_correlation']['spearman']], color=colors['xgb'], alpha=0.8, label='XGB-RF Corr')
    if perf_summary is not None:
        ax9c.bar([2], [perf_summary['cv_r2'].get('xgboost', {}).get('mean', 0.0)],
                 color=colors['xgb'], alpha=0.8, label='XGB CV R2')
        ax9c.bar([3], [perf_summary['cv_r2'].get('random_forest', {}).get('mean', 0.0)],
                 color=colors['rf'], alpha=0.8, label='RF CV R2')
    else:
        ax9c.bar([2], [tradeoff['xgb_accuracy_mean']], color=colors['xgb'], alpha=0.8, label='XGB R2')
        ax9c.bar([3], [tradeoff['rf_accuracy_mean']], color=colors['rf'], alpha=0.8, label='RF R2')
    ax9c.set_xticks([0, 1, 2, 3])
    ax9c.set_xticklabels(["Kendall's W", 'XGB-RF Corr', 'XGB R2', 'RF R2'])
    ax9c.set_ylabel('Value')
    ax9c.set_title('Key Metrics', fontweight='bold')
    ax9c.legend(loc='upper right', ncol=2)
    
    fig9.suptitle('Integrated Modeling Dashboard', fontsize=16, fontweight='bold', y=1.02)
    fig9.savefig(os.path.join(OUTPUT_DIR, '09_dashboard.png'), bbox_inches='tight')
    plt.close(fig9)
    
    print("    Saved: 01-09, 13 figures to outputs/")


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    integrated_modeling_pipeline()


# =============================================================================
# Environment setup - pip install commands
# =============================================================================
#
# 1. Install Python 3.8+ (from python.org)
#
# 2. Open CMD or PowerShell, cd to project folder:
#    cd your_path\Q3
#
# 3. Create venv (optional, recommended):
#    python -m venv .venv
#    .venv\Scripts\activate
#
# 4. Install dependencies (either):
#    pip install pandas numpy scikit-learn xgboost statsmodels scipy matplotlib seaborn
#    pip install -r requirements.txt
#
# 5. Run:
#    python integrated_modeling_pipeline.py
#
# 6. If XGBoost fails, install Visual C++ Redistributable or use:
#    pip install pandas numpy scikit-learn statsmodels scipy matplotlib seaborn
#    (script falls back to GradientBoostingRegressor)
#
# =============================================================================
