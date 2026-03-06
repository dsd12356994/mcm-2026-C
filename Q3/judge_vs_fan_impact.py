"""
Judge scores vs fan votes: dual-model comparison

COMAP question: Do age, industry, pro dancers impact judges scores and fan votes in the same way?

1. Model A: Predict judge score (avg_score) -> feature importance
2. Model B: Predict fan share (mean fan_share) -> feature importance
3. Compare: Does each feature impact judges vs fans consistently?
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)) or '.', '.mplconfig'))

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) or os.getcwd()
DATA_PATH = os.path.join(_SCRIPT_DIR, 'processed_data_with_weight_副本.csv')
FAN_VOTE_PATH = os.path.join(_SCRIPT_DIR, 'fan_vote_estimates_副本.csv')
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'outputs')
RANDOM_STATE = 42


def _load_csv(path):
    for enc in ('utf-8', 'utf-8-sig', 'gbk'):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)

def _ensure_state_weight(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure `state_weight` exists. If missing, create a proxy from `celebrity_homestate`
    frequency within this dataset.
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
    print("[warn] `state_weight` not found; set to 0.0.")
    return df


def prepare_judge_data():
    """Judge score data: celebrity-season level."""
    df = _ensure_state_weight(_load_csv(DATA_PATH))
    week_cols = [c for c in df.columns if c.startswith('week') and c.endswith('_total_score')]
    week_scores = df[week_cols].replace(0, np.nan)
    df['avg_score'] = week_scores.mean(axis=1)
    df = df.dropna(subset=['avg_score'])
    return df


def prepare_fan_data():
    """Fan vote data: mean fan_share aggregated by celebrity-season."""
    fan = _load_csv(FAN_VOTE_PATH)
    fan_agg = fan.groupby(['season', 'celebrity_name'])['fan_share'].mean().reset_index()
    fan_agg = fan_agg.rename(columns={'fan_share': 'mean_fan_share'})
    return fan_agg


def add_partner_feature(df, target_col):
    """Add partner_mean_score (leave-one-out target encoding)."""
    global_mean = df[target_col].mean()
    partner_sum = df.groupby('ballroom_partner')[target_col].transform('sum')
    partner_count = df.groupby('ballroom_partner')[target_col].transform('count')
    loo_mean = np.where(partner_count > 1,
                        (partner_sum - df[target_col]) / (partner_count - 1),
                        global_mean)
    df['partner_mean'] = loo_mean
    df['partner_mean'] = np.where(partner_count >= 3, df['partner_mean'],
                                  (df['partner_mean'] + global_mean) / 2)
    return df


def get_feature_cols(df):
    """Get feature columns from data."""
    base = ['age_normalized', 'season', 'state_weight', 'partner_mean']
    industry = [c for c in df.columns if c.startswith('industry_')]
    return [c for c in base + industry if c in df.columns]


def _run_partner_impact_table(df_judge, df_fan, output_dir):
    """Partner one-hot: which partner has most impact on Judge/Fan outcomes."""
    base_cols = ['age_normalized', 'season', 'state_weight']
    industry_cols = [c for c in df_judge.columns if c.startswith('industry_')]
    partner_dummies_j = pd.get_dummies(df_judge['ballroom_partner'], prefix='partner')
    partner_dummies_f = pd.get_dummies(df_fan['ballroom_partner'], prefix='partner')
    X_j = pd.concat([df_judge[base_cols + industry_cols].fillna(df_judge[base_cols + industry_cols].median()),
                     partner_dummies_j], axis=1)
    X_f = pd.concat([df_fan[base_cols + industry_cols].fillna(df_fan[base_cols + industry_cols].median()),
                     partner_dummies_f], axis=1)
    X_j = X_j.fillna(X_j.median())
    X_f = X_f.fillna(X_f.median())
    y_j = df_judge['avg_score'].values
    y_f = df_fan['mean_fan_share'].values
    rf_j = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_f = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_j.fit(X_j, y_j)
    rf_f.fit(X_f, y_f)
    partner_cols_j = [c for c in X_j.columns if c.startswith('partner_')]
    partner_cols_f = [c for c in X_f.columns if c.startswith('partner_')]
    imp_j = {c.replace('partner_', ''): rf_j.feature_importances_[list(X_j.columns).index(c)] for c in partner_cols_j}
    imp_f = {c.replace('partner_', ''): rf_f.feature_importances_[list(X_f.columns).index(c)] for c in partner_cols_f}
    partners = sorted(set(imp_j.keys()) | set(imp_f.keys()))
    tab = pd.DataFrame({
        'partner': partners,
        'importance_judge': [imp_j.get(p, 0) for p in partners],
        'importance_fan': [imp_f.get(p, 0) for p in partners],
    })
    tab = tab.sort_values('importance_judge', ascending=False)
    tab.to_csv(os.path.join(output_dir, 'partner_individual_impact.csv'), index=False)
    print(f"Saved: partner_individual_impact.csv (which partner matters most)")


def run_dual_model():
    """Main flow: judge model + fan model + comparison."""
    print("=" * 60)
    print("Judge Scores vs Fan Votes: Dual-Model Impact Analysis")
    print("=" * 60)

    # 1. Judge data
    df_judge = prepare_judge_data()
    df_judge = add_partner_feature(df_judge, 'avg_score')
    feature_cols = get_feature_cols(df_judge)
    X_judge = df_judge[feature_cols].fillna(df_judge[feature_cols].median())
    y_judge = df_judge['avg_score'].values

    # 2. Fan data: merge fan_agg with processed_data
    fan_agg = prepare_fan_data()
    df_base = _ensure_state_weight(_load_csv(DATA_PATH))
    base_cols = ['celebrity_name', 'season', 'ballroom_partner', 'age_normalized', 'state_weight']
    industry_cols = [c for c in df_base.columns if c.startswith('industry_')]
    df_base = df_base[base_cols + industry_cols].drop_duplicates(['celebrity_name', 'season'])
    df_fan = fan_agg.merge(df_base, on=['celebrity_name', 'season'], how='inner')
    df_fan = add_partner_feature(df_fan, 'mean_fan_share')
    X_fan = df_fan[feature_cols].fillna(df_fan[feature_cols].median())
    y_fan = df_fan['mean_fan_share'].values

    # 3. Train models
    rf_judge = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_fan = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_judge.fit(X_judge, y_judge)
    rf_fan.fit(X_fan, y_fan)

    imp_judge = rf_judge.feature_importances_
    imp_fan = rf_fan.feature_importances_

    # 4. Aggregate to 5 big dimensions to avoid mixing with industry_* dummies
    # NOTE: partner feature column is `partner_mean` in this script (displayed as partner_mean_score).
    big_dims = ['age_normalized', 'partner_mean_score', 'season', 'state_weight', 'industry']
    idx_age = feature_cols.index('age_normalized') if 'age_normalized' in feature_cols else None
    idx_season = feature_cols.index('season') if 'season' in feature_cols else None
    idx_state = feature_cols.index('state_weight') if 'state_weight' in feature_cols else None
    idx_partner = feature_cols.index('partner_mean') if 'partner_mean' in feature_cols else None
    industry_idx = [i for i, c in enumerate(feature_cols) if c.startswith('industry_')]

    def _dim_vec(imp):
        v = np.zeros(5, dtype=float)
        if idx_age is not None:
            v[0] = float(imp[idx_age])
        if idx_partner is not None:
            v[1] = float(imp[idx_partner])
        if idx_season is not None:
            v[2] = float(imp[idx_season])
        if idx_state is not None:
            v[3] = float(imp[idx_state])
        v[4] = float(np.sum(imp[industry_idx])) if industry_idx else 0.0
        return v

    imp_judge_dim = _dim_vec(imp_judge)
    imp_fan_dim = _dim_vec(imp_fan)

    # Normalize to [0,1] within the 5 dimensions for comparison plots
    def norm(x):
        x = np.array(x, dtype=float)
        return (x - x.min()) / (x.max() - x.min() + 1e-10)
    imp_judge_n = norm(imp_judge_dim)
    imp_fan_n = norm(imp_fan_dim)

    # 5. Correlation (dimension-level)
    corr = spearmanr(imp_judge_dim, imp_fan_dim).correlation if len(imp_judge_dim) > 1 else 0
    print(f"\nJudge model R2: {r2_score(y_judge, rf_judge.predict(X_judge)):.4f}")
    print(f"Fan model R2:   {r2_score(y_fan, rf_fan.predict(X_fan)):.4f}")
    print(f"Feature importance Spearman correlation (Judge vs Fan): {corr:.4f}")

    # 5b. Industry dimension grouped importance (Judge vs Fan)
    ind_judge = float(imp_judge_dim[4])
    ind_fan = float(imp_fan_dim[4])
    print(f"\n[Industry dimension grouped importance]")
    print(f"  Judge model: {ind_judge:.4f}")
    print(f"  Fan model:   {ind_fan:.4f}")
    print(f"  Judge vs Fan: {'Judge > Fan' if ind_judge > ind_fan else 'Fan >= Judge'}")

    # 6. Discrepancy dimensions
    diff = imp_judge_n - imp_fan_n
    judge_favored = [big_dims[i] for i in np.argsort(diff)[-3:][::-1]]
    fan_favored = [big_dims[i] for i in np.argsort(diff)[:3]]
    print(f"\nDimensions more important for Judges: {judge_favored}")
    print(f"Dimensions more important for Fans:   {fan_favored}")

    # 7. Save individual industry table (which profession matters most)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if industry_idx:
        ind_tab = pd.DataFrame({
            'feature': [feature_cols[i] for i in industry_idx],
            'importance_judge': imp_judge[industry_idx],
            'importance_fan': imp_fan[industry_idx],
        })
        ind_tab = ind_tab.sort_values('importance_judge', ascending=False)
        ind_tab.to_csv(os.path.join(OUTPUT_DIR, 'industry_individual_judge_fan.csv'), index=False)
        print(f"\nSaved: industry_individual_judge_fan.csv (which profession matters most)")

    # 8. Partner one-hot: which partner has most impact
    _run_partner_impact_table(df_judge, df_fan, OUTPUT_DIR)

    # 9. Visualization
    _create_visualizations(big_dims, imp_judge_n, imp_fan_n, imp_judge_dim, imp_fan_dim, corr,
                          ind_judge=ind_judge, ind_fan=ind_fan)
    return {'imp_judge_dim': imp_judge_dim, 'imp_fan_dim': imp_fan_dim, 'dims': big_dims, 'corr': corr,
            'industry_judge': ind_judge, 'industry_fan': ind_fan}


def _create_visualizations(feature_cols, imp_judge_n, imp_fan_n, imp_judge, imp_fan, corr,
                          ind_judge=0, ind_fan=0):
    """Create comparison visualizations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Dual bar chart: Judge vs Fan feature importance
    ax1 = axes[0, 0]
    x = np.arange(len(feature_cols))
    w = 0.35
    ax1.bar(x - w/2, imp_judge_n, w, label='Judge Scores', color='#2E86AB', alpha=0.9)
    ax1.bar(x + w/2, imp_fan_n, w, label='Fan Votes', color='#E94F37', alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(feature_cols, rotation=30, ha='right')
    ax1.set_ylabel('Normalized Importance')
    ax1.set_title('Dimension Importance: Judge Scores vs Fan Votes')
    ax1.legend()

    # 2. Scatter: Judge importance vs Fan importance
    ax2 = axes[0, 1]
    ax2.scatter(imp_judge_n, imp_fan_n, c='#44AF69', alpha=0.7, s=80)
    for i, f in enumerate(feature_cols):
        ax2.annotate(f, (imp_judge_n[i], imp_fan_n[i]), fontsize=9, alpha=0.85)
    lims = [0, 1.05]
    ax2.plot(lims, lims, 'k--', alpha=0.5, label='Same impact')
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel('Importance for Judge Scores')
    ax2.set_ylabel('Importance for Fan Votes')
    ax2.set_title(f'Judge vs Fan Importance (Spearman r={corr:.3f})')
    ax2.legend()

    # 3. Difference bar chart: Judge-favored vs Fan-favored
    ax3 = axes[1, 0]
    diff = imp_judge_n - imp_fan_n
    colors = ['#2E86AB' if d > 0 else '#E94F37' for d in diff]
    ax3.barh(range(len(feature_cols)), diff, color=colors, alpha=0.8)
    ax3.set_yticks(range(len(feature_cols)))
    ax3.set_yticklabels(feature_cols)
    ax3.axvline(0, color='black', linewidth=0.5)
    ax3.set_xlabel('Importance Difference (Judge - Fan)')
    ax3.set_title('Judge-Favored (blue) vs Fan-Favored (red)')
    ax3.invert_yaxis()

    # 4. Summary (incl. industry dimension comparison)
    ax4 = axes[1, 1]
    ax4.axis('off')
    same_impact = abs(corr) > 0.7
    summary = f"""
    Summary: Do features impact Judges and Fans in the same way?
    
    Spearman correlation: {corr:.3f}
    {'YES - High correlation: similar impact' if same_impact else 'NO - Low correlation: different impact'}
    
    [Industry dimension grouped importance]
    Judge: {ind_judge:.4f}  Fan: {ind_fan:.4f}
    
    Top 3 for Judges: {', '.join([feature_cols[i] for i in np.argsort(imp_judge)[-3:][::-1]])}
    Top 3 for Fans:   {', '.join([feature_cols[i] for i in np.argsort(imp_fan)[-3:][::-1]])}
    """
    ax4.text(0.1, 0.9, summary, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Judge Scores vs Fan Votes: Impact Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, '11_judge_vs_fan_impact.png')
    plt.savefig(out_path, bbox_inches='tight', dpi=120)
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    run_dual_model()
