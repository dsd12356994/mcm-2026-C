"""
Region impact analysis: state_weight vs judge scores and fan votes

Hypothesis: Higher state_weight (larger regional audience) -> more potential fan votes
            Same-region affinity -> regional viewers more likely to vote for hometown celebrities
            Hometown debut / regional affinity -> higher state_weight may yield more fan votes

state_weight: Last column in processed_data, celebrity's home state population share (e.g. CA ~0.12)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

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


def _state_weight_by_state_visuals(df: pd.DataFrame, output_dir: str, top_k: int = 15) -> pd.DataFrame:
    """
    Scheme A (no modeling): compare `state_weight` across regions/states directly.
    Outputs:
      - state_weight_by_state.csv (all states)
      - 17_state_weight_by_state.png (top-K bar chart)
      - 18_state_weight_by_state_table.png (top-K table figure)
    """
    if 'celebrity_homestate' not in df.columns:
        print("[warn] `celebrity_homestate` not found; skip state_weight-by-state visuals.")
        return pd.DataFrame()

    s = df['celebrity_homestate'].astype(str).str.strip().replace({'nan': 'Unknown', 'None': 'Unknown'})
    sw = pd.to_numeric(df.get('state_weight', 0.0), errors='coerce')
    tmp = pd.DataFrame({'state': s, 'state_weight': sw}).dropna(subset=['state_weight'])

    tab = (tmp.groupby('state', dropna=False)
              .agg(state_weight=('state_weight', 'mean'),
                   n=('state_weight', 'size'))
              .reset_index())
    tab['share'] = tab['n'] / max(1, int(tab['n'].sum()))
    tab = tab.sort_values(['state_weight', 'n'], ascending=False)

    os.makedirs(output_dir, exist_ok=True)
    tab.to_csv(os.path.join(output_dir, 'state_weight_by_state.csv'), index=False)

    # --- Bar chart (top-K) ---
    top_k = int(max(2, min(top_k, len(tab))))
    plot_df = tab.head(top_k).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(plot_df['state'], plot_df['state_weight'], color='#7B2CBF', alpha=0.85)
    ax.set_xlabel('state_weight')
    ax.set_title(f'Top {top_k} States by state_weight', fontweight='bold')
    # annotate sample size
    for i, (v, n) in enumerate(zip(plot_df['state_weight'], plot_df['n'])):
        ax.text(float(v) + 0.001, i, f"n={int(n)}", va='center', fontsize=9, alpha=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '17_state_weight_by_state.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # --- Table figure (top-K) ---
    fig2, ax2 = plt.subplots(figsize=(9, 0.55 * (top_k + 2)))
    ax2.axis('off')
    table_df = plot_df.iloc[::-1].copy()  # show highest on top in table
    table_df = table_df[['state', 'state_weight', 'n', 'share']].rename(columns={
        'state': 'State',
        'state_weight': 'state_weight',
        'n': 'n',
        'share': 'share',
    })
    table_df['state_weight'] = table_df['state_weight'].map(lambda x: f"{float(x):.4f}")
    table_df['share'] = table_df['share'].map(lambda x: f"{float(x):.3f}")
    tbl = ax2.table(
        cellText=table_df.values,
        colLabels=table_df.columns.tolist(),
        loc='center',
        cellLoc='center',
        colLoc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.35)
    ax2.set_title(f'state_weight by State (table, top-{top_k})', fontweight='bold', pad=12)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, '18_state_weight_by_state_table.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # --- Heatmap (top-K): state_weight vs n vs share (normalized) ---
    # This mirrors the "industry-only heatmap" style: multiple normalized columns for quick comparison.
    def _norm01(a):
        a = np.asarray(a, dtype=float)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        return (a - a.min()) / (a.max() - a.min() + 1e-10)

    heat_df = plot_df.copy()  # plot_df is bottom-to-top order
    mat = np.column_stack([
        _norm01(heat_df['state_weight'].values),
        _norm01(heat_df['n'].values),
        _norm01(heat_df['share'].values),
    ])

    fig3, ax3 = plt.subplots(figsize=(8, 0.5 * top_k + 2.5))
    im = ax3.imshow(mat, aspect='auto', cmap='viridis', vmin=0.0, vmax=1.0)
    ax3.set_yticks(range(len(heat_df)))
    ax3.set_yticklabels(heat_df['state'])
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(['state_weight', 'n', 'share'])
    ax3.set_title(f'state_weight comparison by State (heatmap, top-{top_k})', fontweight='bold')
    plt.colorbar(im, ax=ax3, label='Normalized value (top-K)')
    fig3.tight_layout()
    fig3.savefig(os.path.join(output_dir, '19_state_weight_by_state_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)

    print("Saved: state_weight_by_state.csv, 17_state_weight_by_state.png, 18_state_weight_by_state_table.png")
    return tab


def run_region_analysis():
    """Analyze state_weight impact on judge scores and fan votes."""
    print("=" * 60)
    print("Region Impact Analysis (state_weight)")
    print("=" * 60)

    # 1. Judge data
    df = _ensure_state_weight(_load_csv(DATA_PATH))
    week_cols = [c for c in df.columns if c.startswith('week') and c.endswith('_total_score')]
    week_scores = df[week_cols].replace(0, np.nan)
    df['avg_score'] = week_scores.mean(axis=1)
    df = df.dropna(subset=['avg_score', 'state_weight'])
    
    # Scheme A: compare state_weight across states directly (no modeling)
    _state_weight_by_state_visuals(df, OUTPUT_DIR, top_k=15)

    # 1b. Placement data (final season ranking: 1=champion, 2=runner-up, ...)
    df_place = df.dropna(subset=['placement', 'state_weight', 'ballroom_partner']).copy()
    df_place = df_place[df_place['placement'] > 0]
    sw_place = df_place['state_weight'].values
    y_place = df_place['placement'].values.astype(float)

    # 2. Fan data
    fan = _load_csv(FAN_VOTE_PATH)
    fan_agg = fan.groupby(['season', 'celebrity_name'])['fan_share'].mean().reset_index()
    fan_agg = fan_agg.rename(columns={'fan_share': 'mean_fan_share'})
    df_base = df[['celebrity_name', 'season', 'state_weight', 'avg_score']].drop_duplicates()
    df_fan = fan_agg.merge(df_base, on=['celebrity_name', 'season'], how='inner')

    sw_judge = df['state_weight'].values
    sw_fan = df_fan['state_weight'].values
    y_judge = df['avg_score'].values
    y_fan = df_fan['mean_fan_share'].values

    # 3. Correlation
    r_judge, p_judge = stats.pearsonr(sw_judge, y_judge)
    r_fan, p_fan = stats.pearsonr(sw_fan, y_fan)
    rho_judge, _ = stats.spearmanr(sw_judge, y_judge)
    rho_fan, _ = stats.spearmanr(sw_fan, y_fan)

    # 4. Simple linear regression: marginal effect of state_weight on fan_share (change per +0.01)
    slope_fan, intercept_fan = np.polyfit(sw_fan, y_fan, 1)
    slope_judge, intercept_judge = np.polyfit(sw_judge, y_judge, 1)
    delta_fan_per_001 = slope_fan * 0.01
    delta_judge_per_001 = slope_judge * 0.01

    print(f"\n[state_weight vs Judge Score]")
    print(f"  Pearson r = {r_judge:.4f}, p = {p_judge:.4f}")
    print(f"  Spearman rho = {rho_judge:.4f}")
    print(f"  Regression: state_weight +0.01 -> avg_score change ~{delta_judge_per_001:+.4f}")
    print(f"\n[state_weight vs Fan Share mean_fan_share]")
    print(f"  Pearson r = {r_fan:.4f}, p = {p_fan:.4f}")
    print(f"  Spearman rho = {rho_fan:.4f}")
    print(f"  Regression: state_weight +0.01 -> mean_fan_share change ~{delta_fan_per_001:+.4f}")

    # 3b. Placement: correlation and regression (placement = final ranking, higher = worse)
    if len(sw_place) > 2:
        r_place, p_place = stats.pearsonr(sw_place, y_place)
        rho_place, _ = stats.spearmanr(sw_place, y_place)
        slope_place, _ = np.polyfit(sw_place, y_place, 1)
        delta_place_per_001 = slope_place * 0.01
        print(f"\n[state_weight vs Placement (final ranking)]")
        print(f"  Pearson r = {r_place:.4f}, p = {p_place:.4f}")
        print(f"  Spearman rho = {rho_place:.4f}")
        print(f"  Regression: state_weight +0.01 -> placement change ~{delta_place_per_001:+.4f} (higher=worse)")
    else:
        r_place, p_place, rho_place, delta_place_per_001 = 0.0, 1.0, 0.0, 0.0

    # 5. state_weight feature importance in RF models
    def add_partner_feature(df, target_col):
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

    df_judge = df.dropna(subset=['avg_score', 'state_weight', 'ballroom_partner']).copy()
    df_judge = add_partner_feature(df_judge, 'avg_score')
    feature_cols = ['age_normalized', 'season', 'state_weight', 'partner_mean'] + \
                   [c for c in df_judge.columns if c.startswith('industry_')]
    feature_cols = [c for c in feature_cols if c in df_judge.columns]

    X_judge = df_judge[feature_cols].fillna(df_judge[feature_cols].median())
    y_judge = df_judge['avg_score'].values
    rf_judge = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_judge.fit(X_judge, y_judge)

    df_src = _ensure_state_weight(_load_csv(DATA_PATH))
    industry_cols = [c for c in df_src.columns if c.startswith('industry_')]
    df_base = df_src[['celebrity_name', 'season', 'ballroom_partner', 'age_normalized', 'state_weight'] + industry_cols] \
        .drop_duplicates(['celebrity_name', 'season'])

    fan_agg = _load_csv(FAN_VOTE_PATH).groupby(['season', 'celebrity_name'])['fan_share'].mean().reset_index()
    fan_agg = fan_agg.rename(columns={'fan_share': 'mean_fan_share'})
    df_fan = fan_agg.merge(df_base, on=['celebrity_name', 'season'], how='inner')
    df_fan = add_partner_feature(df_fan, 'mean_fan_share')
    X_fan = df_fan[feature_cols].fillna(df_fan[feature_cols].median())
    y_fan = df_fan['mean_fan_share'].values
    rf_fan = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
    rf_fan.fit(X_fan, y_fan)

    idx_sw = feature_cols.index('state_weight') if 'state_weight' in feature_cols else -1
    imp_judge_sw = rf_judge.feature_importances_[idx_sw] if idx_sw >= 0 else 0
    imp_fan_sw = rf_fan.feature_importances_[idx_sw] if idx_sw >= 0 else 0

    # 5b. Placement RF model (predict placement from same features)
    if len(df_place) > 20:
        df_place = add_partner_feature(df_place.copy(), 'placement')
        X_place = df_place[feature_cols].fillna(df_place[feature_cols].median()) if all(c in df_place.columns for c in feature_cols) else None
        if X_place is not None and len(X_place) == len(df_place):
            y_place_rf = df_place['placement'].values.astype(float)
            rf_place = RandomForestRegressor(n_estimators=150, max_features='sqrt', random_state=RANDOM_STATE)
            rf_place.fit(X_place, y_place_rf)
            imp_place_sw = rf_place.feature_importances_[idx_sw] if idx_sw >= 0 else 0
        else:
            imp_place_sw = 0.0
    else:
        imp_place_sw = 0.0

    print(f"\n[state_weight feature importance]")
    print(f"  Judge model:   {imp_judge_sw:.4f}")
    print(f"  Fan model:     {imp_fan_sw:.4f}")
    print(f"  Placement model: {imp_place_sw:.4f}")
    fan_vs_judge = "Fan model > Judge model" if imp_fan_sw > imp_judge_sw else "Judge model >= Fan model"
    print(f"  Conclusion: state_weight in {fan_vs_judge}" + (", supports region-more-important-for-fan-votes" if imp_fan_sw > imp_judge_sw * 1.1 else ", similar importance in both"))
    print(f"\n[Placement vs Judge/Fan] Region impact on placement (real ranking): r={r_place:.4f}, p={p_place:.4f}, RF imp={imp_place_sw:.4f}")

    # 5c. Save comparison table
    comp = pd.DataFrame({
        'outcome': ['Judge Score', 'Fan Share', 'Placement'],
        'Pearson_r': [r_judge, r_fan, r_place],
        'p_value': [p_judge, p_fan, p_place],
        'RF_importance': [imp_judge_sw, imp_fan_sw, imp_place_sw],
    })
    comp.to_csv(os.path.join(OUTPUT_DIR, 'region_impact_comparison.csv'), index=False)
    print(f"  Saved: region_impact_comparison.csv")

    # 6. Visualization
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # state_weight vs Judge Score
    ax1 = axes[0, 0]
    ax1.scatter(sw_judge, y_judge, alpha=0.5, c='#2E86AB', s=40)
    z = np.polyfit(sw_judge, y_judge, 1)
    x_line = np.linspace(sw_judge.min(), sw_judge.max(), 100)
    ax1.plot(x_line, np.poly1d(z)(x_line), 'r--', lw=2, label=f'r={r_judge:.3f}, p={p_judge:.3f}')
    ax1.set_xlabel('state_weight (region audience base)')
    ax1.set_ylabel('Average Judge Score')
    ax1.set_title('Region vs Judge Score')
    ax1.legend()

    # state_weight vs Fan Share
    ax2 = axes[0, 1]
    ax2.scatter(sw_fan, y_fan, alpha=0.5, c='#E94F37', s=40)
    z = np.polyfit(sw_fan, y_fan, 1)
    x_line = np.linspace(sw_fan.min(), sw_fan.max(), 100)
    ax2.plot(x_line, np.poly1d(z)(x_line), 'b--', lw=2, label=f'r={r_fan:.3f}, p={p_fan:.3f}')
    ax2.set_xlabel('state_weight (region audience base)')
    ax2.set_ylabel('Mean Fan Share')
    ax2.set_title('Region vs Fan Vote')
    ax2.legend()

    # state_weight vs Placement (final ranking)
    ax2b = axes[0, 2]
    if len(sw_place) > 2:
        ax2b.scatter(sw_place, y_place, alpha=0.5, c='#44AF69', s=40)
        z = np.polyfit(sw_place, y_place, 1)
        x_line = np.linspace(sw_place.min(), sw_place.max(), 100)
        ax2b.plot(x_line, np.poly1d(z)(x_line), 'b--', lw=2, label=f'r={r_place:.3f}, p={p_place:.3f}')
    ax2b.set_xlabel('state_weight (region audience base)')
    ax2b.set_ylabel('Placement (1=champion, higher=worse)')
    ax2b.set_title('Region vs Placement (real ranking)')
    ax2b.legend()

    # Correlation summary (incl. Placement)
    ax3 = axes[1, 0]
    metrics = ['Judge r', 'Judge p', 'Fan r', 'Fan p', 'Place r', 'Place p']
    vals = [r_judge, p_judge, r_fan, p_fan, r_place, p_place]
    colors = ['#2E86AB']*2 + ['#E94F37']*2 + ['#44AF69']*2
    ax3.bar(metrics, vals, color=colors, alpha=0.8)
    ax3.axhline(0.05, color='gray', linestyle='--', alpha=0.5, label='p=0.05')
    ax3.set_ylabel('Value')
    ax3.set_title('Region Impact: Correlation')
    ax3.tick_params(axis='x', rotation=45)

    # RF importance comparison
    ax3b = axes[1, 1]
    metrics_imp = ['Judge imp', 'Fan imp', 'Place imp']
    vals_imp = [imp_judge_sw, imp_fan_sw, imp_place_sw]
    colors_imp = ['#2E86AB', '#E94F37', '#44AF69']
    ax3b.bar(metrics_imp, vals_imp, color=colors_imp, alpha=0.8)
    ax3b.set_ylabel('RF Feature Importance')
    ax3b.set_title('Region Impact: RF Importance')
    ax3b.tick_params(axis='x', rotation=45)

    # Conclusion
    ax4 = axes[1, 2]
    ax4.axis('off')
    sig_judge = "Yes" if p_judge < 0.05 else "No"
    sig_fan = "Yes" if p_fan < 0.05 else "No"
    sig_place = "Yes" if p_place < 0.05 else "No"
    txt = f"""
    Region (state_weight) Impact Analysis
    Hypothesis: Higher state_weight (larger regional audience)
    -> more potential fan votes from hometown / same-region affinity

    Correlation:
    - Judge Score: r={r_judge:.3f}, p={p_judge:.3f} (sig: {sig_judge})
    - Fan Share:   r={r_fan:.3f}, p={p_fan:.3f} (sig: {sig_fan})
    - Placement:   r={r_place:.3f}, p={p_place:.3f} (sig: {sig_place})

    Regression (state_weight +0.01):
    - avg_score: {delta_judge_per_001:+.4f}
    - mean_fan_share: {delta_fan_per_001:+.4f}
    - placement: {delta_place_per_001:+.4f} (higher=worse)

    RF importance:
    - Judge: {imp_judge_sw:.4f}  Fan: {imp_fan_sw:.4f}  Placement: {imp_place_sw:.4f}

    Conclusion:
    - Judge: {"significant" if p_judge < 0.05 else "not significant"}
    - Fan: {"significant" if p_fan < 0.05 else "not significant"}
    - Placement: {"significant" if p_place < 0.05 else "not significant"}
    - Compare region impact across Judge vs Fan vs Placement
    """
    ax4.text(0.1, 0.9, txt, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Region (state_weight) Impact: Judge Scores vs Fan Votes', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, '12_region_impact.png')
    plt.savefig(out_path, bbox_inches='tight', dpi=120)
    plt.close()
    print(f"\nSaved: {out_path}")

    return {'r_judge': r_judge, 'p_judge': p_judge, 'r_fan': r_fan, 'p_fan': p_fan,
            'imp_judge': imp_judge_sw, 'imp_fan': imp_fan_sw}


if __name__ == '__main__':
    run_region_analysis()
