## Q4 Outline — Propose a new weekly scoring system (DWTS)

### 4.1 Goal & Design Principles
- **Goal**: Propose a new weekly combination system using judges' scores and fan votes that is more **fair** and/or more **exciting**.
- **Key constraints**: Must operate **weekly**; compatible with variable numbers of contestants and variable elimination counts.
- **Design principles**:
  - **Fairness**: reduce “one-dimensional” outcomes (pure popularity or pure technicality).
  - **Transparency**: simple enough to explain on live TV.
  - **Suspense**: keep close races near the elimination boundary.
  - **Compatibility**: optionally compatible with Season-28 style bottom-two + judges’ pick.

### 4.2 Notation & Weekly Normalization
- Define the set of remaining couples in season \(s\), week \(w\): \(\mathcal{I}_{s,w}\).
- Convert raw judges points and fan votes into comparable **weekly shares**:
  - \(j_{i,w}\) = judges share in week \(w\)
  - \(v_{i,w}\) = fan-vote share in week \(w\) (estimated from Q1)
- Note: \(\sum_i j_{i,w} = \sum_i v_{i,w} = 1\) within each week.

### 4.3 Proposed Systems (three-mode design: Fair-first / Exciting-first / Recommended compromise)

#### 4.3.1 Scheme A (Fair-first)
- **Score**: nonlinear synergy (geometric mean) + strong imbalance penalty.
- **Elimination**: bottom-two by score, then judges eliminate the technically weaker of the two (judges’ share lower).
- **Intuition**: protects technical quality; discourages “low-tech but high-popularity” winners.

#### 4.3.2 Scheme B (Exciting-first)
- **Score**: fan-heavy linear score + “momentum” bonus for week-to-week fan share growth.
- **Elimination**: eliminate bottom \(k\) directly by score (no judges’ final pick).
- **Intuition**: maximizes audience impact and engagement; encourages campaigning and week-to-week suspense.

#### 4.3.3 Scheme C (Recommended compromise)
- **Score**: entropy-adaptive weight \(\alpha_w\) (information-based) + nonlinear synergy + mild imbalance penalty.
- **Elimination**: bottom-two + judges’ pick (same structure as A) to keep drama in the boundary region.
- **Intuition**: tunable balance between fairness and excitement without overcomplicating the rule.

### 4.4 Implementation Details
- Parameter table (default values and recommended ranges):
  - Scheme A: \(\alpha=0.6,\ \lambda=3.0\)
  - Scheme B: \(\eta=0.15\) (plus fixed 0.35/0.65 split)
  - Scheme C: \(\lambda=1.0\), \(\alpha_w\) computed by entropy and clipped to \([0.35,0.65]\)
- Multiple eliminations: use the observed weekly elimination count \(k_{s,w}\); if \(k>1\), repeat the elimination rule.

### 4.5 Validation Metrics (what we report)
- **Accuracy (consistency with observed eliminations)**:
  - Exact match rate per week
  - Elimination recall per week
- **Fairness proxies**:
  - Upset rate: probability of eliminating a couple in the top half by judges
  - Mean judges percentile of eliminated couples
- **Excitement proxy**:
  - Margin at the cutoff: score gap between the last eliminated and first safe couple (smaller = closer race)
- **Robustness**:
  - Season-stratified bootstrap 95% confidence intervals for metrics

### 4.6 Results & Discussion (what to include)
- Overall comparison plot (point estimates)
- 95% CI plot (season-stratified bootstrap)
- Heatmap: exact-match rate by season (stability across seasons)
- Case checks for controversy seasons (e.g., S2 and S27 finalist ordering in the final week)

### 4.7 Recommendation to Producers
- If **competition credibility** is the priority: prefer Scheme A (or Scheme C).
- If **engagement/virality** is the priority: prefer Scheme B.
- Default recommendation: Scheme C (balanced, tunable, and compatible with bottom-two + judges’ pick).

