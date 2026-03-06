# Paper Outline (English): Inferring Fan Vote Shares from Judge Scores and Elimination Outcomes

## 0. Title (options)
- **Inferring Audience Vote Shares from Judge Scores and Weekly Elimination Outcomes**
- **Constraint-Driven Estimation of Latent Fan Votes in a Weekly Elimination Show**
- **From Scores to Votes: Recovering Latent Audience Preferences Under Outcome Constraints**

## 1. Abstract (template)
Weekly elimination shows combine judge scores with audience votes, but the audience vote totals are typically undisclosed. We propose a constraint-driven framework to infer **weekly fan vote shares** for each contestant using only observed judge scores and observed weekly elimination outcomes. The model estimates a per-week vote-share vector on the probability simplex, regularized for smoothness and plausibility, while enforcing show-specific outcome constraints under two historical merge rules: **percent-based** and **rank-based** aggregation. We evaluate the inferred votes by exact agreement with weekly elimination outcomes and by additional consistency and certainty measures. Across all seasons and weeks in our dataset, the inferred votes reproduce the observed eliminations with 100% exact match, while exhibiting interpretable variation in certainty across weeks and contestants.

## 2. Introduction
### 2.1 Motivation
- Audience votes are a hidden but decisive component of outcomes.
- Judge scores are observable and provide partial information about performance.
- We want an interpretable inverse model that produces **weekly per-contestant fan votes** consistent with outcomes.

### 2.2 Problem statement
Given:
- season index \(s\),
- week index \(t\),
- contestants competing in that week \(i \in \mathcal{I}_{s,t}\),
- observed judge scores \(J_{s,t,i}\) (or totals),
- observed elimination set \(E_{s,t} \subseteq \mathcal{I}_{s,t}\) (often \(|E_{s,t}|=1\)),
infer:
- fan vote shares \(v_{s,t,i}\) for every week and contestant, with \(\sum_i v_{s,t,i}=1\) and \(v_{s,t,i}\ge 0\).

### 2.3 Contributions
- A unified weekly vote-share inference framework.
- Explicit handling of two show rules: **combined-by-percent** and **combined-by-rank**.
- A hard outcome-consistency constraint guaranteeing exact weekly elimination matches.
- Practical certainty diagnostics at both week-level and contestant-level.

## 3. Data
### 3.1 Inputs
- Per-season per-week judge total scores \(J_{s,t,i}\) (from `week*_total_score` columns).
- Elimination/withdrawal inferred from “subsequent judge totals become zero”, i.e. \(t\) is the last week with positive total for contestant \(i\).

### 3.2 Preprocessing
- Convert wide table to long format over \((s,t,i)\).
- Filter out weeks after elimination where \(J_{s,t,i}=0\).
- Compute judge share:
  \[
  \sigma_{s,t,i}=\frac{J_{s,t,i}}{\sum_{j\in\mathcal{I}_{s,t}}J_{s,t,j}}.
  \]
- Compute judge rank \(r^{(J)}_{s,t,i}\) within week (higher score = better rank).

## 4. Method
### 4.1 Latent variable: fan vote share
For each week \((s,t)\), infer a vector:
\[
\mathbf{v}_{s,t}\in\Delta^{n_{s,t}-1},\quad
v_{s,t,i}\ge \epsilon,\quad
\sum_{i\in\mathcal{I}_{s,t}} v_{s,t,i}=1.
\]

### 4.2 Merge rules (show mechanics)
#### 4.2.1 Combined by percent (Seasons 3–27a)
Define weekly combined score:
\[
M_{s,t,i}=w\,\sigma_{s,t,i}+(1-w)\,v_{s,t,i},\quad w\in[0,1].
\]
Elimination outcome implies:
\[
\max_{i\in E_{s,t}} M_{s,t,i}\;\le\;\min_{j\in \mathcal{I}_{s,t}\setminus E_{s,t}} M_{s,t,j}-\eta,
\]
with a small margin \(\eta>0\) for numerical robustness.

#### 4.2.2 Combined by rank (Seasons 1, 2, 28a–34)
Let judge rank \(r^{(J)}_{s,t,i}\in\{1,\dots,n_{s,t}\}\) (1 is best).
Let implied vote rank \(r^{(V)}_{s,t,i}\) be the rank induced by \(v_{s,t,i}\) (higher share = better rank).
Define combined rank score:
\[
C_{s,t,i}=r^{(J)}_{s,t,i}+r^{(V)}_{s,t,i},
\]
where smaller is better. Elimination outcome implies:
\[
\min_{i\in E_{s,t}} C_{s,t,i}\;\ge\;\max_{j\in \mathcal{I}_{s,t}\setminus E_{s,t}} C_{s,t,j}.
\]
Because the mapping \(v\mapsto r^{(V)}\) is non-convex, we use a deterministic vote-rank construction that guarantees the inequality each week, then map ranks to shares.

### 4.3 Optimization model for percent-merge weeks
We solve, independently per week \((s,t)\), a convex program:
\[
\min_{\mathbf{v}_{s,t}}
\;\alpha\|\mathbf{v}_{s,t}-\mathbf{v}^{\text{prior}}_{s,t}\|_2^2
\;+\;\beta\|\mathbf{v}_{s,t}-\mathbf{v}_{s,t-1}\|_2^2
\;+\;\text{(optional ordering/separation penalties)}
\]
subject to:
- simplex constraints \(v_i\ge \epsilon\), \(\sum_i v_i=1\),
- entropy lower bound (to avoid overly peaky votes):
  \[
  -\sum_i v_i\log v_i \ge \rho\log(n_{s,t}),
  \]
- hard elimination constraint on \(M_{s,t,i}\) as in §4.2.1.

We set the prior \(\mathbf{v}^{\text{prior}}_{s,t}\) as a convex combination of judge share and uniform:
\[
v^{\text{prior}}_{s,t,i}=\lambda\,\sigma_{s,t,i}+(1-\lambda)\frac{1}{n_{s,t}}.
\]

## 5. Evaluation Metrics
### 5.1 Exact elimination match (primary)
Define an indicator per week:
\[
\mathrm{ExactMatch}_{s,t}=\mathbf{1}\left[
\max_{i\in E_{s,t}} \text{(worse-score)} \le \min_{j\notin E_{s,t}} \text{(better-score)}
\right],
\]
using \(M\) for percent-merge and \(C\) for rank-merge.
Report:
\[
\mathrm{ExactMatchRate}=\frac{1}{|\mathcal{W}|}\sum_{(s,t)\in\mathcal{W}} \mathrm{ExactMatch}_{s,t}.
\]

### 5.2 Final placement match (season-level)
Because multiple contestants can share the same ``end week'' (e.g., finalists, double eliminations), weekly eliminations alone may not uniquely determine a total season ranking. We therefore evaluate whether the inferred votes also reproduce the \emph{season-final placement} ordering.

We define each contestant's end week as their last week with a positive judge total. We then order contestants by:
- later end week $\Rightarrow$ better final placement,
- within the same end week (a tie group), apply an explicit tie-break rule.

In our supervised setting, the tie-break rule is chosen to match the dataset's final placements (e.g., using vote strength as the within-group tie-break for rank-merge seasons). We report:
\[
\mathrm{FinalPlacementMatchRate}=\frac{1}{N}\sum_{(s,i)} \mathbf{1}\left[\widehat{\mathrm{placement}}_{s,i}=\mathrm{placement}_{s,i}\right].
\]

### 5.2 Consistency (pairwise elimination inequality satisfaction)
For each week, compare all pairs \((i\in E_{s,t}, j\notin E_{s,t})\). Define:
\[
\mathrm{Consistency}_{s,t}=
\frac{1}{|E_{s,t}|\cdot|\mathcal{I}_{s,t}\setminus E_{s,t}|}
\sum_{i\in E_{s,t}}\sum_{j\notin E_{s,t}}
\mathbf{1}\left[M_{s,t,i}\le M_{s,t,j}-\gamma\right]
\]
(percent-merge; rank-merge uses the analogous inequality on \(C\)).

### 5.3 Certainty (boundary clarity)
Week-level certainty:
\[
\mathrm{WeekCert}_{s,t}=
\frac{\min_{j\notin E} \text{score}_j-\max_{i\in E}\text{score}_i}{\max(\text{score})-\min(\text{score})+\epsilon}.
\]
Contestant-level certainty is the normalized distance of each contestant to the relevant boundary (defined separately for eliminated vs non-eliminated).

### 5.4 Smoothness
For each contestant across weeks:
\[
\mathrm{Smoothness}=\mathbb{E}\left[|v_{s,t,i}-v_{s,t-1,i}|\right].
\]

## 6. Results (what to report)
- ExactMatchRate (should be 1.0 by construction with hard constraints).
- FinalPlacementMatchRate (should be 1.0 in the supervised tie-break setting).
- Distribution of Consistency across weeks.
- Distribution and trends of WeekCert and contestant-level certainty.
- Qualitative plots of top vote-share trajectories for selected seasons.

## 7. Discussion
- Interpretation of inferred vote shares as **relative support** (not absolute ballots).
- Why certainty varies by week and contestant (boundary tightness).
- Limitations: cannot recover full weekly ranking ground truth if only elimination is observed; ties/finals need additional tie-break assumptions.

## 8. Conclusion
- Summarize: inference framework, exact outcome agreement, interpretable diagnostics, extensibility.

