# MCM C 2026: DWTS Modeling Project

This repository contains our work for a mathematical modeling project based on **Dancing with the Stars (DWTS)**. The project studies how judges' scores, estimated audience votes, and different elimination rules affect weekly outcomes and final rankings.

The workspace is organized by question, with each folder corresponding to one major part of the analysis. Together, these modules form a pipeline from **fan-vote estimation**, to **rule comparison**, to **predictive modeling**, and finally to **new scoring-system design**.

## Project Overview

The main goals of this project are:

- estimate hidden audience voting behavior from observed weekly scores and elimination results;
- compare rank-based and percentage-based aggregation rules;
- analyze how judges and fans affect outcomes differently;
- propose improved weekly scoring systems that balance fairness and excitement.

The repository includes code, paper drafts, outlines, figures, intermediate outputs, and compiled report files.

## Repository Structure

```text
.
├── Q1/          Fan vote estimation from judge scores and eliminations
├── Q2/          Rule comparison, judge-save analysis, and paper build files
├── Q3/          Predictive modeling of judge/fan influence
├── Q4/          Design and backtesting of new weekly scoring schemes
└── 2626853.pdf  Compiled paper/report output
```

## What Each Part Does

### Q1: Fan Vote Estimation

`Q1` focuses on reconstructing weekly audience vote shares from observed data.

Key ideas:

- infer `fan_share` from judges' scores and weekly elimination constraints;
- evaluate estimation quality using consistency and certainty indicators;
- generate reports and charts for the inferred voting patterns.

Representative files:

- `Q1/fan_vote_model.py`
- `Q1/generate_report.py`
- `Q1/generate_charts.py`
- `Q1/README.md`

### Q2: Rule Comparison and Paper Materials

`Q2` is the core comparative analysis module. It studies how different DWTS decision rules change eliminations and champions.

Main topics:

- percentage-based vs. rank-based aggregation;
- controversy-case analysis under judge-fan disagreement;
- judge-save mechanism evaluation;
- multi-criteria ranking of alternative rule variants;
- LaTeX paper generation and export.

Representative files:

- `Q2/regenerated_models/dwts_method_comparison.py`
- `Q2/regenerated_models/evaluate_methods_mcdm.py`
- `Q2/regenerated_models/plot_method_compare.py`
- `Q2/DWTS_paper.tex`
- `Q2/build_paper.ps1`

### Q3: Predictive and Explanatory Modeling

`Q3` analyzes the relative impact of judges and fans using integrated predictive models.

Main topics:

- judge-score prediction and explanatory modeling;
- judge-vs-fan influence comparison;
- region or background feature impact analysis;
- integrated pipelines combining multiple modeling approaches.

Representative files:

- `Q3/integrated_modeling_pipeline.py`
- `Q3/judge_vs_fan_impact.py`
- `Q3/region_impact_analysis.py`
- `Q3/run_all.py`

### Q4: New Scoring-System Design

`Q4` proposes and tests new weekly scoring systems for DWTS-style competitions.

Main topics:

- fairness-first scoring design;
- excitement-first scoring design;
- a compromise scheme balancing transparency, suspense, and credibility;
- backtesting proposed schemes against historical data.

Representative files:

- `Q4/q4_score_schemes_backtest.py`
- `Q4/Q4_Outline.md`
- `Q4/Scheme_A_FairFirst.md`
- `Q4/Scheme_B_ExcitingFirst.md`
- `Q4/Scheme_C_Compromise.md`

## Quick Start

Because each question folder is relatively self-contained, it is usually easiest to enter the corresponding subdirectory and run the scripts there.

Typical Python setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
```

Then install the dependencies needed by the specific module you want to run.

Examples:

```bash
cd Q1
python fan_vote_model.py
```

```bash
cd Q3
python run_all.py
```

For the paper in `Q2`, the core analysis is driven by:

```bash
cd Q2
python -m regenerated_models.dwts_method_comparison --mode weekly
python -m regenerated_models.evaluate_methods_mcdm
python -m regenerated_models.plot_method_compare
```

The LaTeX paper source is `Q2/DWTS_paper.tex`. A PowerShell build script is also provided in `Q2/build_paper.ps1`.

## Outputs

This repository contains both source code and generated artifacts, such as:

- CSV result tables;
- figures and plots;
- LaTeX manuscript files;
- compiled PDF output.

Many outputs in `Q2` are already regenerated and stored under folders such as `outputs_regenerated`.

## Notes

- Some subfolders contain local environments or tool caches created during experimentation.
- The project mixes research code, manuscript files, and generated outputs in one workspace.
- Individual question folders may contain their own more detailed `README` files.

## Suggested Citation / Description

If you want a short GitHub repository description, you can use:

> Mathematical modeling project on DWTS: fan-vote estimation, rule comparison, judge-vs-fan analysis, and scoring-system design.

## Acknowledgment

This repository was prepared as part of a mathematical modeling competition/research-style project centered on DWTS competition mechanics and decision rules.
