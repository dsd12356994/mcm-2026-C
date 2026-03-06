# Integrated Modeling Pipeline: XGBoost + Random Forest + Mixed Effects

Dancing With The Stars judge score prediction - triple model framework.

## Project Structure

```
Q3/
├── processed_data_with_weight_副本.csv   # Main data
├── fan_vote_estimates_副本.csv           # Fan vote estimates (for judge vs fan impact analysis)
├── integrated_modeling_pipeline.py       # Integrated modeling (pro partner features)
├── judge_vs_fan_impact.py               # Judge vs Fan impact (Do they impact in the same way?)
├── region_impact_analysis.py             # Region (state_weight) impact analysis
├── run_all.py                            # Run all analyses
├── outputs/                              # 01-09, 11-12, 13 figures + CSV tables
└── README.md
```

## Windows Quick Start

### 1. Install Python
Download Python 3.8+ from [python.org](https://www.python.org/downloads/), check **Add Python to PATH**.

### 2. Setup environment

```cmd
cd your_path\Q3

REM Create venv (recommended)
python -m venv .venv
.venv\Scripts\activate

REM Install dependencies (either)
pip install pandas numpy scikit-learn xgboost statsmodels scipy matplotlib seaborn

REM Or use requirements.txt
pip install -r requirements.txt
```

### 3. Run

```cmd
python run_all.py
```

Or double-click `run.bat` (if venv is configured). Runs: integrated modeling + judge vs fan + region impact. `placement` = final season ranking (1=champion, 2=runner-up, ...). Fan vote estimates used for judge vs fan analysis.

> **Windows**: XGBoost usually works. If error, use `pip install pandas numpy scikit-learn statsmodels scipy matplotlib seaborn`; script falls back to GradientBoostingRegressor.

---

## Mac/Linux Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

> **Mac**: If XGBoost errors with `libomp.dylib`, run `brew install libomp`.

## Model Overview

- **Mixed Effects**: Statistical inference, season as group; falls back to Ridge if not convergent
- **XGBoost**: High accuracy, complex patterns
- **Random Forest**: Robust baseline, variance estimation

See `MODELING_FRAMEWORK_REVIEW.md`.
