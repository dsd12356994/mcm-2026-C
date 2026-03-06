"""
Run full analysis: integrated modeling + judge vs fan impact + region impact

Uses fan vote estimates and placement (final season ranking) from data.
No voting method comparison (Rank vs Percent). placement = final season ranking (1=champion, 2=runner-up, ...).

1. Integrated modeling pipeline (pro partner, state_weight)
2. Judge vs Fan impact (Do they impact in the same way?)
3. Region impact analysis (state_weight vs judge scores and fan votes)
"""

import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SCRIPT_DIR)


def main():
    print("\n" + "=" * 60)
    print("[1/3] Integrated modeling pipeline (pro partner, state_weight)")
    print("=" * 60)
    from integrated_modeling_pipeline import integrated_modeling_pipeline
    integrated_modeling_pipeline()

    print("\n" + "=" * 60)
    print("[2/3] Judge vs Fan impact (Do they impact in the same way?)")
    print("=" * 60)
    from judge_vs_fan_impact import run_dual_model
    run_dual_model()

    print("\n" + "=" * 60)
    print("[3/3] Region impact analysis (state_weight vs judge scores and fan votes)")
    print("=" * 60)
    from region_impact_analysis import run_region_analysis
    run_region_analysis()

    print("\n" + "=" * 60)
    print("All done! Outputs in outputs/ folder")
    print("=" * 60)


if __name__ == '__main__':
    main()
