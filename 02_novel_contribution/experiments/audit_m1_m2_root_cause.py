#!/usr/bin/env python3
"""
Phase 1.1 Root-Cause Audit of M1 & M2 on Archived Pre-Revision Phase 3 Results.
Logs and prints:
  (a) Why Table II Mode I Arm C Plain CDR gave 0.1923 -> 0.2240 -> 0.1678 -> 0.1408
      while Table V full-budget Plain CDR gave 0.1786 -> 0.1396 -> 0.1264 -> 0.1258.
  (b) Selected (S, J, lambda) distributions per budget across Arms B, C, D, E,
      plus Arm A fixed baselines (J=2, J=3, lambda=1e-3).
"""

import json
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCH_CSV = os.path.join(
    BASE_DIR, "archive", "pre_major_revision_2026-12-10", "results",
    "phase3_statistical_benchmark", "phase3_results.csv"
)
OUT_JSON = os.path.join(
    BASE_DIR, "02_novel_contribution", "results",
    "phase3_statistical_benchmark", "m1_m2_root_cause_audit.json"
)


def main():
    df = pd.read_csv(ARCH_CSV)
    audit = {"total_rows": int(len(df)), "root_causes": {}, "distributions": {}}

    audit["root_causes"]["M1_plain_cap_and_subsampling"] = (
        "In run_phase3_benchmark.py (Mode I), evaluate_all_arms_at_budget was invoked with J_max=7 "
        "even for map_name='plain'. Inside get_candidate_configs, 'plain' generated candidate_S_set "
        "from all folded J=1..7 S values (e.g., {5, 6, 9, 14, 29} at B=30k). Under 80/20 validation, "
        "S=5 yields S_val=1 single validation circuit, allowing tiny S=5/6 (often with lambda=1e-6) "
        "to win selection 51.7% of the time at B=30k (343/900 at S=5, 122/900 at S=6; full S=29 chosen "
        "only 91/900 times), causing Plain RMSE to jump from 0.1923 (B=10k, S=9 only) to 0.2240 (B=30k). "
        "Mode II and Table V (run_standalone_insertion_ablation.py) passed J_max=1 for Plain, forcing "
        "uncapped S=floor(B/N)-delta_target and yielding monotone curves."
    )
    audit["root_causes"]["M2_folded_10k_to_30k_jump"] = (
        "At B=10k Mode I under min_S=5, folded maps had no admissible J>=2 config (S<=4<5) and collapsed "
        "to Plain (J=1, S=9, RMSE=0.1923). At B=30k Mode I, min_S=5 admitted J=5 (S=5, S_tr=4 < dim=6, "
        "S_val=1) and J=4 (S=6, S_tr=4 < dim=5, S_val=2). Those underdetermined / single-point-validated "
        "configs won >50% of Arm C selections at B=30k, jumping RMSE to 0.2265-0.2362 while fixed J=2 "
        "(Arm A, lambda=1e-3, S=14) achieved 0.1400-0.1512."
    )

    print("=" * 90)
    print("ROOT-CAUSE AUDIT OF M1 & M2 (PRE-REVISION PHASE 3 RESULTS)")
    print("=" * 90)
    for k, v in audit["root_causes"].items():
        print(f"\n[{k}]\n  {v}")

    for mode in ["mode_i_inclusive", "mode_ii_parity"]:
        audit["distributions"][mode] = {}
        print(f"\n=== MODE: {mode} ===")
        for arm in ["arm_A_fixed_J2", "arm_A_fixed_J3", "arm_B_val_no_refit", "arm_C_val_refit", "arm_D_cv_refit", "arm_E_oracle"]:
            audit["distributions"][mode][arm] = {}
            for method in ["plain", "geometric", "zne_cnot", "insertion_basepaper"]:
                sub = df[(df["mode"] == mode) & (df["arm"] == arm) & (df["method"] == method)]
                audit["distributions"][mode][arm][method] = {}
                for B, g in sub.groupby("budget"):
                    rmse = float(np.sqrt(np.mean(g["error"] ** 2)))
                    mae = float(np.mean(np.abs(g["error"])))
                    s_dist = {str(int(k)): int(v) for k, v in g["S"].value_counts().items()}
                    j_dist = {str(int(k)): int(v) for k, v in g["J"].value_counts().items()}
                    l_dist = {str(k): int(v) for k, v in g["lambda"].value_counts().items()}
                    audit["distributions"][mode][arm][method][str(int(B))] = {
                        "rmse": rmse, "mae": mae, "S": s_dist, "J": j_dist, "lambda": l_dist
                    }
                    if arm in ("arm_A_fixed_J2", "arm_C_val_refit", "arm_D_cv_refit", "arm_E_oracle"):
                        print(f"  {arm:<18} | {method:<19} | B={B:6d} | RMSE={rmse:.4f} | J={j_dist} | S={s_dist}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()
