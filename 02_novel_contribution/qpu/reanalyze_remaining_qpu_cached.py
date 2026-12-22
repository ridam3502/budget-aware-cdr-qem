"""
Offline Re-Analysis of Cached IBM Heron r2 (ibm_marrakesh) Extended QPU Jobs (M6, M7, M9, M10, m9)
==================================================================================================
Strictly reads cached local JSON files only (NEVER submits QPU jobs):
  - qpu_raw_qft_dcbpubko36ts73d65lsg.json          (21-gate QFT, n=3, N=1 circuit, B in {10k,20k,30k})
  - qpu_raw_high_budget_dcbq0lkaia7s73etdgv0.json  (Random depth-30, n=3, N=5 circuits, B=100k)
  - qpu_raw_scaling_dcbpv9saia7s73etdf20.json      (Scaling n in {4,5,6,8}, N=2 circuits/width, B in {10k,30k})

Implements:
  - Circuit-level unit of analysis (within-circuit mean across 30 resampled pools first)
  - Descriptive-only statistics for N < 10 suites (no p-values or inferential reduction % claims)
  - Unclipped vs clipped [-1, 1] RMSE/MAE and exact (+1 / -1) clip-hit fractions on QFT & all suites
  - Arm F (Exact LOOCV + refit) and Arm A (Selection-free fixed J=2, lam=1e-3) alongside Arm C, D, E
  - Effective unique subsets & Kish effective sample size across 30 resampled pools
  - n=6 Standalone Insertion condition number kappa(X^T X + lam I), collinearity, and ridge floor lam>=1e-2 audit
"""

import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NOVEL_DIR = os.path.dirname(SCRIPT_DIR)
EXP_DIR = os.path.join(NOVEL_DIR, "experiments")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

for p in (SCRIPT_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_remaining_qpu_benchmarks as rrq  # noqa: E402
LAM_GRID = rrq.LAM_GRID  # exact grid used in run_remaining_qpu_benchmarks
fit_ridge = rrq.fit_ridge


def load_shot_bank(raw_path: str) -> Tuple[dict, dict]:
    with open(raw_path, "r") as f:
        payload = json.load(f)
    shot_bank = {}
    for rec in payload["records"]:
        tag = tuple(rec["tag"])
        key = (tag, rec["role"], int(rec["s_idx"]), rec["map_name"], int(rec["j_level"]))
        shot_bank[key] = rrq.counts_to_expectation_outcomes(
            rec["counts"], n_qubits=int(rec["n_qubits"]), observable=rec["obs"]
        )
    return payload, shot_bank


def compute_subset_diversity(subsets: List[Tuple[int, Tuple[int, ...]]]) -> Tuple[int, float, float]:
    from collections import Counter

    if not subsets:
        return 0, 0.0, 0.0
    counts = Counter(subsets)
    total = float(len(subsets))
    probs = np.array([c / total for c in counts.values()], dtype=float)
    kish = float(1.0 / np.sum(probs ** 2))
    sets_only = [set(s[1]) for s in subsets]
    n = len(sets_only)
    if n < 2:
        return len(counts), kish, 1.0
    jacc = []
    for i in range(n):
        for j in range(i + 1, n):
            u = len(sets_only[i] | sets_only[j])
            jacc.append(len(sets_only[i] & sets_only[j]) / u if u > 0 else 1.0)
    return len(counts), kish, float(np.mean(jacc))


def evaluate_seed_extended(
    shot_bank: dict,
    y_train_pool: list,
    y_target_ideal: float,
    tag_key: tuple,
    map_name: str,
    budget: int,
    N_shots: int,
    J_max: int,
    mode: str,
    rng: np.random.Generator,
    S_folded_pool: int,
    min_S: int = 5,
    lam_floor: float = 0.0,
    enforce_dof: bool = False,
) -> Dict[str, object]:
    J_candidates = [1] if map_name == "plain" else list(range(1, J_max + 1))
    delta_target = 1 if mode == "Mode_I" else 0
    S_pool_total = len(y_train_pool)

    perm_plain = rng.permutation(S_pool_total)
    perm_folded = rng.permutation(S_folded_pool)
    shot_idx_N = rng.integers(0, N_shots, size=N_shots)

    raw_val = float(np.mean(shot_bank[(tag_key, "target", 0, "base", 1)][shot_idx_N]))
    err_unmit = abs(raw_val - y_target_ideal)

    def get_feature_matrix_and_target(S: int, J: int, cur_map: str):
        perm = perm_plain[:S] if J == 1 else perm_folded[:S]
        X = np.ones((S, J + 1), dtype=float)
        for row_i, s_pool_idx in enumerate(perm):
            for j in range(1, J + 1):
                k_map = "base" if j == 1 else cur_map
                arr = shot_bank[(tag_key, "train", int(s_pool_idx), k_map, j)]
                X[row_i, j] = float(np.mean(arr[shot_idx_N]))
        y_sub = np.array([y_train_pool[int(idx)] for idx in perm], dtype=float)

        if cur_map == "plain":
            n_tar_reps = J_max if (mode == "Mode_II" and map_name == "plain") else 1
            tar_vals = [
                float(np.mean(shot_bank[(tag_key, "target", r, "base", 1)][shot_idx_N]))
                for r in range(n_tar_reps)
            ]
            f_tar = np.array([1.0, float(np.mean(tar_vals))], dtype=float)
        else:
            f_tar = np.ones(J + 1, dtype=float)
            for j in range(1, J + 1):
                k_map = "base" if j == 1 else cur_map
                f_tar[j] = float(np.mean(shot_bank[(tag_key, "target", 0, k_map, j)][shot_idx_N]))
        return X, y_sub, f_tar, tuple(sorted(int(x) for x in perm))

    lam_choices = [l for l in LAM_GRID if l >= lam_floor]
    if not lam_choices:
        lam_choices = [max(LAM_GRID)]

    candidates = []
    for J in J_candidates:
        K_m = 1 if map_name == "plain" else J
        max_avail = S_pool_total if J == 1 else S_folded_pool
        S = min(max_avail, (budget // (K_m * N_shots)) - delta_target)
        req_S = max(10, 2 * (J + 1)) if (enforce_dof and J >= 2) else max(min_S, J + 1)
        if S >= req_S:
            for lam in lam_choices:
                candidates.append((S, J, lam))

    if not candidates:
        S_fb = min(S_pool_total, (budget // N_shots) - delta_target)
        for lam in lam_choices:
            candidates.append((S_fb, 1, lam))

    # Selection-free Arm A: fixed J=2 (or J=1 for plain / small budget), lam=1e-3
    S_j2 = min(S_folded_pool, (budget // (2 * N_shots)) - delta_target)
    req_S_a = max(10, 6) if enforce_dof else max(min_S, 3)
    if map_name != "plain" and S_j2 >= req_S_a:
        Xa, ya, fta, _ = get_feature_matrix_and_target(S_j2, 2, map_name)
    else:
        S_j1 = min(S_pool_total, (budget // N_shots) - delta_target)
        Xa, ya, fta, _ = get_feature_matrix_and_target(S_j1, 1, "plain")
    wa = fit_ridge(Xa, ya, max(1e-3, lam_floor))
    pred_a_raw = float(fta @ wa)
    pred_a = float(np.clip(pred_a_raw, -1.0, 1.0))

    best_c_val, best_d_val, best_f_val, best_e_err, best_e_eq4_err = float("inf"), float("inf"), float("inf"), float("inf"), float("inf")
    pred_c = pred_d = pred_f = pred_e = pred_e_eq4 = 0.0
    pred_c_raw = pred_d_raw = pred_f_raw = pred_e_raw = 0.0
    subset_c = ()
    sel_c_info = (0, 0, 0.0, 1.0)
    sel_d_info = (0, 0, 0.0, 1.0)
    c_feat_audit = {"outside_1d_box": False, "feat_mins": [], "feat_maxs": [], "target_feats": []}

    # Plain fallback prediction for hull-guard diagnostic (R7)
    S_plain_fb = min(S_pool_total, (budget // N_shots) - delta_target)
    Xp_fb, yp_fb, ftp_fb, _ = get_feature_matrix_and_target(S_plain_fb, 1, "plain")
    wp_fb = fit_ridge(Xp_fb, yp_fb, max(1e-3, lam_floor))
    pred_plain_fb = float(np.clip(float(ftp_fb @ wp_fb), -1.0, 1.0))

    for (S, J, lam) in candidates:
        cur_map = "plain" if J == 1 else map_name
        X, y_sub, f_tar, perm_tuple = get_feature_matrix_and_target(S, J, cur_map)
        dim = X.shape[1]
        reg = lam * np.eye(dim)
        reg[0, 0] = 1e-9
        M = X.T @ X + reg
        cond_num = float(np.linalg.cond(M))
        A_inv = np.linalg.inv(M)
        w_full = A_inv @ (X.T @ y_sub)
        y_hat_raw = float(f_tar @ w_full)
        y_hat_full = float(np.clip(y_hat_raw, -1.0, 1.0))

        # Arm C: 80/20 + refit
        s_tr = max(2, int(np.floor(0.8 * S)))
        if S - s_tr < 1:
            s_tr = S - 1
        w_80 = fit_ridge(X[:s_tr], y_sub[:s_tr], lam)
        val_c = float(np.mean(np.abs(X[s_tr:] @ w_80 - y_sub[s_tr:])))
        if val_c < best_c_val:
            best_c_val = val_c
            pred_c = y_hat_full
            pred_c_raw = y_hat_raw
            subset_c = (J, perm_tuple)
            sel_c_info = (S, J, lam, cond_num)
            mins = X[:, 1:].min(axis=0).tolist()
            maxs = X[:, 1:].max(axis=0).tolist()
            tfs = f_tar[1:].tolist()
            outside = any((tv < mn - 1e-12) or (tv > mx + 1e-12) for tv, mn, mx in zip(tfs, mins, maxs))
            c_feat_audit = {"outside_1d_box": outside, "feat_mins": mins, "feat_maxs": maxs, "target_feats": tfs}

        # Arm D: 5-fold CV + refit
        n_folds = min(5, S)
        idxs = np.arange(S)
        folds = np.array_split(idxs, n_folds)
        cv_losses = []
        for f_i in range(n_folds):
            v_idx = folds[f_i]
            t_idx = np.setdiff1d(idxs, v_idx)
            w_cv = fit_ridge(X[t_idx], y_sub[t_idx], lam)
            cv_losses.append(np.mean(np.abs(X[v_idx] @ w_cv - y_sub[v_idx])))
        val_d = float(np.mean(cv_losses))
        if val_d < best_d_val:
            best_d_val = val_d
            pred_d = y_hat_full
            pred_d_raw = y_hat_raw
            sel_d_info = (S, J, lam, cond_num)

        # Arm F: Exact LOOCV + refit
        preds_tr = X @ w_full
        h_diag = np.sum((X @ A_inv) * X, axis=1)
        denom = 1.0 - h_diag
        if not np.any(denom <= 1e-8):
            val_f = float(np.mean(np.abs((y_sub - preds_tr) / denom)))
            if np.isfinite(val_f) and val_f < best_f_val:
                best_f_val = val_f
                pred_f = y_hat_full
                pred_f_raw = y_hat_raw

        # Arm E: Oracle
        err_e = abs(y_hat_full - y_target_ideal)
        if err_e < best_e_err:
            best_e_err = err_e
            pred_e = y_hat_full
            pred_e_raw = y_hat_raw
        # Equal-4pt-Grid Oracle (J=1 for plain, J=2 for folded)
        j_eq = 1 if map_name == "plain" else 2
        if J == j_eq and err_e < best_e_eq4_err:
            best_e_eq4_err = err_e
            pred_e_eq4 = y_hat_full

    return {
        "err_unmit": err_unmit,
        "err_a": abs(pred_a - y_target_ideal),
        "err_a_unclipped": abs(pred_a_raw - y_target_ideal),
        "err_c": abs(pred_c - y_target_ideal),
        "err_c_unclipped": abs(pred_c_raw - y_target_ideal),
        "clip_c_pos": 1.0 if pred_c_raw > 1.0 else 0.0,
        "clip_c_neg": 1.0 if pred_c_raw < -1.0 else 0.0,
        "clip_c_any": 1.0 if abs(pred_c_raw) > 1.0 else 0.0,
        "err_d": abs(pred_d - y_target_ideal),
        "err_d_unclipped": abs(pred_d_raw - y_target_ideal),
        "clip_d_pos": 1.0 if pred_d_raw > 1.0 else 0.0,
        "clip_d_neg": 1.0 if pred_d_raw < -1.0 else 0.0,
        "clip_d_any": 1.0 if abs(pred_d_raw) > 1.0 else 0.0,
        "err_f": abs(pred_f - y_target_ideal),
        "err_f_unclipped": abs(pred_f_raw - y_target_ideal),
        "clip_f_any": 1.0 if abs(pred_f_raw) > 1.0 else 0.0,
        "err_e": abs(pred_e - y_target_ideal),
        "err_e_eq4": abs(pred_e_eq4 - y_target_ideal),
        "err_e_unclipped": abs(pred_e_raw - y_target_ideal),
        "clip_e_pos": 1.0 if pred_e_raw > 1.0 else 0.0,
        "clip_e_neg": 1.0 if pred_e_raw < -1.0 else 0.0,
        "clip_e_any": 1.0 if abs(pred_e_raw) > 1.0 else 0.0,
        "subset_c": subset_c,
        "sel_c": sel_c_info,
        "sel_d": sel_d_info,
        "c_feat_audit": c_feat_audit,
        "err_c_hull_guard": abs((pred_plain_fb if c_feat_audit["outside_1d_box"] else pred_c) - y_target_ideal),
    }


def circuit_level_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 2000, seed: int = 42):
    if metric == "rmse":
        circ_vals = np.sqrt(np.mean(err_matrix ** 2, axis=1))
        point = float(np.sqrt(np.mean(circ_vals ** 2)))
    else:
        circ_vals = np.mean(np.abs(err_matrix), axis=1)
        point = float(np.mean(circ_vals))
    n_circ = len(circ_vals)
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, n_circ, size=(n_boot, n_circ))
    sampled = circ_vals[c_idx]
    if metric == "rmse":
        boot = np.sqrt(np.mean(sampled ** 2, axis=1))
    else:
        boot = np.mean(sampled, axis=1)
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    eff_rows = []
    diagnostics = {}

    # ------------------------------------------------------------------
    # BATCH A: 21-gate QFT (n=3, N=1 circuit, 30 seeds)
    # ------------------------------------------------------------------
    qft_json = os.path.join(RESULTS_DIR, "qpu_raw_qft_dcbpubko36ts73d65lsg.json")
    qft_payload, qft_bank = load_shot_bank(qft_json)
    qft_ops = rrq.generate_qft_21gate_ops()
    sub_tmp = []
    qft_tar, qft_tr = rrq.enqueue_target_pool(
        sub_tmp, qft_ops, 3, ("qft", 0), "zzz", S_pool=30, S_folded_pool=15, J_max=3, rng_seed=3100
    )
    qft_rows = []
    qft_budgets = [10000, 20000, 30000]
    shots = int(qft_payload["shots"])
    seeds = 30
    qft_clip_summary = []

    for rule_lbl, enf_dof in [("S>=5", False), ("DoF_Strict", True)]:
        for mode in ["Mode_I", "Mode_II"]:
            for b_idx, budget in enumerate(qft_budgets):
                for m in rrq.ALL_METHODS:
                    res_list = []
                    for s_idx in range(seeds):
                        rng = np.random.default_rng(71000 + b_idx * 100 + s_idx)
                        res_list.append(
                            evaluate_seed_extended(
                                qft_bank, qft_tr, qft_tar, ("qft", 0), m,
                                budget, shots, 3, mode, rng, S_folded_pool=15, min_S=5, enforce_dof=enf_dof
                            )
                        )
                    label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    def rms(k):
                        return float(np.sqrt(np.mean([r[k] ** 2 for r in res_list])))
                    def mae(k):
                        return float(np.mean([r[k] for r in res_list]))
                    def frac(k):
                        return float(np.mean([r[k] for r in res_list]))

                    if rule_lbl == "S>=5":
                        uniq, kish, jacc = compute_subset_diversity([r["subset_c"] for r in res_list])
                        eff_rows.append({
                            "Suite": "QFT_N1", "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                            "Unique_Subsets_of_30": uniq, "Kish_Effective_Subsets": kish, "Mean_Pairwise_Jaccard": jacc,
                        })
                    qft_rows.append({
                        "Job_ID": qft_payload["job_id"], "Backend": qft_payload["backend"],
                        "Min_S_Rule": rule_lbl,
                        "Mode": mode, "Budget_B": budget, "Feature_Map": label, "Ideal_ZZZ": qft_tar,
                        "Unmitigated_RMSE": rms("err_unmit"), "Unmitigated_MAE": mae("err_unmit"),
                        "Arm_A_J2_RMSE": rms("err_a"), "Arm_A_J2_MAE": mae("err_a"),
                        "Arm_C_RMSE": rms("err_c"), "Arm_C_MAE": mae("err_c"),
                        "Arm_C_Unclipped_RMSE": rms("err_c_unclipped"), "Arm_C_Unclipped_MAE": mae("err_c_unclipped"),
                        "Arm_C_Clip_Hit_Frac": frac("clip_c_any"),
                        "Arm_C_Clip_Pos1_Frac": frac("clip_c_pos"),
                        "Arm_C_Clip_Neg1_Frac": frac("clip_c_neg"),
                        "Arm_D_RMSE": rms("err_d"), "Arm_D_MAE": mae("err_d"),
                        "Arm_D_Unclipped_RMSE": rms("err_d_unclipped"), "Arm_D_Unclipped_MAE": mae("err_d_unclipped"),
                        "Arm_D_Clip_Hit_Frac": frac("clip_d_any"),
                        "Arm_F_RMSE": rms("err_f"), "Arm_F_MAE": mae("err_f"),
                        "Arm_F_Unclipped_RMSE": rms("err_f_unclipped"),
                        "Arm_F_Clip_Hit_Frac": frac("clip_f_any"),
                        "Arm_E_Oracle_RMSE": rms("err_e"), "Arm_E_Oracle_MAE": mae("err_e"),
                        "Arm_E_Unclipped_RMSE": rms("err_e_unclipped"),
                        "Arm_E_Clip_Hit_Frac": frac("clip_e_any"),
                    })
                    if rule_lbl == "S>=5":
                        qft_clip_summary.append({
                            "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                            "Arm_C_Clipped_RMSE": rms("err_c"), "Arm_C_Unclipped_RMSE": rms("err_c_unclipped"),
                            "Arm_C_Clip_Pos1_Frac": frac("clip_c_pos"), "Arm_C_Clip_Neg1_Frac": frac("clip_c_neg"),
                            "Arm_D_Clipped_RMSE": rms("err_d"), "Arm_D_Unclipped_RMSE": rms("err_d_unclipped"),
                            "Arm_D_Clip_Hit_Frac": frac("clip_d_any"),
                            "Arm_F_Clipped_RMSE": rms("err_f"), "Arm_F_Unclipped_RMSE": rms("err_f_unclipped"),
                        })

    qft_df = pd.DataFrame(qft_rows)
    qft_df.to_csv(os.path.join(RESULTS_DIR, "qpu_qft_benchmark_verified.csv"), index=False)
    print(f"[SAVED] qpu_qft_benchmark_verified.csv ({len(qft_df)} rows)")
    diagnostics["qft_clip_audit"] = qft_clip_summary

    # ------------------------------------------------------------------
    # BATCH B: High-Budget B=100k (n=3, N=5 circuits, 30 seeds)
    # ------------------------------------------------------------------
    hb_json = os.path.join(RESULTS_DIR, "qpu_raw_high_budget_dcbq0lkaia7s73etdgv0.json")
    hb_payload, hb_bank = load_shot_bank(hb_json)
    hb_specs = {}
    for c_idx in range(5):
        ops = rrq.generate_random_target_ops(n_qubits=3, num_gates=30, seed=500 + c_idx)
        sub_tmp = []
        y_tar, y_tr = rrq.enqueue_target_pool(
            sub_tmp, ops, 3, ("high_budget", c_idx), "zzz",
            S_pool=100, S_folded_pool=50, J_max=3, rng_seed=4000 + c_idx
        )
        hb_specs[c_idx] = (y_tar, y_tr)

    hb_rows = []
    hb_shots = int(hb_payload["shots"])
    for mode in ["Mode_I", "Mode_II"]:
        for m in rrq.ALL_METHODS:
            mats = {k: np.zeros((5, seeds)) for k in [
                "err_unmit", "err_a", "err_c", "err_c_unclipped", "err_d", "err_d_unclipped",
                "err_f", "err_e", "err_e_eq4", "clip_c_any", "clip_d_any"
            ]}
            all_subsets = []
            for c_idx in range(5):
                y_tar, y_tr = hb_specs[c_idx]
                for s_idx in range(seeds):
                    rng = np.random.default_rng(81000 + 0 * 1000 + c_idx * 100 + s_idx)
                    res = evaluate_seed_extended(
                        hb_bank, y_tr, y_tar, ("high_budget", c_idx), m,
                        100000, hb_shots, 3, mode, rng, S_folded_pool=50, min_S=5
                    )
                    for k in mats:
                        mats[k][c_idx, s_idx] = res[k]
                    all_subsets.append(res["subset_c"])

            label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
            u_r, u_lo, u_hi = circuit_level_bootstrap_ci(mats["err_unmit"], "rmse")
            u_m, _, _ = circuit_level_bootstrap_ci(mats["err_unmit"], "mae")
            a_r, _, _ = circuit_level_bootstrap_ci(mats["err_a"], "rmse")
            c_r, c_lo, c_hi = circuit_level_bootstrap_ci(mats["err_c"], "rmse")
            c_m, c_mlo, c_mhi = circuit_level_bootstrap_ci(mats["err_c"], "mae")
            d_r, d_lo, d_hi = circuit_level_bootstrap_ci(mats["err_d"], "rmse")
            d_m, d_mlo, d_mhi = circuit_level_bootstrap_ci(mats["err_d"], "mae")
            f_r, f_lo, f_hi = circuit_level_bootstrap_ci(mats["err_f"], "rmse")
            e_r, e_lo, e_hi = circuit_level_bootstrap_ci(mats["err_e"], "rmse")
            e_eq4_r, _, _ = circuit_level_bootstrap_ci(mats["err_e_eq4"], "rmse")
            e_m, _, _ = circuit_level_bootstrap_ci(mats["err_e"], "mae")

            uniq, kish, jacc = compute_subset_diversity(all_subsets[:30])
            eff_rows.append({
                "Suite": "HighBudget_100k_C0", "Mode": mode, "Budget_B": 100000, "Feature_Map": label,
                "Unique_Subsets_of_30": uniq, "Kish_Effective_Subsets": kish, "Mean_Pairwise_Jaccard": jacc,
            })
            hb_rows.append({
                "Job_ID": hb_payload["job_id"], "Backend": hb_payload["backend"],
                "Mode": mode, "Budget_B": 100000, "Feature_Map": label,
                "Unmitigated_RMSE": u_r, "Unmitigated_RMSE_CI_Lo": u_lo, "Unmitigated_RMSE_CI_Hi": u_hi,
                "Unmitigated_MAE": u_m,
                "Arm_A_J2_RMSE": a_r,
                "Arm_C_RMSE": c_r, "Arm_C_RMSE_CI_Lo": c_lo, "Arm_C_RMSE_CI_Hi": c_hi,
                "Arm_C_MAE": c_m, "Arm_C_MAE_CI_Lo": c_mlo, "Arm_C_MAE_CI_Hi": c_mhi,
                "Arm_C_Unclipped_RMSE": float(np.sqrt(np.mean(mats["err_c_unclipped"] ** 2))),
                "Arm_C_Clip_Hit_Frac": float(np.mean(mats["clip_c_any"])),
                "Arm_D_RMSE": d_r, "Arm_D_RMSE_CI_Lo": d_lo, "Arm_D_RMSE_CI_Hi": d_hi,
                "Arm_D_MAE": d_m, "Arm_D_MAE_CI_Lo": d_mlo, "Arm_D_MAE_CI_Hi": d_mhi,
                "Arm_F_RMSE": f_r, "Arm_F_RMSE_CI_Lo": f_lo, "Arm_F_RMSE_CI_Hi": f_hi,
                "Arm_E_Oracle_RMSE": e_r, "Arm_E_Oracle_RMSE_CI_Lo": e_lo, "Arm_E_Oracle_RMSE_CI_Hi": e_hi,
                "Arm_E_Eq4_Oracle_RMSE": e_eq4_r,
                "Arm_E_Oracle_MAE": e_m,
            })

    hb_df = pd.DataFrame(hb_rows)
    hb_df.to_csv(os.path.join(RESULTS_DIR, "qpu_high_budget_100k.csv"), index=False)
    print(f"[SAVED] qpu_high_budget_100k.csv ({len(hb_df)} rows)")

    # ------------------------------------------------------------------
    # BATCH C: Scaling n in {4, 5, 6, 8} (N=2 circuits/width, B in {10k, 30k})
    # ------------------------------------------------------------------
    sc_json = os.path.join(RESULTS_DIR, "qpu_raw_scaling_dcbpv9saia7s73etdf20.json")
    sc_payload, sc_bank = load_shot_bank(sc_json)
    sc_widths = [4, 5, 6, 8]
    sc_budgets = [10000, 30000]
    sc_shots = int(sc_payload["shots"])
    sc_specs = {}
    for n_q in sc_widths:
        for c_idx in range(2):
            ops, _, _ = rrq.generate_scaling_target_ops(n_qubits=n_q, seed_offset=c_idx)
            sub_tmp = []
            y_tar, y_tr = rrq.enqueue_target_pool(
                sub_tmp, ops, n_q, ("scaling", n_q, c_idx), "z0z1",
                S_pool=30, S_folded_pool=15, J_max=3, rng_seed=5000 + n_q * 10 + c_idx
            )
            sc_specs[(n_q, c_idx)] = (y_tar, y_tr)

    sc_rows = []
    n6_diag = []
    n6_feature_audit = []
    for rule_lbl, enf_dof in [("S>=5", False), ("DoF_Strict", True)]:
        for n_q in sc_widths:
            for mode in ["Mode_I", "Mode_II"]:
                for b_idx, budget in enumerate(sc_budgets):
                    for m in rrq.ALL_METHODS:
                        mats = {k: np.zeros((2, seeds)) for k in [
                            "err_unmit", "err_a", "err_c", "err_d", "err_f", "err_e", "clip_c_any", "err_c_hull_guard"
                        ]}
                        kappas_c = []
                        lams_c = []
                        outside_counts = [0, 0]
                        c_mins_all = [[], []]
                        c_maxs_all = [[], []]
                        c_tars_all = [[], []]
                        for c_idx in range(2):
                            y_tar, y_tr = sc_specs[(n_q, c_idx)]
                            for s_idx in range(seeds):
                                rng = np.random.default_rng(91000 + n_q * 10000 + b_idx * 1000 + c_idx * 100 + s_idx)
                                res = evaluate_seed_extended(
                                    sc_bank, y_tr, y_tar, ("scaling", n_q, c_idx), m,
                                    budget, sc_shots, 3, mode, rng, S_folded_pool=15, min_S=5, enforce_dof=enf_dof
                                )
                                for k in mats:
                                    mats[k][c_idx, s_idx] = res[k]
                                lams_c.append(res["sel_c"][2])
                                kappas_c.append(res["sel_c"][3])
                                fa = res["c_feat_audit"]
                                if fa["outside_1d_box"]:
                                    outside_counts[c_idx] += 1
                                c_mins_all[c_idx].append(fa["feat_mins"])
                                c_maxs_all[c_idx].append(fa["feat_maxs"])
                                c_tars_all[c_idx].append(fa["target_feats"])

                        # Circuit-level unit of analysis across N=2 circuits
                        def circ_agg(mat):
                            c0 = float(np.sqrt(np.mean(mat[0] ** 2)))
                            c1 = float(np.sqrt(np.mean(mat[1] ** 2)))
                            return float(np.sqrt(0.5 * (c0 ** 2 + c1 ** 2))), c0, c1

                        u_r, _, _ = circ_agg(mats["err_unmit"])
                        a_r, _, _ = circ_agg(mats["err_a"])
                        c_r, c0_r, c1_r = circ_agg(mats["err_c"])
                        h_r, h0_r, h1_r = circ_agg(mats["err_c_hull_guard"])
                        d_r, d0_r, d1_r = circ_agg(mats["err_d"])
                        f_r, _, _ = circ_agg(mats["err_f"])
                        e_r, _, _ = circ_agg(mats["err_e"])
                        label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                        sc_rows.append({
                            "Job_ID": sc_payload["job_id"], "Backend": sc_payload["backend"],
                            "Min_S_Rule": rule_lbl,
                            "n_qubits": n_q, "Observable": "Z0Z1", "Mode": mode,
                            "Budget_B": budget, "Feature_Map": label,
                            "Unmitigated_RMSE": u_r,
                            "Unmitigated_MAE": float(np.mean([np.mean(mats["err_unmit"][0]), np.mean(mats["err_unmit"][1])])),
                            "Arm_A_J2_RMSE": a_r,
                            "Arm_C_RMSE": c_r, "Arm_C_C0_RMSE": c0_r, "Arm_C_C1_RMSE": c1_r,
                            "Arm_C_HullGuard_RMSE": h_r,
                            "Arm_C_MAE": float(np.mean([np.mean(mats["err_c"][0]), np.mean(mats["err_c"][1])])),
                            "Arm_D_RMSE": d_r, "Arm_D_C0_RMSE": d0_r, "Arm_D_C1_RMSE": d1_r,
                            "Arm_D_MAE": float(np.mean([np.mean(mats["err_d"][0]), np.mean(mats["err_d"][1])])),
                            "Arm_F_RMSE": f_r,
                            "Arm_E_Oracle_RMSE": e_r,
                            "Arm_E_Oracle_MAE": float(np.mean([np.mean(mats["err_e"][0]), np.mean(mats["err_e"][1])])),
                            "Arm_C_Median_Kappa": float(np.median(kappas_c)),
                            "Arm_C_Max_Kappa": float(np.max(kappas_c)),
                        })

                        if rule_lbl == "S>=5" and n_q == 6 and m == "insertion_standalone" and budget == 30000:
                            # Record per-circuit feature range vs target & hull-guard RMSE (R7)
                            for c_idx in range(2):
                                n6_feature_audit.append({
                                    "Mode": mode, "circuit_idx": c_idx,
                                    "outside_hull_frac": float(outside_counts[c_idx] / seeds),
                                    "mean_feat_mins": np.mean(np.array([x for x in c_mins_all[c_idx] if len(x) == len(c_mins_all[c_idx][-1])]), axis=0).tolist() if c_mins_all[c_idx] else [],
                                    "mean_feat_maxs": np.mean(np.array([x for x in c_maxs_all[c_idx] if len(x) == len(c_maxs_all[c_idx][-1])]), axis=0).tolist() if c_maxs_all[c_idx] else [],
                                    "mean_target_feats": np.mean(np.array([x for x in c_tars_all[c_idx] if len(x) == len(c_tars_all[c_idx][-1])]), axis=0).tolist() if c_tars_all[c_idx] else [],
                                    "raw_Arm_C_RMSE": c0_r if c_idx == 0 else c1_r,
                                    "hull_guard_Arm_C_RMSE": h0_r if c_idx == 0 else h1_r,
                                    "pooled_hull_guard_RMSE": h_r,
                                })

                            for lam_fl in [0.0, 1e-2, 1e-1]:
                                mat_floor = np.zeros((2, seeds))
                                kaps = []
                                lams = []
                                for c_idx in range(2):
                                    y_tar, y_tr = sc_specs[(n_q, c_idx)]
                                    for s_idx in range(seeds):
                                        rng = np.random.default_rng(91000 + n_q * 10000 + b_idx * 1000 + c_idx * 100 + s_idx)
                                        rf = evaluate_seed_extended(
                                            sc_bank, y_tr, y_tar, ("scaling", n_q, c_idx), m,
                                            budget, sc_shots, 3, mode, rng, S_folded_pool=15, min_S=5, lam_floor=lam_fl
                                        )
                                        mat_floor[c_idx, s_idx] = rf["err_c"]
                                        kaps.append(rf["sel_c"][3])
                                        lams.append(rf["sel_c"][2])
                                fr, fc0, fc1 = circ_agg(mat_floor)
                                n6_diag.append({
                                    "Mode": mode, "lam_floor": lam_fl,
                                    "Arm_C_RMSE": fr, "C0_RMSE": fc0, "C1_RMSE": fc1,
                                    "median_kappa": float(np.median(kaps)), "max_kappa": float(np.max(kaps)),
                                    "median_selected_lam": float(np.median(lams)),
                                })

    diagnostics["n6_feature_range_and_hull_guard"] = n6_feature_audit

    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(os.path.join(RESULTS_DIR, "qpu_scaling_n4_to_8.csv"), index=False)
    print(f"[SAVED] qpu_scaling_n4_to_8.csv ({len(sc_df)} rows)")
    diagnostics["n6_standalone_spike_diagnostic"] = n6_diag

    # Raw n=4 floor diagnostic
    n4_rows = sc_df[(sc_df["n_qubits"] == 4) & (sc_df["Budget_B"] == 30000) & (sc_df["Min_S_Rule"] == "S>=5")]
    diagnostics["n4_floor_summary"] = n4_rows[
        ["Mode", "Feature_Map", "Unmitigated_RMSE", "Arm_C_RMSE", "Arm_D_RMSE", "Arm_E_Oracle_RMSE"]
    ].to_dict(orient="records")

    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(os.path.join(RESULTS_DIR, "qpu_remaining_effective_subsets.csv"), index=False)
    print(f"[SAVED] qpu_remaining_effective_subsets.csv ({len(eff_df)} rows)")

    diag_path = os.path.join(RESULTS_DIR, "qpu_remaining_audit_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"[SAVED] {diag_path}")


if __name__ == "__main__":
    main()
