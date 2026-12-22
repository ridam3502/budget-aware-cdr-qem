#!/usr/bin/env python3
"""
Round 3 Phase A Computations (Zero Live IBM QPU Calls):
1. R3-M2: Fix sim_qpu_methodology_audit.json Mode III shot-count disparity (drop invalid 232,252
          and record exact disparity ratios Folded / Plain_SN and Folded / Plain_SJN).
2. R3-M4a: Generate CRN Fig. 1(b) equal-budget baseline (basepaper_equal_budget_crn.npy)
           on the exact same 10-gate circuit, 5 seeds, and shot realizations as Fig. 1(a)
           so Plain CDR matches 0.0277 +/- 0.0175 at B_m = 120,000.
3. R3-M5a: Run the identical deployable (S*, N_cal*, N_target*) split proxy rule on
           selection-free J=2 ZNE-CNOT alongside Plain's (N_cal, N_target) selection distribution
           at B in {30k, 100k, 200k} (30 depth-30 circuits x 30 seeds, checkpointed).
4. R3-M5b & R3-m8: Run updated compute_heron_calibrated_check() exporting fitted slopes w_1,
           |w_{1:J}|_2^2, and Holm-adjusted p_Holm (m=6 and m=12) across 20 circuits x 20 seeds.
"""

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath("01_base_paper/scripts"))
sys.path.append(os.path.abspath("02_novel_contribution/experiments"))

from library_QEM import generate_clifford, circuit_3_CNOT_individual  # noqa: E402
from phase3_circuit_generator import get_preregistered_circuits  # noqa: E402
from fast_density_engine import FastDensitySimulator, sample_expval  # noqa: E402
from selection_protocols import LAMBDA_GRID, fit_ridge_model  # noqa: E402
from basepaper_baseline import compute_unified_crn_fig1a_fig1b, run_basepaper_baseline  # noqa: E402
from run_round2b_supplements import compute_heron_calibrated_check, monotone_holm  # noqa: E402

RESULTS_DIR = os.path.join("02_novel_contribution", "results")
P3_DIR = os.path.join(RESULTS_DIR, "phase3_statistical_benchmark")
CKPT_DIR = os.path.join(P3_DIR, "round3_ckpts")


def fix_r3_m2_methodology_json():
    audit_path = os.path.join(P3_DIR, "sim_qpu_methodology_audit.json")
    with open(audit_path, "r") as f:
        audit = json.load(f)

    m3_neyman = pd.read_csv(os.path.join(P3_DIR, "sim_mode_iii_neyman.csv"))
    mode3_shot_audit = []
    for _, row in m3_neyman[m3_neyman["arm"] == "arm_C_val_refit"].iterrows():
        S_m = float(row["mean_S"])
        J_m = float(row["mean_J"])
        folded_shots = float(row["mean_total_shots"])
        plain_sn_shots = float((S_m + 1.0) * 1000.0)
        plain_sjn_shots = float((S_m + J_m) * 1000.0)
        mode3_shot_audit.append({
            "budget": int(row["budget"]),
            "method": row["method"],
            "mean_S": S_m,
            "mean_J": J_m,
            "folded_total_shots_Sp1_JN": folded_shots,
            "plain_SN_total_shots_Sp1_N": plain_sn_shots,
            "plain_SJN_target_only_total_shots_SpJ_N": plain_sjn_shots,
            "disparity_ratio_folded_vs_plain_SN": folded_shots / plain_sn_shots,
            "disparity_ratio_folded_vs_plain_SJN": folded_shots / plain_sjn_shots,
        })
    audit["M4b_mode3_shot_disparity"] = mode3_shot_audit
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"[R3-M2] Updated {audit_path}")
    for r in mode3_shot_audit:
        print(
            f"  B={r['budget']:6d} {r['method']:18s}: folded={r['folded_total_shots_Sp1_JN']:.0f}, "
            f"plain_SN={r['plain_SN_total_shots_Sp1_N']:.0f} ({r['disparity_ratio_folded_vs_plain_SN']:.2f}x), "
            f"plain_SJN={r['plain_SJN_target_only_total_shots_SpJ_N']:.0f} ({r['disparity_ratio_folded_vs_plain_SJN']:.2f}x)"
        )


def run_r3_m4a_crn_fig1b():
    bp, crn = compute_unified_crn_fig1a_fig1b(p_CNOT=0.1, J_max=15, force=True)
    fig1a_plain_mean = float(bp["aggregated"]["plain"]["mean"][0])
    fig1a_plain_std = float(bp["aggregated"]["plain"]["std"][0])
    fig1b_plain_120k_mean = float(crn["mean"][120000]["plain"])
    fig1b_plain_120k_std = float(crn["std"][120000]["plain"])
    diff = abs(fig1a_plain_mean - fig1b_plain_120k_mean)
    print(
        f"[R3-M4a] Fig 1(a) Plain (S=120, J=1): {fig1a_plain_mean:.6f} +/- {fig1a_plain_std:.6f}; "
        f"Fig 1(b) CRN Plain (B_m=120k): {fig1b_plain_120k_mean:.6f} +/- {fig1b_plain_120k_std:.6f}; "
        f"|diff| = {diff:.2e}"
    )
    assert diff < 1e-12, f"CRN Plain mismatch at 120k: {diff}"
    for j_idx, j_val in enumerate(bp["J_values"]):
        if j_val in (1, 2, 3, 5, 10, 15):
            print(
                f"  Table 4 J={j_val:2d}: "
                + " | ".join(
                    f"{m}={bp['aggregated'][m]['mean'][j_idx]:.4f}+-{bp['aggregated'][m]['std'][j_idx]:.4f}"
                    for m in ("plain", "geometric", "zne_cnot", "insertion_zne")
                )
            )


def _worker_m5a_symmetric_opt(c_info):
    c_id = c_info["circuit_id"]
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR, f"m5a_sym_opt_c{c_id:02d}.npz")
    if os.path.exists(ckpt):
        data = np.load(ckpt, allow_pickle=True)
        return data["rows"].tolist()

    g, w, a = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    p_pl = 0.075
    sim3 = FastDensitySimulator(3)

    S_pool = 400
    S_folded_max = 200
    rows = []

    for s in range(1, 31):
        rng_seed = s + c_id * 1000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_pool)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])
        ex_u_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_u_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)

        ex_zne_j2_tr = np.zeros(S_folded_max)
        for idx in range(S_folded_max):
            fg, fw, fa = circuit_3_CNOT_individual(tr_set[idx], w, a, rep=1)
            ex_zne_j2_tr[idx] = sim3.exact_expval(fg, fw, fa, p_cnot=p_pl)
        fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=1)
        ex_zne_j2_tgt = sim3.exact_expval(fg_t, fw_t, fa_t, p_cnot=p_pl)

        # Plain bank (exact seed offset 800000 matching run_phase2_round2_supplements.py)
        opt_rng_pl = np.random.default_rng(rng_seed + 800000)
        cal_u = {N_cal: np.array([sample_expval(ev, N_cal, opt_rng_pl) for ev in ex_u_tr]) for N_cal in (250, 500, 1000)}
        tgt_u = {N_tgt: sample_expval(ex_u_tgt, N_tgt, opt_rng_pl) for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000)}

        # ZNE J=2 CRN bank (shares u calibration/target realization or independent symmetric draw per (N_cal, N_tgt))
        opt_rng_z = np.random.default_rng(rng_seed + 850000)
        cal_z = {}
        for N_cal in (250, 500, 1000):
            u_c = np.array([sample_expval(ev, N_cal, opt_rng_z) for ev in ex_u_tr[:S_folded_max]])
            f_c = np.array([sample_expval(ev, N_cal, opt_rng_z) for ev in ex_zne_j2_tr])
            cal_z[N_cal] = (u_c, f_c)
        tgt_z = {}
        for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000):
            tgt_z[N_tgt] = (sample_expval(ex_u_tgt, N_tgt, opt_rng_z), sample_expval(ex_zne_j2_tgt, N_tgt, opt_rng_z))

        for B in (30000, 100000, 200000):
            # --- PLAIN ---
            S_std_pl = min(S_pool, (B // 1000) - 1)
            X_std_pl = np.column_stack([np.ones(S_std_pl), cal_u[1000][:S_std_pl]])
            f_std_pl = np.array([1.0, tgt_u[1000]])
            err_std_pl = abs(y_ideal - float(np.clip(float(fit_ridge_model(X_std_pl, y_tr[:S_std_pl], 1e-3) @ f_std_pl), -1.0, 1.0)))

            best_val_pl = float("inf")
            best_or_pl = float("inf")
            err_cv_pl = err_std_pl
            cfg_cv_pl = (S_std_pl, 1000, 1000, 1e-3)
            for N_cal in (250, 500, 1000):
                for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000):
                    if N_tgt > B // 2:
                        continue
                    S_cand = min(S_pool, (B - N_tgt) // N_cal)
                    if S_cand < 10:
                        continue
                    X_c = np.column_stack([np.ones(S_cand), cal_u[N_cal][:S_cand]])
                    f_c = np.array([1.0, tgt_u[N_tgt]])
                    s_tr = max(2, int(np.floor(0.8 * S_cand)))
                    for lam in LAMBDA_GRID:
                        w_full = fit_ridge_model(X_c, y_tr[:S_cand], lam)
                        e_or = abs(y_ideal - float(np.clip(float(w_full @ f_c), -1.0, 1.0)))
                        if e_or < best_or_pl:
                            best_or_pl = e_or
                        w_sub = fit_ridge_model(X_c[:s_tr], y_tr[:s_tr], lam)
                        val_mse = float(np.mean((X_c[s_tr:] @ w_sub - y_tr[s_tr:S_cand]) ** 2))
                        targ_proxy = (float(w_sub[1]) ** 2) * max(0.0, 1.0 - float(f_c[1]) ** 2) / float(N_tgt)
                        score = val_mse + targ_proxy
                        if score < best_val_pl:
                            best_val_pl = score
                            err_cv_pl = e_or
                            cfg_cv_pl = (S_cand, N_cal, N_tgt, float(lam))

            # --- ZNE-CNOT J=2 (symmetric K=2 split: 2*S*N_cal + 2*N_tgt <= B, 2*N_tgt <= B//2) ---
            S_std_z = min(S_folded_max, (B // 2000) - 1)
            X_std_z = np.column_stack([np.ones(S_std_z), cal_z[1000][0][:S_std_z], cal_z[1000][1][:S_std_z]])
            f_std_z = np.array([1.0, tgt_z[1000][0], tgt_z[1000][1]])
            err_std_z = abs(y_ideal - float(np.clip(float(fit_ridge_model(X_std_z, y_tr[:S_std_z], 1e-3) @ f_std_z), -1.0, 1.0)))

            best_val_z = float("inf")
            best_or_z = float("inf")
            err_cv_z = err_std_z
            cfg_cv_z = (S_std_z, 1000, 1000, 1e-3)
            for N_cal in (250, 500, 1000):
                for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000):
                    if 2 * N_tgt > B // 2:
                        continue
                    S_cand = min(S_folded_max, (B - 2 * N_tgt) // (2 * N_cal))
                    if S_cand < 10:
                        continue
                    X_c = np.column_stack([np.ones(S_cand), cal_z[N_cal][0][:S_cand], cal_z[N_cal][1][:S_cand]])
                    f_c = np.array([1.0, tgt_z[N_tgt][0], tgt_z[N_tgt][1]])
                    s_tr = max(2, int(np.floor(0.8 * S_cand)))
                    for lam in LAMBDA_GRID:
                        w_full = fit_ridge_model(X_c, y_tr[:S_cand], lam)
                        e_or = abs(y_ideal - float(np.clip(float(w_full @ f_c), -1.0, 1.0)))
                        if e_or < best_or_z:
                            best_or_z = e_or
                        w_sub = fit_ridge_model(X_c[:s_tr], y_tr[:s_tr], lam)
                        val_mse = float(np.mean((X_c[s_tr:] @ w_sub - y_tr[s_tr:S_cand]) ** 2))
                        targ_proxy = (
                            (float(w_sub[1]) ** 2) * max(0.0, 1.0 - float(f_c[1]) ** 2)
                            + (float(w_sub[2]) ** 2) * max(0.0, 1.0 - float(f_c[2]) ** 2)
                        ) / float(N_tgt)
                        score = val_mse + targ_proxy
                        if score < best_val_z:
                            best_val_z = score
                            err_cv_z = e_or
                            cfg_cv_z = (S_cand, N_cal, N_tgt, float(lam))

            rows.append((
                B, c_id, s,
                err_std_pl, err_cv_pl, best_or_pl, cfg_cv_pl[0], cfg_cv_pl[1], cfg_cv_pl[2],
                err_std_z, err_cv_z, best_or_z, cfg_cv_z[0], cfg_cv_z[1], cfg_cv_z[2],
            ))

    np.savez_compressed(ckpt, rows=np.array(rows, dtype=object))
    return rows


def run_r3_m5a_symmetric_opt():
    t0 = time.time()
    circuits_30, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)
    all_rows = []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for res in pool.map(_worker_m5a_symmetric_opt, circuits_30):
            all_rows.extend(res)

    cols = [
        "budget", "circuit_id", "seed",
        "pl_err_std", "pl_err_cv", "pl_err_or", "pl_S", "pl_Ncal", "pl_Ntgt",
        "z_err_std", "z_err_cv", "z_err_or", "z_S", "z_Ncal", "z_Ntgt",
    ]
    df = pd.DataFrame(all_rows, columns=cols)

    sum_rows = []
    dist_info = {}
    for B, grp in df.groupby("budget"):
        pl_cv_c = grp.groupby("circuit_id")["pl_err_cv"].apply(lambda x: np.sqrt(np.mean(x ** 2))).values
        z_cv_c = grp.groupby("circuit_id")["z_err_cv"].apply(lambda x: np.sqrt(np.mean(x ** 2))).values
        z_std_c = grp.groupby("circuit_id")["z_err_std"].apply(lambda x: np.sqrt(np.mean(x ** 2))).values

        d_z_vs_pl = z_cv_c - pl_cv_c
        d_z_cv_vs_std = z_cv_c - z_std_c
        p_z_vs_pl = float(wilcoxon(d_z_vs_pl, alternative="two-sided").pvalue)
        p_z_cv_vs_std = float(wilcoxon(d_z_cv_vs_std, alternative="two-sided").pvalue)

        sum_rows.append({
            "budget": int(B),
            "plain_rmse_fixed_N1000": float(np.sqrt(np.mean(grp["pl_err_std"] ** 2))),
            "plain_rmse_opt_cv": float(np.sqrt(np.mean(grp["pl_err_cv"] ** 2))),
            "plain_rmse_opt_oracle": float(np.sqrt(np.mean(grp["pl_err_or"] ** 2))),
            "plain_mean_S": float(grp["pl_S"].mean()),
            "plain_mean_Ncal": float(grp["pl_Ncal"].mean()),
            "plain_mean_Ntgt": float(grp["pl_Ntgt"].mean()),
            "zne_j2_rmse_fixed_N1000": float(np.sqrt(np.mean(grp["z_err_std"] ** 2))),
            "zne_j2_rmse_opt_cv": float(np.sqrt(np.mean(grp["z_err_cv"] ** 2))),
            "zne_j2_rmse_opt_oracle": float(np.sqrt(np.mean(grp["z_err_or"] ** 2))),
            "zne_j2_mean_S": float(grp["z_S"].mean()),
            "zne_j2_mean_Ncal": float(grp["z_Ncal"].mean()),
            "zne_j2_mean_Ntgt": float(grp["z_Ntgt"].mean()),
            "delta_zne_opt_minus_plain_opt": float(np.mean(d_z_vs_pl)),
            "p_raw_zne_opt_vs_plain_opt": p_z_vs_pl,
            "delta_zne_opt_minus_zne_std": float(np.mean(d_z_cv_vs_std)),
            "p_raw_zne_opt_vs_std": p_z_cv_vs_std,
        })

        dist_info[str(int(B))] = {
            "plain_Ntgt_counts": {str(k): int(v) for k, v in grp["pl_Ntgt"].value_counts().sort_index().items()},
            "plain_Ncal_counts": {str(k): int(v) for k, v in grp["pl_Ncal"].value_counts().sort_index().items()},
            "plain_pct_Ntgt_ge_16000": float(100.0 * np.mean(grp["pl_Ntgt"] >= 16000)),
            "zne_Ntgt_counts": {str(k): int(v) for k, v in grp["z_Ntgt"].value_counts().sort_index().items()},
            "zne_Ncal_counts": {str(k): int(v) for k, v in grp["z_Ncal"].value_counts().sort_index().items()},
        }

    sum_df = pd.DataFrame(sum_rows)
    # Verify exact match to sim_plain_optimal_allocation.csv
    pl_ref = pd.read_csv(os.path.join(P3_DIR, "sim_plain_optimal_allocation.csv")).set_index("budget")
    for _, sr in sum_df.iterrows():
        b_i = int(sr["budget"])
        diff_std = abs(float(sr["plain_rmse_fixed_N1000"]) - float(pl_ref.loc[b_i, "rmse_fixed_N1000"]))
        diff_cv = abs(float(sr["plain_rmse_opt_cv"]) - float(pl_ref.loc[b_i, "rmse_opt_cv"]))
        assert diff_std < 1e-12 and diff_cv < 1e-12, f"M5a Plain mismatch at B={b_i}: {diff_std}, {diff_cv}"

    p_holm_z_pl = monotone_holm(sum_df["p_raw_zne_opt_vs_plain_opt"].values)
    p_holm_z_std = monotone_holm(sum_df["p_raw_zne_opt_vs_std"].values)
    sum_df["p_holm_zne_opt_vs_plain_opt"] = p_holm_z_pl
    sum_df["p_holm_zne_opt_vs_std"] = p_holm_z_std

    out_csv = os.path.join(P3_DIR, "sim_zne_optimal_allocation.csv")
    out_dist = os.path.join(P3_DIR, "sim_plain_opt_distribution.json")
    sum_df.to_csv(out_csv, index=False)
    with open(out_dist, "w") as f:
        json.dump(dist_info, f, indent=2)

    print(f"[R3-M5a] Saved {out_csv} & {out_dist} in {time.time()-t0:.2f}s")
    print(sum_df[[
        "budget", "plain_rmse_opt_cv", "plain_mean_Ntgt",
        "zne_j2_rmse_fixed_N1000", "zne_j2_rmse_opt_cv", "zne_j2_mean_Ntgt",
        "delta_zne_opt_minus_plain_opt", "p_raw_zne_opt_vs_plain_opt", "p_holm_zne_opt_vs_plain_opt",
    ]].to_string(index=False))
    print("Selection distributions:", json.dumps(dist_info, indent=2))


if __name__ == "__main__":
    if "--only-m5a" in sys.argv:
        run_r3_m5a_symmetric_opt()
    else:
        fix_r3_m2_methodology_json()
        run_r3_m4a_crn_fig1b()
        run_r3_m5a_symmetric_opt()
        compute_heron_calibrated_check()
