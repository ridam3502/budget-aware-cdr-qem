#!/usr/bin/env python3
"""
Round 2B Supplementary Analyses (Offline / Classical Simulator Only — Zero QPU Calls):
1. Item 1: Exact Unmitigated Simulator Baselines (Global RMS RMSE, 95% 2-stage cluster bootstrap CI,
           MAE, Mean Circuit RMSE) across n=3 (p_base=0.10, p_base=0.02, plus weighted-RNG target)
           and n=5 (p_base=0.10, p_base=0.02).
2. Item 3: Eq. (9) Power-Law Baseline Crossover B*_pow AND Low-Budget (B <= 40k) Eq. (9) fit check
           using exact cached points in sim_m3_fit_and_heldout_points.csv.
3. Item 4: Compact Heron-Calibrated Local Simulator Check (20 circuits x 20 seeds, n=3, depth-30,
           r_avg = 0.0025 two-qubit depolarizing error + 1.70% symmetric per-qubit readout error vs.
           readout-free baseline) across B in {10k, 30k, 100k, 200k} and dense crossover grid.
4. Item 7: Exact Holm-Bonferroni p_Holm adjustments for Mode III Neyman (m=9) and Ablation (m=12).
"""

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath("01_base_paper/scripts"))
sys.path.append(os.path.abspath("02_novel_contribution/experiments"))

from library_QEM import generate_clifford, circuit_3_CNOT_individual  # noqa: E402
from phase3_circuit_generator import get_preregistered_circuits  # noqa: E402
from fast_density_engine import FastDensitySimulator, sample_expval  # noqa: E402
from selection_protocols import LAMBDA_GRID, evaluate_all_arms_at_budget, fit_ridge_model  # noqa: E402
from run_phase3_benchmark import build_exact_cache_for_seed, sample_crn_cache_from_exact  # noqa: E402
from run_m11_m3_extensions import generate_5q_circuits  # noqa: E402


RESULTS_DIR = os.path.join("02_novel_contribution", "results")
P3_DIR = os.path.join(RESULTS_DIR, "phase3_statistical_benchmark")


def monotone_holm(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    run_max = 0.0
    for rank, idx in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * float(p_vals[idx])))
        adj[idx] = run_max
    return adj.tolist()


def cluster_boot_ci_matrix(err_mat: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """Exact match to analyze_phase3_results.hierarchical_cluster_bootstrap_both."""
    rng = np.random.RandomState(seed)
    n_c, n_s = err_mat.shape
    c_idx = rng.choice(n_c, size=(n_boot, n_c), replace=True)
    s_idx = rng.choice(n_s, size=(n_boot, n_c, n_s), replace=True)
    sampled = err_mat[c_idx[:, :, None], s_idx]
    boot_rmse = np.sqrt(np.mean(sampled ** 2, axis=(1, 2)))
    boot_mae = np.mean(np.abs(sampled), axis=(1, 2))
    return {
        "rmse": float(np.sqrt(np.mean(err_mat ** 2))),
        "rmse_ci_lo": float(np.percentile(boot_rmse, 2.5)),
        "rmse_ci_hi": float(np.percentile(boot_rmse, 97.5)),
        "mae": float(np.mean(np.abs(err_mat))),
        "mae_ci_lo": float(np.percentile(boot_mae, 2.5)),
        "mae_ci_hi": float(np.percentile(boot_mae, 97.5)),
        "mean_circuit_rmse": float(np.mean(np.sqrt(np.mean(err_mat ** 2, axis=1)))),
    }


def _worker_unmit_3q(args):
    c_info, p_pl, seed_offset, s_max = args
    c_id = c_info["circuit_id"]
    g, w, a = c_info["target_circuit"]
    y_id = c_info["y_ideal"]
    sim3 = FastDensitySimulator(3)
    ex_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)
    errs = np.zeros(30, dtype=float)
    for s in range(1, 31):
        srng = np.random.default_rng(s + seed_offset + c_id * 1000)
        # Advance exactly S_max training draws first to reproduce sample_crn_cache_from_exact RNG position
        for _ in range(s_max):
            srng.binomial(1000, 0.5)
        y_noisy = sample_expval(ex_tgt, 1000, srng)
        errs[s - 1] = abs(y_noisy - y_id)
    return errs


def compute_unmitigated_baselines():
    t0 = time.time()
    c3, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)
    c5 = generate_5q_circuits(n_circuits=20, length=30, base_seed=5000)

    sim3 = FastDensitySimulator(3)
    sim5 = FastDensitySimulator(5)
    rows = []

    for label, p_base, p_pl, seed_off, s_max in [
        ("n3_p010_uniform", 0.10, 0.075, 0, 200),
        ("n3_p010_weighted", 0.10, 0.075, 100000, 200),
        ("n3_p002_uniform", 0.02, 0.015, 0, 200),
    ]:
        mat = np.zeros((len(c3), 30), dtype=float)
        for idx, c_info in enumerate(c3):
            g, w, a = c_info["target_circuit"]
            y_id = c_info["y_ideal"]
            ex_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)
            for s in range(1, 31):
                srng = np.random.default_rng(s + seed_off + c_info["circuit_id"] * 1000)
                for _ in range(s_max):
                    srng.binomial(1000, 0.5)
                mat[idx, s - 1] = abs(sample_expval(ex_tgt, 1000, srng) - y_id)
        stats = cluster_boot_ci_matrix(mat, n_boot=2000, seed=42)
        rows.append({"regime": label, "n_qubits": 3, "p_base": p_base, "p_pl": p_pl, "n_circuits": 30, "n_seeds": 30, **stats})

    for label, p_base, p_pl in [
        ("n5_p010", 0.10, 0.075),
        ("n5_p002", 0.02, 0.015),
    ]:
        mat = np.zeros((len(c5), 20), dtype=float)
        for idx, c_info in enumerate(c5):
            g, w, a = c_info["target_circuit"]
            y_id = c_info["y_ideal"]
            ex_tgt = sim5.exact_expval(g, w, a, p_cnot=p_pl)
            for s in range(1, 21):
                rng_seed = s + c_info["circuit_id"] * 1000 + int(round(p_pl * 100000))
                srng = np.random.default_rng(rng_seed)
                for _ in range(200):
                    srng.binomial(1000, 0.5)
                mat[idx, s - 1] = abs(sample_expval(ex_tgt, 1000, srng) - y_id)
        stats = cluster_boot_ci_matrix(mat, n_boot=2000, seed=42)
        rows.append({"regime": label, "n_qubits": 5, "p_base": p_base, "p_pl": p_pl, "n_circuits": 20, "n_seeds": 20, **stats})

    df = pd.DataFrame(rows)
    out_csv = os.path.join(P3_DIR, "sim_unmitigated_baselines.csv")
    df.to_csv(out_csv, index=False)
    print(f"[WROTE] {out_csv} ({len(df)} rows) in {time.time()-t0:.2f}s")
    print(df[["regime", "rmse", "rmse_ci_lo", "rmse_ci_hi", "mae", "mean_circuit_rmse"]].to_string(index=False))


def compute_m3_powerlaw_and_lowbudget():
    pts_df = pd.read_csv(os.path.join(P3_DIR, "sim_m3_fit_and_heldout_points.csv"))
    fit_budgets = [20000, 30000, 100000, 200000, 300000]
    held_budgets = [15000, 40000, 50000, 75000, 150000, 400000]

    # 1. Refit exact 3-param power-law MSE(B) = a + b*(B/10000)^(-c) on N=1000 fit_budgets
    pw_params = {}
    pw_heldout_err = {}
    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        sub = pts_df[(pts_df["method"] == m) & (pts_df["N"] == 1000)].sort_values("budget")
        tr = sub[sub["budget"].isin(fit_budgets)]
        ho = sub[sub["budget"].isin(held_budgets)]
        x_tr = tr["budget"].values / 10000.0
        y_tr = tr["obs_mse_raw"].values
        fit_pw = least_squares(
            lambda p: (p[0] + p[1] * (x_tr ** (-p[2]))) - y_tr,
            x0=[0.01, 0.01, 1.0],
            bounds=([0.0, 0.0, 0.05], [1.0, 1.0, 5.0]),
        )
        apw, bpw, cpw = [float(x) for x in fit_pw.x]
        pw_params[m] = {"a": apw, "b": bpw, "c": cpw}
        obs_ho = ho["obs_rmse_raw"].values
        pred_ho = np.sqrt(apw + bpw * ((ho["budget"].values / 10000.0) ** (-cpw)))
        pw_heldout_err[m] = float(np.mean(np.abs(pred_ho - obs_ho) / obs_ho))

    # Solve MSE_pow,folded(B) = MSE_pow,plain(B) over dense grid [10k, 1M]
    b_grid = np.linspace(10000.0, 1000000.0, 99001)
    ap, bp, cp = pw_params["plain"]["a"], pw_params["plain"]["b"], pw_params["plain"]["c"]
    mse_p_pow = ap + bp * ((b_grid / 10000.0) ** (-cp))
    bstar_pow = {}
    for fm in ["zne_cnot", "insertion_basepaper"]:
        af, bf, cf = pw_params[fm]["a"], pw_params[fm]["b"], pw_params[fm]["c"]
        diff = (af + bf * ((b_grid / 10000.0) ** (-cf))) - mse_p_pow
        cross_idx = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0]
        if len(cross_idx) > 0:
            i = int(cross_idx[0])
            frac = diff[i] / (diff[i] - diff[i + 1])
            bstar_pow[fm] = float(b_grid[i] + frac * (b_grid[i + 1] - b_grid[i]))
        else:
            bstar_pow[fm] = None

    # 2. Check Eq. (9) strict low-budget fit (B <= 40k: 7 points = 15k, 20k, 30k, 40k at N=1000 + 30k at N in {250, 500, 2000})
    low_tr = pts_df[pts_df["budget"] <= 40000].copy()
    high_ho = pts_df[(pts_df["N"] == 1000) & (pts_df["budget"] >= 50000)].sort_values("budget")

    # Add mean_w_norm2 and targ_var from sim_m3_crossover_fit.json so 2p variance-constrained works cleanly
    with open(os.path.join(P3_DIR, "sim_m3_crossover_fit.json"), "r") as f:
        m3_json = json.load(f)

    low_3p = {}
    low_2p = {}
    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        sf = low_tr[low_tr["method"] == m]
        ho = high_ho[high_ho["method"] == m]
        fit_3 = least_squares(
            lambda p: (p[0] + p[1] * (sf["J"].values / sf["S"].values) + p[2] * (sf["w_norm2"].values / sf["N"].values)) - sf["obs_mse_raw"].values,
            x0=[0.01, 0.05, 1.0],
            bounds=(0.0, np.inf),
        )
        b2_3, c1_3, c2_3 = [float(x) for x in fit_3.x]
        pred_ho_3 = np.sqrt(b2_3 + c1_3 * (ho["J"].values / ho["S"].values) + c2_3 * (ho["w_norm2"].values / 1000.0))
        rel_3 = float(np.mean(np.abs(pred_ho_3 - ho["obs_rmse_raw"].values) / ho["obs_rmse_raw"].values))
        low_3p[m] = {
            "n_pts": int(len(sf)),
            "bias2": b2_3, "C1": c1_3, "C2": c2_3,
            "heldout_ge_50k_rel_err": rel_3,
            "mean_w_norm2": float(m3_json["models"][m]["mean_w_norm2"]),
        }

        mean_tv = float(m3_json["models"][m]["mean_targ_var"])
        fit_2 = least_squares(
            lambda p: (p[0] + p[1] * (sf["J"].values / sf["S"].values) + mean_tv / sf["N"].values) - sf["obs_mse_raw"].values,
            x0=[0.01, 0.05],
            bounds=(0.0, np.inf),
        )
        b2_2, c1_2 = [float(x) for x in fit_2.x]
        pred_ho_2 = np.sqrt(b2_2 + c1_2 * (ho["J"].values / ho["S"].values) + mean_tv / 1000.0)
        rel_2 = float(np.mean(np.abs(pred_ho_2 - ho["obs_rmse_raw"].values) / ho["obs_rmse_raw"].values))
        low_2p[m] = {
            "n_pts": int(len(sf)),
            "bias2": b2_2, "C1": c1_2, "mean_targ_var": mean_tv,
            "heldout_ge_50k_rel_err": rel_2,
        }

    bstar_low_3p = {}
    bstar_low_2p = {}
    ap3 = low_3p["plain"]["bias2"] + low_3p["plain"]["C2"] * low_3p["plain"]["mean_w_norm2"] / 1000.0
    sp3 = low_3p["plain"]["C1"] * 1000.0
    ap2 = low_2p["plain"]["bias2"] + low_2p["plain"]["mean_targ_var"] / 1000.0
    sp2 = low_2p["plain"]["C1"] * 1000.0
    for fm in ["zne_cnot", "insertion_basepaper"]:
        af3 = low_3p[fm]["bias2"] + low_3p[fm]["C2"] * low_3p[fm]["mean_w_norm2"] / 1000.0
        sf3 = low_3p[fm]["C1"] * 4.0 * 1000.0
        bstar_low_3p[fm] = float((sf3 - sp3) / (ap3 - af3)) if (ap3 > af3 and sf3 > sp3) else None
        af2 = low_2p[fm]["bias2"] + low_2p[fm]["mean_targ_var"] / 1000.0
        sf2 = low_2p[fm]["C1"] * 4.0 * 1000.0
        bstar_low_2p[fm] = float((sf2 - sp2) / (ap2 - af2)) if (ap2 > af2 and sf2 > sp2) else None

    out = {
        "powerlaw_params": pw_params,
        "powerlaw_heldout_rel_err": pw_heldout_err,
        "B_star_powerlaw": bstar_pow,
        "low_budget_le40k_eq9_3p": low_3p,
        "low_budget_le40k_eq9_2p": low_2p,
        "B_star_lowB_le40k_3p": bstar_low_3p,
        "B_star_lowB_le40k_2p": bstar_low_2p,
    }
    out_json = os.path.join(P3_DIR, "sim_m3_powerlaw_and_lowbudget.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[WROTE] {out_json}")
    print(json.dumps(out, indent=2))


def compute_mode3_and_ablation_holm():
    # Mode III: Arm C non-degenerate budgets {30k, 100k, 200k} x 3 folded maps (m=9)
    m3_df = pd.read_csv(os.path.join(P3_DIR, "sim_mode_iii_neyman.csv"))
    rows = []
    for arm in ["arm_C_val_refit", "arm_D_cv_refit", "arm_F_loocv_refit"]:
        sub = m3_df[(m3_df["arm"] == arm) & (m3_df["budget"] >= 30000)].copy()
        sub["p_holm_vs_plain_JN"] = monotone_holm(sub["p_neyman_vs_plain_JN"].tolist())
        sub["p_holm_vs_uniform"] = monotone_holm(sub["p_neyman_vs_uniform"].tolist())
        for _, r in sub.iterrows():
            rows.append({
                "suite": "mode_iii_neyman",
                "arm": arm,
                "sampler": "uniform",
                "budget": int(r["budget"]),
                "method": r["method"],
                "m_family": int(len(sub)),
                "p_raw": float(r["p_neyman_vs_plain_JN"]),
                "p_holm": float(r["p_holm_vs_plain_JN"]),
                "p_raw_secondary": float(r["p_neyman_vs_uniform"]),
                "p_holm_secondary": float(r["p_holm_vs_uniform"]),
            })

    # Ablation: Arm C Mode I non-degenerate budgets {30k, 100k, 200k} x 4 folded variants per sampler (m=12)
    ab_df = pd.read_csv(os.path.join(RESULTS_DIR, "sim_standalone_insertion_ablation.csv"))
    for samp in ["uniform", "weighted"]:
        sub = ab_df[
            (ab_df["sampler"] == samp)
            & (ab_df["mode"] == "mode_i_inclusive")
            & (ab_df["arm"] == "arm_C_val_refit")
            & (ab_df["budget"] >= 30000)
            & (ab_df["method"] != "plain")
        ].copy()
        sub["p_holm"] = monotone_holm(sub["p_raw_vs_plain"].tolist())
        for _, r in sub.iterrows():
            rows.append({
                "suite": "ablation_mode_i",
                "arm": "arm_C_val_refit",
                "sampler": samp,
                "budget": int(r["budget"]),
                "method": r["method"],
                "m_family": int(len(sub)),
                "p_raw": float(r["p_raw_vs_plain"]),
                "p_holm": float(r["p_holm"]),
                "p_raw_secondary": np.nan,
                "p_holm_secondary": np.nan,
            })

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(P3_DIR, "sim_mode3_ablation_holm.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"[WROTE] {out_csv} ({len(out_df)} rows)")
    print(out_df[(out_df["arm"] == "arm_C_val_refit")][["suite", "sampler", "budget", "method", "m_family", "p_raw", "p_holm"]].to_string(index=False))


def _verify_readout_confusion_identity():
    """Verify exact equivalence of (1 - 2*eps)^n * <Z^{otimes n}> against explicit 8x8 readout confusion matrix."""
    eps = 0.0170
    m1 = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]])
    m3 = np.kron(np.kron(m1, m1), m1)
    rng = np.random.default_rng(123)
    probs = rng.dirichlet(np.ones(8))
    z_diag = FastDensitySimulator(3).z_all_diag
    exp_pre = float(np.dot(probs, z_diag))
    exp_cm = float(np.dot(m3 @ probs, z_diag))
    exp_analytic = ((1.0 - 2.0 * eps) ** 3) * exp_pre
    assert abs(exp_cm - exp_analytic) < 1e-14, f"Mismatch {exp_cm} vs {exp_analytic}"


def _worker_heron_calibrated(c_info):
    c_id = c_info["circuit_id"]
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    g, w, a = target_circuit
    sim3 = FastDensitySimulator(3)

    # Match IBM Heron r2 median CZ error r_avg = 0.0025 => p_PL = 1 - sqrt(1 - 1.25 * 0.0025)
    r_avg_target = 0.0025
    p_pl_heron = 1.0 - np.sqrt(1.0 - 1.25 * r_avg_target)
    eps_ro = 0.01702880859375  # exact median_readout_error from qpu_calibration_snapshot.json
    ro_scale = (1.0 - 2.0 * eps_ro) ** 3

    N = 1000
    J_max = 7
    S_max = 200
    S_folded_max = 200
    main_budgets = (10000, 30000, 100000, 200000)
    dense_budgets = (10000, 15000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 200000, 300000, 400000)

    arm_rows = []
    cross_rows = []
    slope_rows = []

    for s in range(1, 21):
        rng_seed = s + c_id * 1000 + 880000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(400)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])

        # Precompute exact pre-readout noisy expectations up to J_max for first 200 & J=2 up to 400/200
        ex_u_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=p_pl_heron) for c in tr_set])
        ex_u_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl_heron)

        ex_tr = {"zne_cnot": np.zeros((400, J_max + 1)), "insertion_basepaper": np.zeros((400, J_max + 1))}
        ex_tgt = {"zne_cnot": np.zeros(J_max + 1), "insertion_basepaper": np.zeros(J_max + 1)}
        for m in ex_tr:
            ex_tr[m][:, 1] = ex_u_tr
            ex_tgt[m][1] = ex_u_tgt

        for j in range(2, J_max + 1):
            s_cap_j = 200 if j == 2 else min(100, 200000 // (j * N))
            for idx in range(s_cap_j):
                c = tr_set[idx]
                fg, fw, fa = circuit_3_CNOT_individual(c, w, a, rep=j - 1)
                ex_tr["zne_cnot"][idx, j] = sim3.exact_expval(fg, fw, fa, p_cnot=p_pl_heron)
                mid = int(np.floor(len(c) / 2))
                t_rep = j - 1
                ng = np.concatenate([c[:mid], np.full(t_rep, 1, dtype=c.dtype), c[mid:]])
                nw0 = list(w[0][:mid]) + [1] * t_rep + list(w[0][mid:])
                nw1 = list(w[1][:mid]) + [2] * t_rep + list(w[1][mid:])
                na = np.concatenate([a[:mid], np.full(t_rep, np.pi / 8.0), a[mid:]])
                ex_tr["insertion_basepaper"][idx, j] = sim3.exact_expval(ng, [nw0, nw1], na, p_cnot=p_pl_heron)

            fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=j - 1)
            ex_tgt["zne_cnot"][j] = sim3.exact_expval(fg_t, fw_t, fa_t, p_cnot=p_pl_heron)
            mid_t = int(np.floor(len(g) / 2))
            t_rep = j - 1
            ng_t = np.concatenate([g[:mid_t], np.full(t_rep, 1, dtype=g.dtype), g[mid_t:]])
            nw0_t = list(w[0][:mid_t]) + [1] * t_rep + list(w[0][mid_t:])
            nw1_t = list(w[1][:mid_t]) + [2] * t_rep + list(w[1][mid_t:])
            na_t = np.concatenate([a[:mid_t], np.full(t_rep, np.pi / 8.0), a[mid_t:]])
            ex_tgt["insertion_basepaper"][j] = sim3.exact_expval(ng_t, [nw0_t, nw1_t], na_t, p_cnot=p_pl_heron)

        for ro_label, scale in [("readout_free", 1.0), ("readout_noisy", ro_scale)]:
            srng = np.random.default_rng(rng_seed + (11 if scale == 1.0 else 22))
            u_tr = np.array([sample_expval(scale * ev, N, srng) for ev in ex_u_tr])
            u_tgt = sample_expval(scale * ex_u_tgt, N, srng)

            cache = {"plain": (np.column_stack([np.ones(400), u_tr]), np.array([1.0, u_tgt]))}
            for m in ("zne_cnot", "insertion_basepaper"):
                tr_m = np.zeros((400, J_max + 1))
                tr_m[:, 0] = 1.0
                tr_m[:, 1] = u_tr
                tgt_m = np.zeros(J_max + 1)
                tgt_m[0] = 1.0
                tgt_m[1] = u_tgt
                for j in range(2, J_max + 1):
                    s_cap_j = 200 if j == 2 else min(100, 200000 // (j * N))
                    for idx in range(s_cap_j):
                        tr_m[idx, j] = sample_expval(scale * ex_tr[m][idx, j], N, srng)
                    tgt_m[j] = sample_expval(scale * ex_tgt[m][j], N, srng)
                cache[m] = (tr_m, tgt_m)

            err_raw = abs(u_tgt - y_ideal)
            for B in main_budgets:
                arm_rows.append((ro_label, B, "arm_C_val_refit", "unmitigated", c_id, s, err_raw))
                arm_rows.append((ro_label, B, "arm_A_fixed_J2", "unmitigated", c_id, s, err_raw))
                for m in ("plain", "zne_cnot", "insertion_basepaper"):
                    tr_f, tgt_f = cache[m]
                    res = evaluate_all_arms_at_budget(
                        tr_f[:S_max], tgt_f, y_tr[:S_max], y_ideal, B=B, N=N,
                        map_name=m, J_max=(1 if m == "plain" else J_max),
                        S_cap=S_max, include_target_in_budget=True, enforce_dof=True,
                    )
                    for arm in ("arm_C_val_refit", "arm_A_fixed_J2"):
                        arm_rows.append((ro_label, B, arm, m, c_id, s, res[arm]["loss"]))
                        wf = res[arm].get("weights")
                        if wf is not None and len(wf) > 1:
                            slope_rows.append((
                                ro_label, B, arm, m, c_id, s,
                                int(res[arm]["S"] or 0), int(res[arm]["J"] or 0),
                                float(wf[1]), float(np.sum(np.asarray(wf[1:], dtype=float) ** 2)),
                            ))

            # Dense J=2 fixed vs Plain J=1 crossover grid up to 400k (S_pool=400)
            for B in dense_budgets:
                S1 = (B // N) - 1
                w1 = fit_ridge_model(cache["plain"][0][:S1, :2], y_tr[:S1], 1e-3)
                e1 = abs(y_ideal - float(np.clip(float(cache["plain"][1][:2] @ w1), -1.0, 1.0)))
                cross_rows.append((ro_label, B, "plain", c_id, s, e1))

                S2 = (B // (2 * N)) - 1
                for m in ("zne_cnot", "insertion_basepaper"):
                    if S2 >= 10:
                        w2 = fit_ridge_model(cache[m][0][:S2, :3], y_tr[:S2], 1e-3)
                        e2 = abs(y_ideal - float(np.clip(float(cache[m][1][:3] @ w2), -1.0, 1.0)))
                    else:
                        e2 = e1  # Strict DoF fallback to Plain at B < 22k
                    cross_rows.append((ro_label, B, m, c_id, s, e2))

    return arm_rows, cross_rows, slope_rows


def _crossing_budget(budgets, mse_plain, mse_folded):
    for i in range(1, len(budgets)):
        d_prev = mse_folded[i - 1] - mse_plain[i - 1]
        d_curr = mse_folded[i] - mse_plain[i]
        if d_prev > 0 and d_curr <= 0:
            frac = d_prev / (d_prev - d_curr)
            return float(budgets[i - 1] + frac * (budgets[i] - budgets[i - 1]))
    return None


def compute_heron_calibrated_check():
    _verify_readout_confusion_identity()
    t0 = time.time()
    circuits_20, _ = get_preregistered_circuits(n_circuits=20, base_seed=1000)

    arm_all, cross_all, slope_all = [], [], []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for ar, cr, sr in pool.map(_worker_heron_calibrated, circuits_20):
            arm_all.extend(ar)
            cross_all.extend(cr)
            slope_all.extend(sr)

    arm_df = pd.DataFrame(arm_all, columns=["readout_mode", "budget", "arm", "method", "circuit_id", "seed", "error"])
    cross_df = pd.DataFrame(cross_all, columns=["readout_mode", "budget", "method", "circuit_id", "seed", "error"])
    slope_df = pd.DataFrame(slope_all, columns=["readout_mode", "budget", "arm", "method", "circuit_id", "seed", "S_sel", "J_sel", "w1", "w_norm2"])
    slope_sum = (
        slope_df.groupby(["readout_mode", "budget", "arm", "method"])
        .agg(
            n_evals=("w1", "count"),
            mean_S=("S_sel", "mean"),
            mean_J=("J_sel", "mean"),
            mean_w1=("w1", "mean"),
            std_w1=("w1", "std"),
            mean_w_norm2=("w_norm2", "mean"),
        )
        .reset_index()
    )
    slope_csv = os.path.join(P3_DIR, "sim_heron_calibrated_slopes.csv")
    slope_sum.to_csv(slope_csv, index=False)

    summary_rows = []
    for (ro, B, arm), grp in arm_df.groupby(["readout_mode", "budget", "arm"]):
        pl_mat = grp[grp["method"] == "plain"].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
        raw_mat = grp[grp["method"] == "unmitigated"].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
        pl_c = np.sqrt(np.mean(pl_mat ** 2, axis=1))
        raw_c = np.sqrt(np.mean(raw_mat ** 2, axis=1))
        for m in ("unmitigated", "plain", "zne_cnot", "insertion_basepaper"):
            m_mat = grp[grp["method"] == m].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
            st = cluster_boot_ci_matrix(m_mat, n_boot=2000, seed=42)
            m_c = np.sqrt(np.mean(m_mat ** 2, axis=1))
            d_pl = m_c - pl_c
            d_raw = m_c - raw_c
            p_vs_pl = 1.0 if np.allclose(d_pl, 0.0) else float(wilcoxon(d_pl, zero_method="wilcox", alternative="two-sided").pvalue)
            p_vs_raw = 1.0 if np.allclose(d_raw, 0.0) else float(wilcoxon(d_raw, zero_method="wilcox", alternative="two-sided").pvalue)
            summary_rows.append({
                "readout_mode": ro, "budget": int(B), "arm": arm, "method": m,
                **st,
                "delta_vs_plain": float(np.mean(d_pl)), "p_raw_vs_plain": p_vs_pl,
                "delta_vs_unmitigated": float(np.mean(d_raw)), "p_raw_vs_unmitigated": p_vs_raw,
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df["p_holm_vs_plain_m6"] = np.nan
    sum_df["p_holm_vs_plain_m12"] = np.nan
    for ro in ("readout_free", "readout_noisy"):
        for arm in ("arm_A_fixed_J2", "arm_C_val_refit"):
            mask_m6 = (
                (sum_df["readout_mode"] == ro)
                & (sum_df["arm"] == arm)
                & (sum_df["budget"] >= 30000)
                & (sum_df["method"].isin(["zne_cnot", "insertion_basepaper"]))
            )
            if mask_m6.sum() == 6:
                sum_df.loc[mask_m6, "p_holm_vs_plain_m6"] = monotone_holm(sum_df.loc[mask_m6, "p_raw_vs_plain"].values)
        mask_m12 = (
            (sum_df["readout_mode"] == ro)
            & (sum_df["budget"] >= 30000)
            & (sum_df["method"].isin(["zne_cnot", "insertion_basepaper"]))
        )
        if mask_m12.sum() == 12:
            sum_df.loc[mask_m12, "p_holm_vs_plain_m12"] = monotone_holm(sum_df.loc[mask_m12, "p_raw_vs_plain"].values)

    out_csv = os.path.join(P3_DIR, "sim_heron_calibrated_check.csv")
    sum_df.to_csv(out_csv, index=False)

    # Crossover B*_emp for Arm A J=2 vs Plain
    dense_b = sorted(cross_df["budget"].unique())
    cx_out = {"r_avg_2q": 0.0025, "eps_ro": 0.01702880859375, "n_circuits": 20, "n_seeds": 20, "crossovers": {}}
    rng_b = np.random.default_rng(42)
    for ro in ("readout_free", "readout_noisy"):
        cx_out["crossovers"][ro] = {}
        piv = {}
        for m in ("plain", "zne_cnot", "insertion_basepaper"):
            sub = cross_df[(cross_df["readout_mode"] == ro) & (cross_df["method"] == m)]
            piv[m] = np.stack([
                sub[sub["budget"] == b].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values ** 2
                for b in dense_b
            ], axis=0)
        mse_pl = np.mean(piv["plain"], axis=(1, 2))
        for fm in ("zne_cnot", "insertion_basepaper"):
            mse_f = np.mean(piv[fm], axis=(1, 2))
            bstar = _crossing_budget(dense_b, mse_pl, mse_f)
            boot_x, cens_hi = [], 0
            for _ in range(2000):
                ci = rng_b.integers(0, 20, size=20)
                si = rng_b.integers(0, 20, size=(20, 20))
                pb = np.array([piv["plain"][bi][ci[:, None], si] for bi in range(len(dense_b))])
                fb = np.array([piv[fm][bi][ci[:, None], si] for bi in range(len(dense_b))])
                bx = _crossing_budget(dense_b, np.mean(pb, axis=(1, 2)), np.mean(fb, axis=(1, 2)))
                if bx is not None:
                    boot_x.append(bx)
                elif np.mean(fb[-1]) > np.mean(pb[-1]):
                    cens_hi += 1
                    boot_x.append(400001.0)
            cx_out["crossovers"][ro][fm] = {
                "B_star_empirical": bstar,
                "ci_lo": float(np.percentile(boot_x, 2.5)) if boot_x else None,
                "ci_hi": float(np.percentile(boot_x, 97.5)) if boot_x else None,
                "pct_gt_400k": 100.0 * cens_hi / max(1, len(boot_x)),
                "rmse_plain_400k": float(np.sqrt(mse_pl[-1])),
                "rmse_folded_400k": float(np.sqrt(mse_f[-1])),
            }

    out_json = os.path.join(P3_DIR, "sim_heron_calibrated_summary.json")
    with open(out_json, "w") as f:
        json.dump(cx_out, f, indent=2)

    print(f"[WROTE] {out_csv} & {out_json} in {time.time()-t0:.2f}s")
    print(sum_df[sum_df["arm"] == "arm_C_val_refit"][["readout_mode", "budget", "method", "rmse", "rmse_ci_lo", "rmse_ci_hi", "p_raw_vs_plain", "p_raw_vs_unmitigated"]].to_string(index=False))
    print(json.dumps(cx_out, indent=2))


def main():
    compute_unmitigated_baselines()
    compute_m3_powerlaw_and_lowbudget()
    compute_mode3_and_ablation_holm()
    compute_heron_calibrated_check()


if __name__ == "__main__":
    main()
