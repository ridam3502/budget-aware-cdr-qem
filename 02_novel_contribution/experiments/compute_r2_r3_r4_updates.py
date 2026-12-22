#!/usr/bin/env python3
"""
Round 2 Statistical Supplements (R2, R3, R4):
1. R2: Dense multi-budget M3 crossover fit (>=5 budgets & target-variance-constrained model),
       held-out comparison against Constant and Power-Law (a + b * B^(-c)) null baselines,
       two-stage cluster bootstrap 95% CI for empirical crossover B*_emp,
       and exact paired Wilcoxon tests of Arm A (J=2) vs Plain at {30k, 50k, 100k, 200k}.
2. R3: Equal-size 6-point grid Oracle (J=1 Plain vs J=2 folded over LAMBDA_GRID) and
       nested-grid monotone Oracle across the exact 30x30 Phase 3 simulator ensemble,
       plus unbiased Validation Tax (B - E, C - E) under both Oracle definitions.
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

from library_QEM import generate_clifford, circuit_3_CNOT_individual
from phase3_circuit_generator import get_preregistered_circuits
from fast_density_engine import FastDensitySimulator, sample_expval
from selection_protocols import LAMBDA_GRID, fit_ridge_model, evaluate_all_arms_at_budget
from run_phase3_benchmark import build_exact_cache_for_seed, sample_crn_cache_from_exact


def monotone_holm_bonferroni(p_values):
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, p_adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


OUT_DIR = os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark")


def _worker_r2_r3(c_info):
    c_id = c_info["circuit_id"]
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    g, w, a = target_circuit
    p_pl = 0.075
    sim3 = FastDensitySimulator(3)

    S_pool = 400
    S_folded_max = 200
    N_std = 1000

    # Budgets for M3 & Arm A tests
    budgets_dense = (15000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 200000, 300000, 400000)
    budgets_p3 = (10000, 30000, 100000, 200000)
    methods_p3 = ("plain", "geometric", "zne_cnot", "insertion_basepaper")

    m3_rows = []
    oracle_rows = []

    for s in range(1, 31):
        rng_seed = s + c_id * 1000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_pool)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])

        # Exact cache matching Phase 3 for R3 (first 200 train, J_max=7)
        ex_p3 = build_exact_cache_for_seed(tr_set[:200], target_circuit, p_cnot=p_pl, J_max=7, S_max_folded=100, include_ablation_maps=False)
        shot_rng_p3 = np.random.default_rng(rng_seed)
        cache_p3 = sample_crn_cache_from_exact(ex_p3, N=N_std, shot_rng=shot_rng_p3, J_max=7, S_max_folded=100)

        # ---- R3: Equal-Grid Oracle & Nested-Grid Oracle (Mode I) ----
        for B in budgets_p3:
            # 1) Equal-grid 6-point Oracle: J=1 for plain, J=2 (or fallback J=1 at 10k) for folded over LAMBDA_GRID
            # 2) Nested-grid Oracle (shared S_sub ladder capped at S_max(B, J), J=1 for plain, J in {1,2} for folded)
            nested_S_ladder = [10, 14, 19, 29, 39, 49, 65, 99, 132, 199]
            for m in methods_p3:
                tr_m, tgt_m = cache_p3[m]
                if m == "plain":
                    S_max = min(200, (B // N_std) - 1)
                    # Equal-grid (fixed J=1, max S_max, 6 lambdas)
                    best_eq = float("inf")
                    for lam in LAMBDA_GRID:
                        w_fit = fit_ridge_model(tr_m[:S_max, :2], y_tr[:S_max], lam)
                        pred = float(np.clip(float(tgt_m[:2] @ w_fit), -1.0, 1.0))
                        best_eq = min(best_eq, abs(y_ideal - pred))
                    # Nested-grid (all S_sub in ladder <= S_max, including S_max at 10k where S_max=9)
                    s_opts = [sv for sv in nested_S_ladder if sv <= S_max]
                    if S_max not in s_opts and S_max >= 5:
                        s_opts.append(S_max)
                    best_nest = float("inf")
                    for sv in s_opts:
                        for lam in LAMBDA_GRID:
                            w_fit = fit_ridge_model(tr_m[:sv, :2], y_tr[:sv], lam)
                            pred = float(np.clip(float(tgt_m[:2] @ w_fit), -1.0, 1.0))
                            best_nest = min(best_nest, abs(y_ideal - pred))
                    oracle_rows.append((B, m, c_id, s, best_eq, best_nest))
                else:
                    S_j2 = min(100, (B // (2 * N_std)) - 1)
                    J_use = 2 if S_j2 >= 10 else 1
                    S_use = S_j2 if J_use == 2 else min(200, (B // N_std) - 1)
                    tr_u = cache_p3["plain"][0] if J_use == 1 else tr_m
                    tgt_u = cache_p3["plain"][1] if J_use == 1 else tgt_m
                    dim_u = J_use + 1
                    best_eq = float("inf")
                    for lam in LAMBDA_GRID:
                        w_fit = fit_ridge_model(tr_u[:S_use, :dim_u], y_tr[:S_use], lam)
                        pred = float(np.clip(float(tgt_u[:dim_u] @ w_fit), -1.0, 1.0))
                        best_eq = min(best_eq, abs(y_ideal - pred))

                    # Nested grid with J in {1, 2} strictly monotone nested over S ladder:
                    best_nest = float("inf")
                    # Always include nested J=1 options up to S_max_p
                    S_max_p = min(200, (B // N_std) - 1)
                    sp_opts = [sv for sv in nested_S_ladder if sv <= S_max_p]
                    if S_max_p >= 5 and S_max_p < 10:
                        sp_opts.append(S_max_p)
                    for sv in sp_opts:
                        for lam in LAMBDA_GRID:
                            w_fit = fit_ridge_model(cache_p3["plain"][0][:sv, :2], y_tr[:sv], lam)
                            pred = float(np.clip(float(cache_p3["plain"][1][:2] @ w_fit), -1.0, 1.0))
                            best_nest = min(best_nest, abs(y_ideal - pred))
                    if S_j2 >= 10:
                        sf_opts = [sv for sv in nested_S_ladder if 10 <= sv <= S_j2]
                        for sv in sf_opts:
                            for lam in LAMBDA_GRID:
                                w_fit = fit_ridge_model(tr_m[:sv, :3], y_tr[:sv], lam)
                                pred = float(np.clip(float(tgt_m[:3] @ w_fit), -1.0, 1.0))
                                best_nest = min(best_nest, abs(y_ideal - pred))
                    oracle_rows.append((B, m, c_id, s, best_eq, best_nest))

        # ---- R2: Extended M3 & Arm A tests ----
        ex_u_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_u_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)

        ex_zne_j2_tr = np.zeros(S_folded_max)
        ex_ins_j2_tr = np.zeros(S_folded_max)
        for idx in range(S_folded_max):
            fg, fw, fa = circuit_3_CNOT_individual(tr_set[idx], w, a, rep=1)
            ex_zne_j2_tr[idx] = sim3.exact_expval(fg, fw, fa, p_cnot=p_pl)
            mid = int(np.floor(len(tr_set[idx]) / 2))
            ng = np.concatenate([tr_set[idx][:mid], np.array([1], dtype=tr_set[idx].dtype), tr_set[idx][mid:]])
            nw0 = list(w[0][:mid]) + [1] + list(w[0][mid:])
            nw1 = list(w[1][:mid]) + [2] + list(w[1][mid:])
            na = np.concatenate([a[:mid], np.array([np.pi / 8.0]), a[mid:]])
            ex_ins_j2_tr[idx] = sim3.exact_expval(ng, [nw0, nw1], na, p_cnot=p_pl)

        fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=1)
        ex_zne_j2_tgt = sim3.exact_expval(fg_t, fw_t, fa_t, p_cnot=p_pl)
        mid_t = int(np.floor(len(g) / 2))
        ng_t = np.concatenate([g[:mid_t], np.array([1], dtype=g.dtype), g[mid_t:]])
        nw0_t = list(w[0][:mid_t]) + [1] + list(w[0][mid_t:])
        nw1_t = list(w[1][:mid_t]) + [2] + list(w[1][mid_t:])
        na_t = np.concatenate([a[:mid_t], np.array([np.pi / 8.0]), a[mid_t:]])
        ex_ins_j2_tgt = sim3.exact_expval(ng_t, [nw0_t, nw1_t], na_t, p_cnot=p_pl)

        for N in (250, 500, 1000, 2000):
            srng = np.random.default_rng(rng_seed + 700000 + N)
            u_tr = np.array([sample_expval(ev, N, srng) for ev in ex_u_tr])
            u_tgt = sample_expval(ex_u_tgt, N, srng)
            zne_tr = np.column_stack([np.ones(S_folded_max), u_tr[:S_folded_max], np.array([sample_expval(ev, N, srng) for ev in ex_zne_j2_tr])])
            zne_tgt = np.array([1.0, u_tgt, sample_expval(ex_zne_j2_tgt, N, srng)])
            ins_tr = np.column_stack([np.ones(S_folded_max), u_tr[:S_folded_max], np.array([sample_expval(ev, N, srng) for ev in ex_ins_j2_tr])])
            ins_tgt = np.array([1.0, u_tgt, sample_expval(ex_ins_j2_tgt, N, srng)])
            pl_tr = np.column_stack([np.ones(S_pool), u_tr])
            pl_tgt = np.array([1.0, u_tgt])

            # Target binomial variance proxies 1 - f^2
            var_u_t = max(0.0, 1.0 - float(u_tgt ** 2))
            var_z_t = max(0.0, 1.0 - float(zne_tgt[2] ** 2))
            var_i_t = max(0.0, 1.0 - float(ins_tgt[2] ** 2))

            b_list = budgets_dense if N == 1000 else (30000, 100000)
            for B in b_list:
                S1 = (B // N) - 1
                S2 = (B // (2 * N)) - 1
                if S1 <= S_pool and S2 >= 6 and S2 <= S_folded_max:
                    w1 = fit_ridge_model(pl_tr[:S1], y_tr[:S1], 1e-3)
                    e1 = abs(y_ideal - float(np.clip(float(w1 @ pl_tgt), -1.0, 1.0)))
                    e1_raw = abs(y_ideal - float(w1 @ pl_tgt))
                    tv1 = (w1[1] ** 2) * var_u_t

                    w2z = fit_ridge_model(zne_tr[:S2], y_tr[:S2], 1e-3)
                    e2z = abs(y_ideal - float(np.clip(float(w2z @ zne_tgt), -1.0, 1.0)))
                    e2z_raw = abs(y_ideal - float(w2z @ zne_tgt))
                    tv2z = (w2z[1] ** 2) * var_u_t + (w2z[2] ** 2) * var_z_t

                    w2i = fit_ridge_model(ins_tr[:S2], y_tr[:S2], 1e-3)
                    e2i = abs(y_ideal - float(np.clip(float(w2i @ ins_tgt), -1.0, 1.0)))
                    e2i_raw = abs(y_ideal - float(w2i @ ins_tgt))
                    tv2i = (w2i[1] ** 2) * var_u_t + (w2i[2] ** 2) * var_i_t

                    m3_rows.append((B, N, "plain", 1, S1, c_id, s, e1 ** 2, float(np.sum(w1[1:] ** 2)), tv1, e1_raw ** 2))
                    m3_rows.append((B, N, "zne_cnot", 2, S2, c_id, s, e2z ** 2, float(np.sum(w2z[1:] ** 2)), tv2z, e2z_raw ** 2))
                    m3_rows.append((B, N, "insertion_basepaper", 2, S2, c_id, s, e2i ** 2, float(np.sum(w2i[1:] ** 2)), tv2i, e2i_raw ** 2))

    return m3_rows, oracle_rows


def _crossing_budget(budgets, mse_plain, mse_folded):
    for i in range(1, len(budgets)):
        d_prev = mse_folded[i - 1] - mse_plain[i - 1]
        d_curr = mse_folded[i] - mse_plain[i]
        if d_prev > 0 and d_curr <= 0:
            frac = d_prev / (d_prev - d_curr)
            return float(budgets[i - 1] + frac * (budgets[i] - budgets[i - 1]))
    return None


def analyze_r2_and_r3(m3_df: pd.DataFrame, or_df: pd.DataFrame):
    # ---- 1. R2 Analysis ----
    # Note: DoF_Strict starts folded J=2 at B >= 20k? Actually B=20k has S2=9 (<10), B=30k has S2=14 (>=10).
    # Keep dense N=1000 curve across B >= 15k for crossover & out-of-sample checks:
    fit_budgets = [20000, 30000, 100000, 200000, 300000]  # 5 budgets (5x more DF than before!)
    held_budgets = [15000, 40000, 50000, 75000, 150000, 400000]  # 6 held-out budgets!

    agg = m3_df.groupby(["method", "J", "budget", "N", "S"]).agg(
        mse=("sq_error_raw", "mean"),
        mse_clip=("sq_error", "mean"),
        w_norm2=("w_norm2", "mean"),
        targ_var=("targ_var", "mean"),
    ).reset_index()

    r2_out = {
        "fit_budgets": fit_budgets,
        "heldout_budgets": held_budgets,
        "models": {},
        "crossovers": {},
        "arm_A_paired_tests": [],
    }

    # Exact fit of:
    #   (A) Eq. (9) 3-parameter fit across fit_budgets x N in {500, 1000} (and N in {250, 2000} at 30k, 100k)
    #   (B) Eq. (9) 2-parameter target-variance-constrained fit (C_2 fixed using exact measured sum w_j^2 (1 - f_j^2) / N)
    #   (C) Null 1: Constant MSE/RMSE = mean on N=1000 fit_budgets
    #   (D) Null 2: 3-parameter power-law MSE(B) = a + b * (B/10000)^(-c) fitted on N=1000 fit_budgets
    fit_mask = (agg["budget"].isin(fit_budgets)) & (agg["N"].isin([250, 500, 1000, 2000]))
    fit_sub_all = agg[fit_mask]

    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        sf = fit_sub_all[fit_sub_all["method"] == m]
        # 3-param Eq. (9)
        def res_3p(p):
            b2, c1, c2 = p
            return (b2 + c1 * (sf["J"].values / sf["S"].values) + c2 * (sf["w_norm2"].values / sf["N"].values)) - sf["mse"].values
        fit_3p = least_squares(res_3p, x0=[0.01, 0.05, 1.0], bounds=(0.0, np.inf))
        b2_3, c1_3, c2_3 = [float(x) for x in fit_3p.x]

        # 2-param Eq. (9) with C2 exact from binomial shot noise sum_j w_j^2 (1 - f_j^2) / N:
        def res_2p(p):
            b2, c1 = p
            return (b2 + c1 * (sf["J"].values / sf["S"].values) + sf["targ_var"].values / sf["N"].values) - sf["mse"].values
        fit_2p = least_squares(res_2p, x0=[0.01, 0.05], bounds=(0.0, np.inf))
        b2_2, c1_2 = [float(x) for x in fit_2p.x]

        sub_n1k = agg[(agg["method"] == m) & (agg["N"] == 1000)].sort_values("budget")
        tr_1k = sub_n1k[sub_n1k["budget"].isin(fit_budgets)]
        ho_1k = sub_n1k[sub_n1k["budget"].isin(held_budgets)].copy()

        # Null 1: Constant RMSE
        const_mse = float(tr_1k["mse"].mean())
        const_rmse = float(np.sqrt(const_mse))

        # Null 2: Power law MSE(B) = a + b * (B / 10000)^(-c)
        x_tr = tr_1k["budget"].values / 10000.0
        y_tr_mse = tr_1k["mse"].values
        def res_pw(p):
            a_p, b_p, c_p = p
            return (a_p + b_p * (x_tr ** (-c_p))) - y_tr_mse
        fit_pw = least_squares(res_pw, x0=[0.01, 0.01, 1.0], bounds=([0.0, 0.0, 0.05], [1.0, 1.0, 5.0]))
        apw, bpw, cpw = [float(x) for x in fit_pw.x]

        obs_ho_rmse = np.sqrt(ho_1k["mse"].values)
        pred_3p_rmse = np.sqrt(b2_3 + c1_3 * (ho_1k["J"].values / ho_1k["S"].values) + c2_3 * (ho_1k["w_norm2"].values / 1000.0))
        pred_2p_rmse = np.sqrt(b2_2 + c1_2 * (ho_1k["J"].values / ho_1k["S"].values) + ho_1k["targ_var"].values / 1000.0)
        pred_const_rmse = np.full_like(obs_ho_rmse, const_rmse)
        pred_pw_rmse = np.sqrt(apw + bpw * ((ho_1k["budget"].values / 10000.0) ** (-cpw)))

        def rel_mape(p_arr):
            return float(np.mean(np.abs(p_arr - obs_ho_rmse) / obs_ho_rmse))
        def rmse_fit_err(p_arr):
            return float(np.sqrt(np.mean((p_arr - obs_ho_rmse) ** 2)))

        r2_out["models"][m] = {
            "J": int(sub_n1k["J"].iloc[0]),
            "n_fit_points": int(len(sf)),
            "params_3p": {"bias2": b2_3, "C1": c1_3, "C2": c2_3},
            "params_2p_var_constrained": {"bias2": b2_2, "C1": c1_2},
            "mean_w_norm2": float(sub_n1k["w_norm2"].mean()),
            "mean_targ_var": float(sub_n1k["targ_var"].mean()),
            "heldout_rel_err_eq9_3p": rel_mape(pred_3p_rmse),
            "heldout_rel_err_eq9_2p": rel_mape(pred_2p_rmse),
            "heldout_rel_err_null_const": rel_mape(pred_const_rmse),
            "heldout_rel_err_null_powerlaw": rel_mape(pred_pw_rmse),
            "heldout_rmse_loss_eq9_3p": rmse_fit_err(pred_3p_rmse),
            "heldout_rmse_loss_eq9_2p": rmse_fit_err(pred_2p_rmse),
            "heldout_rmse_loss_null_const": rmse_fit_err(pred_const_rmse),
            "heldout_rmse_loss_null_powerlaw": rmse_fit_err(pred_pw_rmse),
            "curve_N1000": [
                {
                    "budget": int(r["budget"]), "S": int(r["S"]),
                    "obs_mse": float(r["mse"]), "obs_rmse": float(np.sqrt(r["mse"])),
                    "obs_rmse_clip": float(np.sqrt(r["mse_clip"])),
                    "pred_mse": float(b2_3 + c1_3 * (r["J"] / r["S"]) + c2_3 * (r["w_norm2"] / 1000.0)),
                    "pred_rmse": float(np.sqrt(b2_3 + c1_3 * (r["J"] / r["S"]) + c2_3 * (r["w_norm2"] / 1000.0))),
                    "pred_rmse_2p": float(np.sqrt(b2_2 + c1_2 * (r["J"] / r["S"]) + r["targ_var"] / 1000.0)),
                }
                for _, r in sub_n1k.iterrows()
            ],
        }

    # Bootstrap B*_emp over circuits and seeds (2,000 replicates) + paired Wilcoxon tests Arm A vs Plain
    sub_1k = m3_df[m3_df["N"] == 1000]
    dense_b = sorted(sub_1k["budget"].unique())
    pivots = {}
    pivots_clip = {}
    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        pivots[m] = np.stack([
            sub_1k[(sub_1k["method"] == m) & (sub_1k["budget"] == b)].sort_values(["circuit_id", "seed"]).pivot(
                index="circuit_id", columns="seed", values="sq_error_raw"
            ).values
            for b in dense_b
        ], axis=0)  # (n_B, 30, 30)
        pivots_clip[m] = np.stack([
            sub_1k[(sub_1k["method"] == m) & (sub_1k["budget"] == b)].sort_values(["circuit_id", "seed"]).pivot(
                index="circuit_id", columns="seed", values="sq_error"
            ).values
            for b in dense_b
        ], axis=0)

    m_pl = r2_out["models"]["plain"]
    a_pl = m_pl["params_3p"]["bias2"] + m_pl["params_3p"]["C2"] * m_pl["mean_w_norm2"] / 1000.0
    sl_pl = m_pl["params_3p"]["C1"] * (1 ** 2) * 1000.0

    rng_boot = np.random.default_rng(42)
    for fm in ["zne_cnot", "insertion_basepaper"]:
        m_f = r2_out["models"][fm]
        a_f = m_f["params_3p"]["bias2"] + m_f["params_3p"]["C2"] * m_f["mean_w_norm2"] / 1000.0
        sl_f = m_f["params_3p"]["C1"] * (2 ** 2) * 1000.0
        b_star_pred = (sl_f - sl_pl) / (a_pl - a_f) if (a_pl > a_f and sl_f > sl_pl) else None

        # 2-param predicted B*
        a_pl_2 = m_pl["params_2p_var_constrained"]["bias2"] + m_pl["mean_targ_var"] / 1000.0
        sl_pl_2 = m_pl["params_2p_var_constrained"]["C1"] * 1000.0
        a_f_2 = m_f["params_2p_var_constrained"]["bias2"] + m_f["mean_targ_var"] / 1000.0
        sl_f_2 = m_f["params_2p_var_constrained"]["C1"] * 4 * 1000.0
        b_star_pred_2p = (sl_f_2 - sl_pl_2) / (a_pl_2 - a_f_2) if (a_pl_2 > a_f_2 and sl_f_2 > sl_pl_2) else None

        mse_pl_pts = np.mean(pivots["plain"], axis=(1, 2))
        mse_f_pts = np.mean(pivots[fm], axis=(1, 2))
        b_star_emp = _crossing_budget(dense_b, mse_pl_pts, mse_f_pts)

        boot_cross = []
        censored_high = 0
        for _ in range(2000):
            c_idx = rng_boot.integers(0, 30, size=30)
            s_idx = rng_boot.integers(0, 30, size=(30, 30))
            pl_b = np.array([pivots["plain"][bi][c_idx[:, None], s_idx] for bi in range(len(dense_b))])
            f_b = np.array([pivots[fm][bi][c_idx[:, None], s_idx] for bi in range(len(dense_b))])
            bx = _crossing_budget(dense_b, np.mean(pl_b, axis=(1, 2)), np.mean(f_b, axis=(1, 2)))
            if bx is not None:
                boot_cross.append(bx)
            else:
                # Never crossed up to 400k
                if np.mean(f_b[-1]) > np.mean(pl_b[-1]):
                    censored_high += 1
                    boot_cross.append(400001.0)
        lo_ci = float(np.percentile(boot_cross, 2.5)) if boot_cross else None
        hi_ci = float(np.percentile(boot_cross, 97.5)) if boot_cross else None

        r2_out["crossovers"][fm] = {
            "B_star_predicted_3p": float(b_star_pred) if b_star_pred is not None else None,
            "B_star_predicted_2p": float(b_star_pred_2p) if b_star_pred_2p is not None else None,
            "B_star_empirical": float(b_star_emp) if b_star_emp is not None else None,
            "B_star_emp_ci_lo": lo_ci,
            "B_star_emp_ci_hi": hi_ci,
            "n_boot_valid": len(boot_cross),
            "n_boot_censored_gt_400k": censored_high,
        }

    # Arm A (J=2) vs Plain paired Wilcoxon tests at {30k, 50k, 100k, 200k} (clipped RMSE matching Phase 3)
    arm_a_tests = []
    for fm in ["zne_cnot", "insertion_basepaper"]:
        p_raw_list = []
        rows_m = []
        for b in [30000, 50000, 100000, 200000]:
            bi = dense_b.index(b)
            rmse_p_c = np.sqrt(np.mean(pivots_clip["plain"][bi], axis=1))
            rmse_f_c = np.sqrt(np.mean(pivots_clip[fm][bi], axis=1))
            diff = rmse_f_c - rmse_p_c
            w_st, p_raw = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            p_raw_list.append(float(p_raw))
            rows_m.append({
                "method": fm, "budget": b,
                "rmse_plain": float(np.sqrt(np.mean(pivots_clip["plain"][bi]))),
                "rmse_armA_J2": float(np.sqrt(np.mean(pivots_clip[fm][bi]))),
                "mean_delta_rmse": float(np.mean(diff)),
                "cohen_d": float(np.mean(diff) / np.std(diff, ddof=1)),
                "wilcoxon_W": float(w_st),
                "p_raw": float(p_raw),
            })
        p_holm = monotone_holm_bonferroni(p_raw_list)
        for r, ph in zip(rows_m, p_holm):
            r["p_holm"] = ph
        arm_a_tests.extend(rows_m)
    r2_out["arm_A_paired_tests"] = arm_a_tests

    with open(os.path.join(OUT_DIR, "sim_m3_crossover_fit.json"), "w") as f:
        json.dump(r2_out, f, indent=2)
    pd.DataFrame(arm_a_tests).to_csv(os.path.join(OUT_DIR, "sim_armA_vs_plain_tests.csv"), index=False)

    # ---- 2. R3 Oracle & Validation Tax Analysis ----
    p3_sum = pd.read_csv(os.path.join(OUT_DIR, "phase3_summary_metrics.csv"))
    p3_m1 = p3_sum[p3_sum["mode"] == "mode_i_inclusive"]

    or_summary = []
    for (b, m), grp in or_df.groupby(["budget", "method"]):
        rmse_eq = float(np.sqrt(np.mean(grp["err_oracle_eq6"] ** 2)))
        rmse_nest = float(np.sqrt(np.mean(grp["err_oracle_nested"] ** 2)))
        # Lookup Arm B, Arm C, Arm F, and Arm E (full) from phase3_summary_metrics.csv
        def get_arm(arm_name):
            sub = p3_m1[(p3_m1["budget"] == b) & (p3_m1["arm"] == arm_name) & (p3_m1["method"] == m)]
            return float(sub["rmse"].iloc[0]) if len(sub) else float("nan")

        r_b = get_arm("arm_B_val_no_refit")
        r_c = get_arm("arm_C_val_refit")
        r_f = get_arm("arm_F_loocv_refit")
        r_e_full = get_arm("arm_E_oracle")
        or_summary.append({
            "budget": int(b), "method": m,
            "Arm_B_RMSE": r_b, "Arm_C_RMSE": r_c, "Arm_F_RMSE": r_f,
            "Arm_E_FullGrid_RMSE": r_e_full,
            "Arm_E_Equal6Pt_RMSE": rmse_eq,
            "Arm_E_NestedGrid_RMSE": rmse_nest,
            "Tax_BE_FullGrid": r_b - r_e_full,
            "Tax_BE_Equal6Pt": r_b - rmse_eq,
            "Tax_BE_Nested": r_b - rmse_nest,
            "Tax_CE_FullGrid": r_c - r_e_full,
            "Tax_CE_Equal6Pt": r_c - rmse_eq,
            "Tax_CE_Nested": r_c - rmse_nest,
        })
    or_sum_df = pd.DataFrame(or_summary).sort_values(["budget", "method"])
    or_sum_df.to_csv(os.path.join(OUT_DIR, "sim_oracle_grid_audit.csv"), index=False)

    print("\n=== R2 MODEL COMPARISON (Held-Out RMSE Rel Err %) ===")
    for m, d in r2_out["models"].items():
        print(f"  {m:20s}: Eq9-3p={100*d['heldout_rel_err_eq9_3p']:.2f}%, Eq9-2p={100*d['heldout_rel_err_eq9_2p']:.2f}%, Const={100*d['heldout_rel_err_null_const']:.2f}%, PowerLaw={100*d['heldout_rel_err_null_powerlaw']:.2f}%")
    print("\n=== R2 CROSSOVERS (with 95% Bootstrap CI) ===")
    print(json.dumps(r2_out["crossovers"], indent=2))
    print("\n=== R2 ARM A (J=2) vs PLAIN PAIRED TESTS ===")
    print(pd.DataFrame(arm_a_tests).to_string(index=False))
    print("\n=== R3 ORACLE GRID & TAX COMPARISON (Mode I) ===")
    print(or_sum_df.to_string(index=False))


def main():
    t0 = time.time()
    circuits_3q, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)
    m3_all, or_all = [], []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for m3_r, or_r in pool.map(_worker_r2_r3, circuits_3q):
            m3_all.extend(m3_r)
            or_all.extend(or_r)

    m3_df = pd.DataFrame(m3_all, columns=["budget", "N", "method", "J", "S", "circuit_id", "seed", "sq_error", "w_norm2", "targ_var", "sq_error_raw"])
    or_df = pd.DataFrame(or_all, columns=["budget", "method", "circuit_id", "seed", "err_oracle_eq6", "err_oracle_nested"])
    analyze_r2_and_r3(m3_df, or_df)
    print(f"\n[DONE] R2 & R3 completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
