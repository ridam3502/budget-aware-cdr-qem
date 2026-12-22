#!/usr/bin/env python3
"""
Phase 2 Round-2 Computational Supplements (Zero-QPU, Local Multi-Core Classical)
================================================================================
Generates verified CSV/JSON artifacts for:
1. M2b: Arm A (J=2) & Plain (J=1) apples-to-apples reconciliation between
   phase3_results (S_pool=200, rng_seed) and compute_r2/nsweep (S_pool=400, rng_seed+701000).
2. M5b: Exact 11 fitted (B, N) points and 6 held-out points; refit comparing:
   (i)   MSE = bias^2 + C1*(J/S) + C2*(J/N)
   (ii)  MSE = bias^2 + C1*(J/S) + C2*(||w_{1:J}||^2/N)  (+ 2p variance-constrained)
   (iii) MSE = bias^2 + C1*(J/S) + C2*(||w_{1:J}||^2/N) + C3/N  (EIV attenuation-bias term)
3. M4a: Crossover budget B*_emp + 95% cluster-bootstrap CIs at:
   - n=3, p_CNOT=0.02 (p_PL=0.015) [30x30]
   - n=5, p_CNOT=0.10 (p_PL=0.075) [20x20]
   - n=5, p_CNOT=0.02 (p_PL=0.015) [20x20]
4. M4b: Budget-optimal Plain (S*, N_target*) under S*N_cal + N_target <= B (Arm C vs Oracle)
   plus exact Mode III total-shot disparity audit ((S_m+1)JN vs (S_m+J)N).
5. M2d, m1, m5, M5a, M6c, and Sim-vs-QPU CNOT folding schedule metadata/CSV extraction.
"""

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE_DIR, "01_base_paper", "scripts"))
sys.path.insert(0, os.path.join(BASE_DIR, "02_novel_contribution", "experiments"))
sys.path.insert(0, os.path.join(BASE_DIR, "02_novel_contribution", "qpu"))

from library_QEM import generate_clifford, circuit_3_CNOT_individual  # noqa: E402
from phase3_circuit_generator import get_preregistered_circuits  # noqa: E402
from fast_density_engine import FastDensitySimulator, sample_expval, verify_fast_engine_against_pennylane  # noqa: E402
from selection_protocols import LAMBDA_GRID, fit_ridge_model  # noqa: E402
from run_phase3_benchmark import build_exact_cache_for_seed, sample_crn_cache_from_exact  # noqa: E402
from run_m11_m3_extensions import generate_5q_circuits  # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "02_novel_contribution", "results", "phase3_statistical_benchmark")
SIM_EXP_DIR = os.path.join(BASE_DIR, "02_novel_contribution", "results")
QPU_DIR = os.path.join(BASE_DIR, "02_novel_contribution", "qpu", "results")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints_p2")


def monotone_holm(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=float)
    run_max = 0.0
    for r, idx in enumerate(order):
        run_max = max(run_max, min(1.0, (m - r) * p_values[idx]))
        adj[idx] = run_max
    return adj.tolist()


def _crossing_budget(budgets: List[int], mse_plain: np.ndarray, mse_folded: np.ndarray):
    for i in range(1, len(budgets)):
        d_prev = float(mse_folded[i - 1] - mse_plain[i - 1])
        d_curr = float(mse_folded[i] - mse_plain[i])
        if d_prev > 0 and d_curr <= 0:
            frac = d_prev / (d_prev - d_curr)
            return float(budgets[i - 1] + frac * (budgets[i] - budgets[i - 1]))
    return None


def _bootstrap_crossing(budgets: List[int], mat_plain_sq: np.ndarray, mat_fold_sq: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_b, n_c, n_s = mat_plain_sq.shape
    pt = _crossing_budget(budgets, np.mean(mat_plain_sq, axis=(1, 2)), np.mean(mat_fold_sq, axis=(1, 2)))
    vals = []
    cens_hi = 0
    cens_lo = 0
    hi_cap = float(budgets[-1] + 1)
    lo_cap = float(budgets[0])
    for _ in range(n_boot):
        c_i = rng.integers(0, n_c, size=n_c)
        s_i = rng.integers(0, n_s, size=(n_c, n_s))
        mp_b = np.array([mat_plain_sq[bi][c_i[:, None], s_i] for bi in range(n_b)])
        mf_b = np.array([mat_fold_sq[bi][c_i[:, None], s_i] for bi in range(n_b)])
        m_pl = np.mean(mp_b, axis=(1, 2))
        m_fl = np.mean(mf_b, axis=(1, 2))
        bx = _crossing_budget(budgets, m_pl, m_fl)
        if bx is not None:
            vals.append(bx)
        elif m_fl[-1] > m_pl[-1]:
            cens_hi += 1
            vals.append(hi_cap)
        elif m_fl[0] <= m_pl[0]:
            cens_lo += 1
            vals.append(lo_cap)
    return {
        "B_star_empirical": pt,
        "ci_lo": float(np.percentile(vals, 2.5)) if vals else None,
        "ci_hi": float(np.percentile(vals, 97.5)) if vals else None,
        "n_boot_valid": len(vals),
        "n_censored_high": cens_hi,
        "n_censored_low": cens_lo,
        "max_budget": int(budgets[-1]),
    }


# =====================================================================
# WORKER 1: M2b, M5b (exact 11+6 pts), and M4b (budget-optimal Plain) on n=3, p=0.075
# =====================================================================
def _worker_n3_p075(c_info: Dict[str, Any]):
    c_id = c_info["circuit_id"]
    ckpt = os.path.join(CKPT_DIR, f"n3_p075_c{c_id:02d}.npz")
    if os.path.exists(ckpt):
        data = np.load(ckpt, allow_pickle=True)
        return data["m2b_rows"].tolist(), data["m3_rows"].tolist(), data["opt_rows"].tolist()

    g, w, a = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    p_pl = 0.075
    sim3 = FastDensitySimulator(3)

    S_pool = 400
    S_folded_max = 200
    budgets_dense = (15000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 200000, 300000, 400000)

    m2b_rows = []
    m3_rows = []
    opt_rows = []

    for s in range(1, 31):
        rng_seed = s + c_id * 1000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_pool)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])
        ex_u_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_u_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)

        # J=2 exact features for ZNE-CNOT & 1D Insertion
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

        # (1) M2b: Exact apples-to-apples Phase3 CRN alignment (S_pool=200, S_folded_max=100, rng_seed) vs Extended (S_pool=400, rng_seed+701000)
        ex_p3 = build_exact_cache_for_seed(tr_set[:200], (g, w, a), p_cnot=p_pl, J_max=7, S_max_folded=100, include_ablation_maps=False)
        cache_p3 = sample_crn_cache_from_exact(ex_p3, N=1000, shot_rng=np.random.default_rng(rng_seed), J_max=7, S_max_folded=100)
        for B in (30000, 100000, 200000):
            S1 = min(200, (B // 1000) - 1)
            S2 = min(100, (B // 2000) - 1)
            for m_nm, S_m, dim_m in [("plain", S1, 2), ("zne_cnot", S2, 3), ("insertion_basepaper", S2, 3)]:
                tr_m, tgt_m = cache_p3[m_nm]
                wm = fit_ridge_model(tr_m[:S_m, :dim_m], y_tr[:S_m], 1e-3)
                pred_raw = float(wm @ tgt_m[:dim_m])
                pred_clp = float(np.clip(pred_raw, -1.0, 1.0))
                m2b_rows.append(("phase3_p200_crn", B, m_nm, c_id, s, abs(y_ideal - pred_raw), abs(y_ideal - pred_clp)))

        # (2) M5b: Dense M3 grid on S_pool=400, srng=rng_seed+700000+N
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

            var_u_t = max(0.0, 1.0 - float(u_tgt ** 2))
            var_z_t = max(0.0, 1.0 - float(zne_tgt[2] ** 2))
            var_i_t = max(0.0, 1.0 - float(ins_tgt[2] ** 2))

            b_list = budgets_dense if N == 1000 else (30000, 100000)
            for B in b_list:
                S1 = (B // N) - 1
                S2 = (B // (2 * N)) - 1
                if S1 <= S_pool and S2 >= 6 and S2 <= S_folded_max:
                    w1 = fit_ridge_model(pl_tr[:S1], y_tr[:S1], 1e-3)
                    e1_raw = abs(y_ideal - float(w1 @ pl_tgt))
                    e1_clp = abs(y_ideal - float(np.clip(float(w1 @ pl_tgt), -1.0, 1.0)))
                    tv1 = (w1[1] ** 2) * var_u_t

                    w2z = fit_ridge_model(zne_tr[:S2], y_tr[:S2], 1e-3)
                    e2z_raw = abs(y_ideal - float(w2z @ zne_tgt))
                    e2z_clp = abs(y_ideal - float(np.clip(float(w2z @ zne_tgt), -1.0, 1.0)))
                    tv2z = (w2z[1] ** 2) * var_u_t + (w2z[2] ** 2) * var_z_t

                    w2i = fit_ridge_model(ins_tr[:S2], y_tr[:S2], 1e-3)
                    e2i_raw = abs(y_ideal - float(w2i @ ins_tgt))
                    e2i_clp = abs(y_ideal - float(np.clip(float(w2i @ ins_tgt), -1.0, 1.0)))
                    tv2i = (w2i[1] ** 2) * var_u_t + (w2i[2] ** 2) * var_i_t

                    m3_rows.append((B, N, "plain", 1, S1, c_id, s, e1_clp ** 2, float(np.sum(w1[1:] ** 2)), tv1, e1_raw ** 2))
                    m3_rows.append((B, N, "zne_cnot", 2, S2, c_id, s, e2z_clp ** 2, float(np.sum(w2z[1:] ** 2)), tv2z, e2z_raw ** 2))
                    m3_rows.append((B, N, "insertion_basepaper", 2, S2, c_id, s, e2i_clp ** 2, float(np.sum(w2i[1:] ** 2)), tv2i, e2i_raw ** 2))

                    if N == 1000 and B in (30000, 100000, 200000):
                        m2b_rows.append(("ext_p400_r701", B, "plain", c_id, s, e1_raw, e1_clp))
                        m2b_rows.append(("ext_p400_r701", B, "zne_cnot", c_id, s, e2z_raw, e2z_clp))
                        m2b_rows.append(("ext_p400_r701", B, "insertion_basepaper", c_id, s, e2i_raw, e2i_clp))

        # (3) M4b: Budget-optimal Plain (S*, N_target*) under S * N_cal + N_target <= B
        # Pre-draw shot banks once per N_cal & N_target using seed offset 800000
        opt_rng = np.random.default_rng(rng_seed + 800000)
        cal_bank = {}
        for N_cal in (250, 500, 1000):
            cal_bank[N_cal] = np.array([sample_expval(ev, N_cal, opt_rng) for ev in ex_u_tr])
        tgt_bank = {}
        for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000):
            tgt_bank[N_tgt] = sample_expval(ex_u_tgt, N_tgt, opt_rng)

        for B in (30000, 100000, 200000):
            # Baseline fixed N=1000, S=(B//1000)-1, lam selected by 80/20 CV (Arm C) and Fixed lam=1e-3
            S_std = min(S_pool, (B // 1000) - 1)
            X_std = np.column_stack([np.ones(S_std), cal_bank[1000][:S_std]])
            f_std = np.array([1.0, tgt_bank[1000]])
            w_std = fit_ridge_model(X_std, y_tr[:S_std], 1e-3)
            err_std = abs(y_ideal - float(np.clip(float(w_std @ f_std), -1.0, 1.0)))

            # Autonomous (N_cal, N_target, lam) selection minimizing 80/20 validation MSE
            # Notice: validation MAE/MSE uses training set; scale target shots heuristically or via Arm C over (N_cal, lam) + theoretical target shot alloc N_tgt*
            best_val_c = float("inf")
            best_oracle = float("inf")
            err_alloc_cv = err_std
            best_cfg_cv = (S_std, 1000, 1000)
            best_cfg_or = (S_std, 1000, 1000)
            for N_cal in (250, 500, 1000):
                for N_tgt in (500, 1000, 2000, 4000, 8000, 16000, 32000):
                    if N_tgt > B // 2:
                        continue
                    S_cand = min(S_pool, (B - N_tgt) // N_cal)
                    if S_cand < 10:
                        continue
                    X_c = np.column_stack([np.ones(S_cand), cal_bank[N_cal][:S_cand]])
                    f_c = np.array([1.0, tgt_bank[N_tgt]])
                    s_tr = max(2, int(np.floor(0.8 * S_cand)))
                    for lam in LAMBDA_GRID:
                        w_full = fit_ridge_model(X_c, y_tr[:S_cand], lam)
                        pred = float(np.clip(float(w_full @ f_c), -1.0, 1.0))
                        e_or = abs(y_ideal - pred)
                        if e_or < best_oracle:
                            best_oracle = e_or
                            best_cfg_or = (S_cand, N_cal, N_tgt)
                        w_sub = fit_ridge_model(X_c[:s_tr], y_tr[:s_tr], lam)
                        # Analytical excess variance + target shot noise proxy on 80/20 val MSE:
                        # Combine measured val MSE with estimated target shot variance w1^2*(1 - f^2)/N_tgt
                        val_mse = float(np.mean((X_c[s_tr:] @ w_sub - y_tr[s_tr:S_cand]) ** 2))
                        targ_proxy = (float(w_sub[1]) ** 2) * max(0.0, 1.0 - tgt_bank[N_tgt] ** 2) / float(N_tgt)
                        # Note: val_mse includes irreducible E[val_err^2] ~ bias^2 + sigma_cal^2 + sigma_y; subtract 1-sample target var approx or use total proxy
                        score = val_mse + targ_proxy
                        if score < best_val_c:
                            best_val_c = score
                            err_alloc_cv = e_or
                            best_cfg_cv = (S_cand, N_cal, N_tgt)

            opt_rows.append((B, c_id, s, err_std, err_alloc_cv, best_oracle,
                             best_cfg_cv[0], best_cfg_cv[1], best_cfg_cv[2],
                             best_cfg_or[0], best_cfg_or[1], best_cfg_or[2]))

    np.savez_compressed(ckpt, m2b_rows=np.array(m2b_rows, dtype=object), m3_rows=np.array(m3_rows, dtype=object), opt_rows=np.array(opt_rows, dtype=object))
    return m2b_rows, m3_rows, opt_rows


# =====================================================================
# WORKER 2: M4a Dense Crossover (n=3 p_PL=0.015, n=5 p_PL=0.075, n=5 p_PL=0.015)
# =====================================================================
def _worker_m4a_crossover(args):
    n_q, p_pl, c_info = args
    c_id = c_info["circuit_id"]
    ckpt = os.path.join(CKPT_DIR, f"m4a_n{n_q}_p{int(round(p_pl*1000)):03d}_c{c_id:02d}.npz")
    budgets_m4a = (15000, 20000, 30000, 40000, 50000, 60000, 75000, 100000, 150000, 200000)
    if os.path.exists(ckpt):
        return np.load(ckpt, allow_pickle=True)["rows"].tolist()

    g, w, a = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    sim = FastDensitySimulator(n_q)
    n_seeds = 30 if n_q == 3 else 20
    S_pool, S_folded = 200, 100
    N = 1000

    rows = []
    for s in range(1, n_seeds + 1):
        rng_seed = s + c_id * 1000 + int(round(p_pl * 100000)) + 900000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_pool)]
        y_tr = np.array([sim.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])
        ex_u_tr = np.array([sim.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_u_tgt = sim.exact_expval(g, w, a, p_cnot=p_pl)

        ex_z_tr = np.zeros(S_folded)
        ex_i_tr = np.zeros(S_folded)
        for idx in range(S_folded):
            fg, fw, fa = circuit_3_CNOT_individual(tr_set[idx], w, a, rep=1)
            ex_z_tr[idx] = sim.exact_expval(fg, fw, fa, p_cnot=p_pl)
            mid = int(np.floor(len(tr_set[idx]) / 2))
            ng = np.concatenate([tr_set[idx][:mid], np.array([1], dtype=tr_set[idx].dtype), tr_set[idx][mid:]])
            nw0 = list(w[0][:mid]) + [1] + list(w[0][mid:])
            nw1 = list(w[1][:mid]) + [((2) if n_q == 3 else (1 + 1) % n_q)] + list(w[1][mid:])
            # Match run_m11_m3_extensions / feature_maps convention (wire 1 primary, dummy wire 2 % n_q)
            nw1 = list(w[1][:mid]) + [2 % n_q] + list(w[1][mid:])
            na = np.concatenate([a[:mid], np.array([np.pi / 8.0]), a[mid:]])
            ex_i_tr[idx] = sim.exact_expval(ng, [nw0, nw1], na, p_cnot=p_pl)

        fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=1)
        ex_z_tgt = sim.exact_expval(fg_t, fw_t, fa_t, p_cnot=p_pl)
        mid_t = int(np.floor(len(g) / 2))
        ng_t = np.concatenate([g[:mid_t], np.array([1], dtype=g.dtype), g[mid_t:]])
        nw0_t = list(w[0][:mid_t]) + [1] + list(w[0][mid_t:])
        nw1_t = list(w[1][:mid_t]) + [2 % n_q] + list(w[1][mid_t:])
        na_t = np.concatenate([a[:mid_t], np.array([np.pi / 8.0]), a[mid_t:]])
        ex_i_tgt = sim.exact_expval(ng_t, [nw0_t, nw1_t], na_t, p_cnot=p_pl)

        srng = np.random.default_rng(rng_seed)
        u_tr = np.array([sample_expval(ev, N, srng) for ev in ex_u_tr])
        u_tgt = sample_expval(ex_u_tgt, N, srng)
        pl_tr = np.column_stack([np.ones(S_pool), u_tr])
        pl_tgt = np.array([1.0, u_tgt])
        z_tr = np.column_stack([np.ones(S_folded), u_tr[:S_folded], np.array([sample_expval(ev, N, srng) for ev in ex_z_tr])])
        z_tgt = np.array([1.0, u_tgt, sample_expval(ex_z_tgt, N, srng)])
        i_tr = np.column_stack([np.ones(S_folded), u_tr[:S_folded], np.array([sample_expval(ev, N, srng) for ev in ex_i_tr])])
        i_tgt = np.array([1.0, u_tgt, sample_expval(ex_i_tgt, N, srng)])

        for B in budgets_m4a:
            S1 = min(S_pool, (B // N) - 1)
            S2 = min(S_folded, (B // (2 * N)) - 1)
            w1 = fit_ridge_model(pl_tr[:S1], y_tr[:S1], 1e-3)
            e1 = abs(y_ideal - float(np.clip(float(w1 @ pl_tgt), -1.0, 1.0)))
            rows.append((n_q, p_pl, B, "plain", c_id, s, e1))

            # Under unified DoF_Strict (S2 >= 10), fallback to Plain when S2 < 10
            if S2 >= 10:
                wz = fit_ridge_model(z_tr[:S2], y_tr[:S2], 1e-3)
                ez = abs(y_ideal - float(np.clip(float(wz @ z_tgt), -1.0, 1.0)))
                wi = fit_ridge_model(i_tr[:S2], y_tr[:S2], 1e-3)
                ei = abs(y_ideal - float(np.clip(float(wi @ i_tgt), -1.0, 1.0)))
            else:
                ez = e1
                ei = e1
            rows.append((n_q, p_pl, B, "zne_cnot", c_id, s, ez))
            rows.append((n_q, p_pl, B, "insertion_basepaper", c_id, s, ei))

    np.savez_compressed(ckpt, rows=np.array(rows, dtype=object))
    return rows


def analyze_all():
    t0 = time.time()
    os.makedirs(CKPT_DIR, exist_ok=True)
    circuits_3q, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)

    print("[1/4] Running n=3, p_PL=0.075 worker (M2b + M5b + M4b)...")
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        res1 = list(pool.map(_worker_n3_p075, circuits_3q))

    m2b_all = [r for x in res1 for r in x[0]]
    m3_all = [r for x in res1 for r in x[1]]
    opt_all = [r for x in res1 for r in x[2]]

    # --- 1. Save M2b Reconciliation ---
    df_m2b = pd.DataFrame(m2b_all, columns=["suite", "budget", "method", "circuit_id", "seed", "err_raw", "err_clip"])
    m2b_sum = []
    for (suite, b, m), grp in df_m2b.groupby(["suite", "budget", "method"]):
        m2b_sum.append({
            "suite": suite, "budget": int(b), "method": m,
            "rmse_unclipped": float(np.sqrt(np.mean(grp["err_raw"] ** 2))),
            "rmse_clipped": float(np.sqrt(np.mean(grp["err_clip"] ** 2))),
            "mean_circuit_rmse_clipped": float(grp.groupby("circuit_id")["err_clip"].apply(lambda x: np.sqrt(np.mean(x ** 2))).mean()),
        })
    pd.DataFrame(m2b_sum).to_csv(os.path.join(OUT_DIR, "sim_armA_reconciliation.csv"), index=False)

    # --- 2. Save M5b Fit & Held-Out Comparison ---
    df_m3 = pd.DataFrame(m3_all, columns=["budget", "N", "method", "J", "S", "circuit_id", "seed", "sq_error", "w_norm2", "targ_var", "sq_error_raw"])
    fit_budgets = [20000, 30000, 100000, 200000, 300000]
    held_budgets = [15000, 40000, 50000, 75000, 150000, 400000]
    agg = df_m3.groupby(["method", "J", "budget", "N", "S"]).agg(
        mse_raw=("sq_error_raw", "mean"),
        mse_clip=("sq_error", "mean"),
        w_norm2=("w_norm2", "mean"),
        targ_var=("targ_var", "mean"),
    ).reset_index()

    pt_rows = []
    m5b_models = {}
    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        sub_m = agg[agg["method"] == m].copy()
        sf = sub_m[(sub_m["budget"].isin(fit_budgets)) & (sub_m["N"].isin([250, 500, 1000, 2000]))].sort_values(["N", "budget"])
        ho = sub_m[(sub_m["N"] == 1000) & (sub_m["budget"].isin(held_budgets))].sort_values("budget")
        assert len(sf) == 11, f"Expected 11 fit points for {m}, got {len(sf)}"
        assert len(ho) == 6, f"Expected 6 held-out points for {m}, got {len(ho)}"

        # Model (i) Original: bias^2 + C1*(J/S) + C2*(J/N)
        def res_orig(p):
            b2, c1, c2 = p
            return (b2 + c1 * (sf["J"].values / sf["S"].values) + c2 * (sf["J"].values / sf["N"].values)) - sf["mse_raw"].values
        f_i = least_squares(res_orig, x0=[0.01, 0.05, 1.0], bounds=(0.0, np.inf))
        b2_i, c1_i, c2_i = [float(v) for v in f_i.x]

        # Model (ii) Explicit weight-norm: bias^2 + C1*(J/S) + C2*(||w_{1:J}||^2/N)
        def res_wn(p):
            b2, c1, c2 = p
            return (b2 + c1 * (sf["J"].values / sf["S"].values) + c2 * (sf["w_norm2"].values / sf["N"].values)) - sf["mse_raw"].values
        f_ii = least_squares(res_wn, x0=[0.01, 0.05, 1.0], bounds=(0.0, np.inf))
        b2_ii, c1_ii, c2_ii = [float(v) for v in f_ii.x]

        # Model (iii) Extended EIV term: bias^2 + C1*(J/S) + C2*(||w_{1:J}||^2/N) + C3/N
        def res_eiv(p):
            b2, c1, c2, c3 = p
            return (b2 + c1 * (sf["J"].values / sf["S"].values) + c2 * (sf["w_norm2"].values / sf["N"].values) + c3 / sf["N"].values) - sf["mse_raw"].values
        f_iii = least_squares(res_eiv, x0=[0.01, 0.05, 1.0, 0.5], bounds=(0.0, np.inf))
        b2_iii, c1_iii, c2_iii, c3_iii = [float(v) for v in f_iii.x]

        obs_ho = np.sqrt(ho["mse_raw"].values)
        pred_i = np.sqrt(b2_i + c1_i * (ho["J"].values / ho["S"].values) + c2_i * (ho["J"].values / 1000.0))
        pred_ii = np.sqrt(b2_ii + c1_ii * (ho["J"].values / ho["S"].values) + c2_ii * (ho["w_norm2"].values / 1000.0))
        pred_iii = np.sqrt(b2_iii + c1_iii * (ho["J"].values / ho["S"].values) + c2_iii * (ho["w_norm2"].values / 1000.0) + c3_iii / 1000.0)

        def mape(p_arr):
            return float(np.mean(np.abs(p_arr - obs_ho) / obs_ho))
        def rmse_loss(p_arr):
            return float(np.sqrt(np.mean((p_arr - obs_ho) ** 2)))

        m5b_models[m] = {
            "n_fit_points": int(len(sf)),
            "n_heldout_points": int(len(ho)),
            "model_i_orig_J_over_N": {"bias2": b2_i, "C1": c1_i, "C2": c2_i, "heldout_rel_err": mape(pred_i), "heldout_rmse_loss": rmse_loss(pred_i)},
            "model_ii_wnorm2_over_N": {"bias2": b2_ii, "C1": c1_ii, "C2": c2_ii, "heldout_rel_err": mape(pred_ii), "heldout_rmse_loss": rmse_loss(pred_ii)},
            "model_iii_wnorm2_plus_EIV": {"bias2": b2_iii, "C1": c1_iii, "C2": c2_iii, "C3": c3_iii, "heldout_rel_err": mape(pred_iii), "heldout_rmse_loss": rmse_loss(pred_iii)},
        }

        for split_lbl, df_split in [("fit_11", sf), ("heldout_6", ho)]:
            for _, rr in df_split.iterrows():
                pt_rows.append({
                    "method": m, "split": split_lbl, "budget": int(rr["budget"]), "N": int(rr["N"]),
                    "J": int(rr["J"]), "S": int(rr["S"]), "w_norm2": float(rr["w_norm2"]),
                    "obs_mse_raw": float(rr["mse_raw"]), "obs_rmse_raw": float(np.sqrt(rr["mse_raw"])),
                    "obs_rmse_clip": float(np.sqrt(rr["mse_clip"])),
                    "pred_i_rmse": float(np.sqrt(b2_i + c1_i * (rr["J"] / rr["S"]) + c2_i * (rr["J"] / rr["N"]))),
                    "pred_ii_rmse": float(np.sqrt(b2_ii + c1_ii * (rr["J"] / rr["S"]) + c2_ii * (rr["w_norm2"] / rr["N"]))),
                    "pred_iii_rmse": float(np.sqrt(b2_iii + c1_iii * (rr["J"] / rr["S"]) + c2_iii * (rr["w_norm2"] / rr["N"]) + c3_iii / rr["N"])),
                })

    pd.DataFrame(pt_rows).to_csv(os.path.join(OUT_DIR, "sim_m3_fit_and_heldout_points.csv"), index=False)
    with open(os.path.join(OUT_DIR, "sim_m3_model_comparison.json"), "w") as f:
        json.dump(m5b_models, f, indent=2)

    # --- 3. Save M4b Budget-Optimal Plain ---
    df_opt = pd.DataFrame(opt_all, columns=[
        "budget", "circuit_id", "seed", "err_fixed_N1000", "err_opt_cv", "err_opt_oracle",
        "cv_S", "cv_Ncal", "cv_Ntgt", "or_S", "or_Ncal", "or_Ntgt",
    ])
    opt_sum = []
    for B, grp in df_opt.groupby("budget"):
        grp = grp.sort_values(["circuit_id", "seed"])
        m_std = grp.pivot(index="circuit_id", columns="seed", values="err_fixed_N1000").values
        m_cv = grp.pivot(index="circuit_id", columns="seed", values="err_opt_cv").values
        m_or = grp.pivot(index="circuit_id", columns="seed", values="err_opt_oracle").values
        d_cv = np.sqrt(np.mean(m_cv ** 2, axis=1)) - np.sqrt(np.mean(m_std ** 2, axis=1))
        _, p_cv = wilcoxon(d_cv, zero_method="wilcox", alternative="two-sided")
        opt_sum.append({
            "budget": int(B),
            "rmse_fixed_N1000": float(np.sqrt(np.mean(m_std ** 2))),
            "rmse_opt_cv": float(np.sqrt(np.mean(m_cv ** 2))),
            "rmse_opt_oracle": float(np.sqrt(np.mean(m_or ** 2))),
            "mean_cv_S": float(grp["cv_S"].mean()),
            "mean_cv_Ncal": float(grp["cv_Ncal"].mean()),
            "mean_cv_Ntgt": float(grp["cv_Ntgt"].mean()),
            "mean_delta_cv_vs_std": float(np.mean(d_cv)),
            "p_raw_cv_vs_std": float(p_cv),
        })
    pd.DataFrame(opt_sum).to_csv(os.path.join(OUT_DIR, "sim_plain_optimal_allocation.csv"), index=False)

    # --- 4. Run M4a Dense Crossover Extensions (n=3 p=0.015, n=5 p=0.075, n=5 p=0.015) ---
    print("[2/4] Running M4a dense crossover sweeps (n=3 p=0.02 & n=5 p=0.10, 0.02)...")
    verify_fast_engine_against_pennylane(5, 0.075)
    c5q = generate_5q_circuits(n_circuits=20, length=30, base_seed=5000)
    tasks_m4a = [(3, 0.015, c) for c in circuits_3q] + [(5, 0.075, c) for c in c5q] + [(5, 0.015, c) for c in c5q]
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        m4a_raw = [r for sub in pool.map(_worker_m4a_crossover, tasks_m4a) for r in sub]

    df_m4a = pd.DataFrame(m4a_raw, columns=["n_qubits", "p_pl", "budget", "method", "circuit_id", "seed", "error"])
    budgets_m4a = sorted(df_m4a["budget"].unique().tolist())

    ext_sum_rows = []
    ext_cross = {}
    for (nq, ppl), grp_reg in df_m4a.groupby(["n_qubits", "p_pl"]):
        reg_key = f"n{int(nq)}_p{int(round(ppl*1000)):03d}"
        ext_cross[reg_key] = {}
        piv_sq = {}
        for m in ["plain", "zne_cnot", "insertion_basepaper"]:
            piv_sq[m] = np.stack([
                grp_reg[(grp_reg["method"] == m) & (grp_reg["budget"] == b)].sort_values(["circuit_id", "seed"]).pivot(
                    index="circuit_id", columns="seed", values="error"
                ).values ** 2
                for b in budgets_m4a
            ], axis=0)
            for bi, b in enumerate(budgets_m4a):
                ext_sum_rows.append({
                    "n_qubits": int(nq), "p_pl": float(ppl), "p_base_nominal": float(round(4.0 * ppl / 3.0, 2)),
                    "budget": int(b), "method": m,
                    "rmse": float(np.sqrt(np.mean(piv_sq[m][bi]))),
                    "mae": float(np.mean(np.sqrt(piv_sq[m][bi]))),
                })
        for fm in ["zne_cnot", "insertion_basepaper"]:
            ext_cross[reg_key][fm] = _bootstrap_crossing(budgets_m4a, piv_sq["plain"], piv_sq[fm], n_boot=2000, seed=42)
            # Paired Wilcoxon tests at {30k, 50k, 100k, 200k}
            p_raws = []
            test_list = []
            for b in (30000, 50000, 100000, 200000):
                bi = budgets_m4a.index(b)
                r_pl = np.sqrt(np.mean(piv_sq["plain"][bi], axis=1))
                r_fl = np.sqrt(np.mean(piv_sq[fm][bi], axis=1))
                diff = r_fl - r_pl
                _, pr = (0.0, 1.0) if np.allclose(diff, 0.0) else wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                p_raws.append(float(pr))
                test_list.append({"budget": b, "mean_delta_rmse": float(np.mean(diff)), "p_raw": float(pr)})
            for row_t, ph in zip(test_list, monotone_holm(p_raws)):
                row_t["p_holm"] = float(ph)
            ext_cross[reg_key][fm]["paired_tests"] = test_list

    pd.DataFrame(ext_sum_rows).to_csv(os.path.join(OUT_DIR, "sim_crossover_extensions.csv"), index=False)
    with open(os.path.join(OUT_DIR, "sim_crossover_extensions.json"), "w") as f:
        json.dump(ext_cross, f, indent=2)

    # --- 5. Extract m5 (Appendix Table 14 complete), M6c (Arm A-J3), and M2d/m1/M5a/M4b/Sim-vs-QPU Audit Metadata ---
    print("[3/4] Extracting m5, M6c, and methodology metadata...")
    # M6c: Arm A-J3
    p3s = pd.read_csv(os.path.join(OUT_DIR, "phase3_summary_metrics.csv"))
    p3s[p3s["arm"] == "arm_A_fixed_J3"].to_csv(os.path.join(OUT_DIR, "sim_armA_j3_summary.csv"), index=False)

    # m5: Complete Appendix Table 14 (including 1D Insertion CDR)
    ns_dat = np.load(os.path.join(SIM_EXP_DIR, "exp09_system_scaling", "n_scaling_results.npy"), allow_pickle=True).item()
    qft_dat = np.load(os.path.join(SIM_EXP_DIR, "exp10_qft_benchmark", "qft_results.npy"), allow_pickle=True).item()
    app_rows = []
    for nq in [3, 4, 5]:
        for B in [10000, 100000]:
            for m in ["plain", "geometric", "zne_cnot", "insertion_zne"]:
                app_rows.append({
                    "suite": f"Scaling_n{nq}", "budget": B, "method": m,
                    "mean": float(ns_dat["results"][nq]["mean"][B][m]),
                    "std": float(ns_dat["results"][nq]["std"][B][m]),
                })
    for B in [10000, 30000, 150000, 200000]:
        for m in ["plain", "geometric", "zne_cnot", "insertion_zne"]:
            app_rows.append({
                "suite": "QFT_21gate", "budget": B, "method": m,
                "mean": float(qft_dat["mean"][B][m]),
                "std": float(qft_dat["std"][B][m]),
            })
    pd.DataFrame(app_rows).to_csv(os.path.join(OUT_DIR, "exp_appendix_table14_complete.csv"), index=False)

    # Mode III total-shot disparity check
    m3_neyman = pd.read_csv(os.path.join(OUT_DIR, "sim_mode_iii_neyman.csv"))
    mode3_shot_audit = []
    for _, row in m3_neyman[m3_neyman["arm"] == "arm_C_val_refit"].iterrows():
        S_m = float(row["mean_S"])
        J_m = float(row["mean_J"])
        folded_shots = float(row["mean_total_shots"])
        plain_sn_shots = float((S_m + 1.0) * 1000.0)
        plain_sjn_shots = float((S_m + J_m) * 1000.0)
        mode3_shot_audit.append({
            "budget": int(row["budget"]), "method": row["method"],
            "mean_S": S_m, "mean_J": J_m,
            "folded_total_shots_Sp1_JN": folded_shots,
            "plain_SN_total_shots_Sp1_N": plain_sn_shots,
            "plain_SJN_target_only_total_shots_SpJ_N": plain_sjn_shots,
            "disparity_ratio_folded_vs_plain_SN": folded_shots / plain_sn_shots,
            "disparity_ratio_folded_vs_plain_SJN": folded_shots / plain_sjn_shots,
        })

    # M5a exact two-qubit infidelities & m1 condition numbers & M2d grids & folding schedule comparison
    from analyze_existing_qpu_job import LAM_GRID as QPU_LAM_GRID
    rdiag_p = os.path.join(QPU_DIR, "qpu_remaining_audit_diagnostics.json")
    rdiag = json.load(open(rdiag_p)) if os.path.exists(rdiag_p) else {}
    n6_sp = rdiag.get("n6_standalone_spike_diagnostic", [])
    k0 = next((x["max_kappa"] for x in n6_sp if x["Mode"] == "Mode_I" and abs(x["lam_floor"] - 0.0) < 1e-12), None)
    k01 = next((x["max_kappa"] for x in n6_sp if x["Mode"] == "Mode_I" and abs(x["lam_floor"] - 0.01) < 1e-12), None)
    k1 = next((x["max_kappa"] for x in n6_sp if x["Mode"] == "Mode_I" and abs(x["lam_floor"] - 0.1) < 1e-12), None)

    audit_meta = {
        "M2d_lambda_grids": {
            "simulator_LAMBDA_GRID": list(LAMBDA_GRID),
            "simulator_count": len(LAMBDA_GRID),
            "qpu_LAM_GRID": list(QPU_LAM_GRID),
            "qpu_count": len(QPU_LAM_GRID),
        },
        "M5a_noise_infidelity": {
            "channel_definition": "Two independent single-qubit DepolarizingChannel(p_PL) on CNOT control and target wires, with p_PL = 0.75 * p_base",
            "regimes": [
                {
                    "p_base_nominal": 0.10, "p_PL": 0.075,
                    "F_entanglement": (1.0 - 0.075) ** 2,
                    "infidelity_1_minus_Fe": 1.0 - (1.0 - 0.075) ** 2,
                    "avg_gate_infidelity_r_avg": (4.0 / 5.0) * (1.0 - (1.0 - 0.075) ** 2),
                },
                {
                    "p_base_nominal": 0.02, "p_PL": 0.015,
                    "F_entanglement": (1.0 - 0.015) ** 2,
                    "infidelity_1_minus_Fe": 1.0 - (1.0 - 0.015) ** 2,
                    "avg_gate_infidelity_r_avg": (4.0 / 5.0) * (1.0 - (1.0 - 0.015) ** 2),
                },
            ],
        },
        "m1_n6_condition_ratios": {
            "max_kappa_floor_0": k0,
            "max_kappa_floor_1e_2": k01,
            "max_kappa_floor_1e_1": k1,
            "ratio_floor_0_to_1e_2": (k0 / k01) if (k0 and k01) else None,
            "ratio_floor_0_to_1e_1": (k0 / k1) if (k0 and k1) else None,
        },
        "folding_schedule_comparison": {
            "simulator_zne_cnot": "Partial round-robin single-CNOT folding (library_QEM.circuit_3_CNOT_individual: adds 2*(j-1) total CNOTs at level j)",
            "simulator_ablation_global": "Global all-CNOT folding (library_QEM.circuit_3_CNOT: adds 2*(j-1)*N_CNOT CNOTs at level j)",
            "qpu_zne_cnot": "Global all-CNOT folding (run_remaining_qpu_benchmarks.build_folded_circuit: folds EVERY CX gate 2*(j-1) times with barriers)",
            "qpu_insertion_1d": "1 RX(pi/8) midpoint gate on wire 1 + global all-CNOT folding (2*(j-1)*N_CNOT added CXs)",
            "simulator_insertion_basepaper": "(j-1) sequential RX(pi/8) gates inserted at floor(L/2) on wire 1 (no extra CNOT folding)",
            "both_insertion_standalone": "1 combined RX((j-1)*pi/8) gate inserted at round(L/2) on wire 0, zero CNOT folding",
        },
        "M4b_mode3_shot_disparity": mode3_shot_audit,
    }
    with open(os.path.join(OUT_DIR, "sim_qpu_methodology_audit.json"), "w") as f:
        json.dump(audit_meta, f, indent=2)

    print(f"[4/4] Completed all Phase 2 computational supplements in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    analyze_all()
