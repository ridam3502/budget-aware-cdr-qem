#!/usr/bin/env python3
"""
M11 & M3 Option 2 Simulator Extensions:
1. Low-noise regime p_CNOT = 0.02 (p_PL = 0.015), 30 depth-30 circuits x 30 seeds.
2. Multi-qubit n = 5 confirmatory check (20 depth-30 circuits x 20 seeds at p_CNOT = 0.10 and 0.02).
3. Shot-per-circuit vs. circuit-count sweep N in {250, 500, 1000, 2000} at B in {30k, 100k} (30x30).
4. M3 Option 2: Fit explicit bias-variance + target shot-noise decomposition
     MSE(B, J) = bias^2(J) + C_1 * J / S + C_2 * ||w||^2 / N_target  (S = B / (J * N))
   on two budgets (30k, 100k) to predict crossover budget B* and validate against held-out budgets
   {20k, 50k, 200k, 400k}.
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

sys.path.append(os.path.abspath("01_base_paper/scripts"))
sys.path.append(os.path.abspath("02_novel_contribution/experiments"))

import library_QEM
from library_QEM import generate_clifford, circuit_3_CNOT_individual
from phase3_circuit_generator import get_preregistered_circuits
from selection_protocols import (
    evaluate_all_arms_at_budget,
    evaluate_matched_plain_parity,
    get_candidate_configs,
    fit_ridge_model,
)
from fast_density_engine import FastDensitySimulator, sample_expval, verify_fast_engine_against_pennylane
from run_phase3_benchmark import build_exact_cache_for_seed, sample_crn_cache_from_exact, _cluster_bootstrap_ci


# =====================================================================
# 1. LOW-NOISE REGIME (p_CNOT = 0.02 -> p_PL = 0.015), 30x30
# =====================================================================
def _worker_p02(c_info):
    c_id = c_info["circuit_id"]
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    g, w, a = target_circuit
    p_pl = 0.015  # (3/4) * 0.02
    N, J_max, S_max = 1000, 7, 200
    budgets = (10000, 30000, 100000, 200000)
    methods = ["plain", "geometric", "zne_cnot", "insertion_basepaper", "insertion_standalone"]
    arms = ["arm_A_fixed_J2", "arm_C_val_refit", "arm_D_cv_refit", "arm_F_loocv_refit", "arm_E_oracle"]
    sim3 = FastDensitySimulator(3)

    rows = []
    for s in range(1, 31):
        rng_seed = s + c_id * 1000
        np.random.seed(rng_seed)
        shot_rng = np.random.default_rng(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_max)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])
        ex = build_exact_cache_for_seed(tr_set, target_circuit, p_cnot=p_pl, J_max=J_max, S_max_folded=100, include_ablation_maps=True)
        cache = sample_crn_cache_from_exact(ex, N=N, shot_rng=shot_rng, J_max=J_max, S_max_folded=100)
        p_blocks = cache["target_parity_plain_blocks"]

        for mode_name, inc_tgt in [("mode_i_inclusive", True), ("mode_ii_parity", False)]:
            for B in budgets:
                tr_p, tgt_p = cache["plain"]
                p_arms = evaluate_all_arms_at_budget(
                    tr_p, tgt_p, y_tr, y_ideal, B, N, "plain", J_max=1, S_cap=S_max,
                    include_target_in_budget=inc_tgt, enforce_dof=True
                )
                p_cands = get_candidate_configs(B, N, "plain", J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, min_S=5)
                for arm in arms:
                    rows.append((mode_name, arm, B, "plain", c_id, s, p_arms[arm]["loss"]))
                for m in [x for x in methods if x != "plain"]:
                    tr_f, tgt_f = cache[m]
                    f_arms = evaluate_all_arms_at_budget(
                        tr_f, tgt_f, y_tr, y_ideal, B, N, m, J_max=J_max, S_cap=S_max,
                        include_target_in_budget=inc_tgt, enforce_dof=True
                    )
                    for arm in arms:
                        rows.append((mode_name, arm, B, m, c_id, s, f_arms[arm]["loss"]))
                        if not inc_tgt:
                            j_m = f_arms[arm].get("J") or 1
                            pm = evaluate_matched_plain_parity(
                                p_arms[arm], p_blocks, j_m, y_ideal,
                                cached_train_plain=tr_p, y_train=y_tr, plain_candidates=p_cands, arm_name=arm
                            )
                            rows.append((mode_name, arm, B, f"plain_matched_{m}", c_id, s, pm["loss"]))
    return rows


# =====================================================================
# 2. N-SWEEP (N in {250, 500, 1000, 2000}) & M3 DECOMPOSITION (30x30)
# =====================================================================
def _worker_nsweep_and_m3(c_info):
    c_id = c_info["circuit_id"]
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    g, w, a = target_circuit
    p_pl = 0.075
    sim3 = FastDensitySimulator(3)

    S_pool = 400  # Supports B=100k at N=250 (S=399) and B=400k at N=1000 (S=399)
    S_folded_max = 200  # Supports B=400k at J=2, N=1000 (S=199)
    nsweep_rows = []
    m3_rows = []

    for s in range(1, 31):
        rng_seed = s + c_id * 1000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_pool)]
        y_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])
        ex_unpert_tr = np.array([sim3.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_unpert_tgt = sim3.exact_expval(g, w, a, p_cnot=p_pl)

        # J=2 exact features for ZNE-CNOT & 1D Insertion up to S_folded_max
        ex_zne_j2_tr = np.zeros(S_folded_max)
        ex_ins_j2_tr = np.zeros(S_folded_max)
        for idx in range(S_folded_max):
            fg, fw, fa = circuit_3_CNOT_individual(tr_set[idx], w, a, rep=1)
            ex_zne_j2_tr[idx] = sim3.exact_expval(fg, fw, fa, p_cnot=p_pl)
            # 1D Insertion midpoint
            l = len(tr_set[idx])
            mid = int(np.floor(l / 2))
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

        # Also J=3 for ZNE & 1D Insertion up to 66 for B=100k, N=500 -> S=65
        ex_zne_j3_tr = np.zeros(70)
        ex_ins_j3_tr = np.zeros(70)
        for idx in range(70):
            fg, fw, fa = circuit_3_CNOT_individual(tr_set[idx], w, a, rep=2)
            ex_zne_j3_tr[idx] = sim3.exact_expval(fg, fw, fa, p_cnot=p_pl)
            l = len(tr_set[idx])
            mid = int(np.floor(l / 2))
            ng = np.concatenate([tr_set[idx][:mid], np.array([1, 1], dtype=tr_set[idx].dtype), tr_set[idx][mid:]])
            nw0 = list(w[0][:mid]) + [1, 1] + list(w[0][mid:])
            nw1 = list(w[1][:mid]) + [2, 2] + list(w[1][mid:])
            na = np.concatenate([a[:mid], np.array([np.pi / 8.0, np.pi / 8.0]), a[mid:]])
            ex_ins_j3_tr[idx] = sim3.exact_expval(ng, [nw0, nw1], na, p_cnot=p_pl)
        fg_t3, fw_t3, fa_t3 = circuit_3_CNOT_individual(g, w, a, rep=2)
        ex_zne_j3_tgt = sim3.exact_expval(fg_t3, fw_t3, fa_t3, p_cnot=p_pl)
        ng_t3 = np.concatenate([g[:mid_t], np.array([1, 1], dtype=g.dtype), g[mid_t:]])
        nw0_t3 = list(w[0][:mid_t]) + [1, 1] + list(w[0][mid_t:])
        nw1_t3 = list(w[1][:mid_t]) + [2, 2] + list(w[1][mid_t:])
        na_t3 = np.concatenate([a[:mid_t], np.array([np.pi / 8.0, np.pi / 8.0]), a[mid_t:]])
        ex_ins_j3_tgt = sim3.exact_expval(ng_t3, [nw0_t3, nw1_t3], na_t3, p_cnot=p_pl)

        # Evaluate across N in {250, 500, 1000, 2000}
        for N in (250, 500, 1000, 2000):
            srng = np.random.default_rng(rng_seed + 700000 + N)
            u_tr = np.array([sample_expval(ev, N, srng) for ev in ex_unpert_tr])
            u_tgt = sample_expval(ex_unpert_tgt, N, srng)

            zne_tr = np.zeros((S_folded_max, 4))
            zne_tr[:, 0] = 1.0
            zne_tr[:, 1] = u_tr[:S_folded_max]
            zne_tr[:, 2] = np.array([sample_expval(ev, N, srng) for ev in ex_zne_j2_tr])
            zne_tr[:70, 3] = np.array([sample_expval(ev, N, srng) for ev in ex_zne_j3_tr])
            zne_tgt = np.array([1.0, u_tgt, sample_expval(ex_zne_j2_tgt, N, srng), sample_expval(ex_zne_j3_tgt, N, srng)])

            ins_tr = np.zeros((S_folded_max, 4))
            ins_tr[:, 0] = 1.0
            ins_tr[:, 1] = u_tr[:S_folded_max]
            ins_tr[:, 2] = np.array([sample_expval(ev, N, srng) for ev in ex_ins_j2_tr])
            ins_tr[:70, 3] = np.array([sample_expval(ev, N, srng) for ev in ex_ins_j3_tr])
            ins_tgt = np.array([1.0, u_tgt, sample_expval(ex_ins_j2_tgt, N, srng), sample_expval(ex_ins_j3_tgt, N, srng)])

            pl_tr = np.column_stack([np.ones(S_pool), u_tr])
            pl_tgt = np.array([1.0, u_tgt])

            # N-sweep at B=30k, 100k
            for B in (30000, 100000):
                p_res = evaluate_all_arms_at_budget(pl_tr, pl_tgt, y_tr, y_ideal, B, N, "plain", J_max=1, S_cap=S_pool, include_target_in_budget=True, enforce_dof=True)
                z_res = evaluate_all_arms_at_budget(zne_tr, zne_tgt, y_tr[:S_folded_max], y_ideal, B, N, "zne_cnot", J_max=3, S_cap=S_folded_max, include_target_in_budget=True, enforce_dof=True)
                i_res = evaluate_all_arms_at_budget(ins_tr, ins_tgt, y_tr[:S_folded_max], y_ideal, B, N, "insertion_basepaper", J_max=3, S_cap=S_folded_max, include_target_in_budget=True, enforce_dof=True)

                for arm in ("arm_C_val_refit", "arm_D_cv_refit"):
                    nsweep_rows.append((B, N, arm, "plain", c_id, s, p_res[arm]["loss"], p_res[arm]["S"]))
                    nsweep_rows.append((B, N, arm, "zne_cnot", c_id, s, z_res[arm]["loss"], z_res[arm]["S"]))
                    nsweep_rows.append((B, N, arm, "insertion_basepaper", c_id, s, i_res[arm]["loss"], i_res[arm]["S"]))
                # Fixed J=2, lam=1e-3 (and Plain J=1, lam=1e-3)
                S_p_fix = (B // N) - 1
                wp = fit_ridge_model(pl_tr[:S_p_fix], y_tr[:S_p_fix], 1e-3)
                nsweep_rows.append((B, N, "arm_A_fixed", "plain", c_id, s, abs(y_ideal - float(wp @ pl_tgt)), S_p_fix))
                nsweep_rows.append((B, N, "arm_A_fixed", "zne_cnot", c_id, s, z_res["arm_A_fixed_J2"]["loss"], z_res["arm_A_fixed_J2"]["S"]))
                nsweep_rows.append((B, N, "arm_A_fixed", "insertion_basepaper", c_id, s, i_res["arm_A_fixed_J2"]["loss"], i_res["arm_A_fixed_J2"]["S"]))

            # M3 dense grid for N in {250, 500, 1000, 2000}: B in {10k, 20k, 30k, 50k, 100k, 200k, 400k}
            # (only budgets where S_folded(B, J=2, N) <= S_folded_max and S_plain <= S_pool)
            b_grid = (10000, 20000, 30000, 50000, 100000, 200000, 400000) if N == 1000 else (30000, 100000)
            for B in b_grid:
                S1 = (B // N) - 1
                S2 = (B // (2 * N)) - 1
                if S1 <= S_pool and S2 >= 6 and S2 <= S_folded_max:
                    w1 = fit_ridge_model(pl_tr[:S1], y_tr[:S1], 1e-3)
                    e1 = abs(y_ideal - float(w1 @ pl_tgt))
                    wn1 = float(np.sum(w1[1:] ** 2))
                    m3_rows.append((B, N, "plain", 1, S1, c_id, s, e1 ** 2, wn1))

                    w2z = fit_ridge_model(zne_tr[:S2, :3], y_tr[:S2], 1e-3)
                    e2z = abs(y_ideal - float(w2z @ zne_tgt[:3]))
                    wn2z = float(np.sum(w2z[1:] ** 2))
                    m3_rows.append((B, N, "zne_cnot", 2, S2, c_id, s, e2z ** 2, wn2z))

                    w2i = fit_ridge_model(ins_tr[:S2, :3], y_tr[:S2], 1e-3)
                    e2i = abs(y_ideal - float(w2i @ ins_tgt[:3]))
                    wn2i = float(np.sum(w2i[1:] ** 2))
                    m3_rows.append((B, N, "insertion_basepaper", 2, S2, c_id, s, e2i ** 2, wn2i))

    return nsweep_rows, m3_rows


# =====================================================================
# 3. MULTI-QUBIT n = 5 CONFIRMATORY CHECK (20 circuits x 20 seeds)
# =====================================================================
def generate_5q_circuits(n_circuits: int = 20, length: int = 30, base_seed: int = 5000):
    sim5 = FastDensitySimulator(5)
    cnot_pairs = [(i, j) for i in range(5) for j in range(5) if i != j]
    valid = []
    for i in range(1, n_circuits + 1):
        attempt = 0
        while True:
            rng = np.random.RandomState(base_seed + i + attempt * 10000)
            gates, w0, w1, angles, trot = [], [], [], [], 0
            for _ in range(length):
                g = int(rng.choice([1, 2, 3, 4]))
                gates.append(g)
                if g == 4:
                    qc, qt = cnot_pairs[int(rng.randint(0, len(cnot_pairs)))]
                    w0.append(qc); w1.append(qt); angles.append(0.0)
                else:
                    q = int(rng.randint(0, 5))
                    w0.append(q); w1.append((q + 1) % 5)
                    angles.append(float(rng.uniform(0.0, 2.0 * np.pi)))
                    trot += 1
            gates = np.array(gates, dtype=int)
            angles = np.array(angles, dtype=float)
            wires = [w0, w1]
            y_id = sim5.exact_expval(gates, wires, angles, p_cnot=0.0)
            y_nz = sim5.exact_expval(gates, wires, angles, p_cnot=0.075)
            if trot > 0 and 0.01 <= abs(y_id) <= 0.9999 and abs(y_id - y_nz) >= 1e-3:
                valid.append({"circuit_id": i, "target_circuit": (gates, wires, angles), "y_ideal": y_id})
                break
            attempt += 1
    return valid


def _worker_n5(args):
    c_info, p_pl = args
    c_id = c_info["circuit_id"]
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    g, w, a = target_circuit
    sim5 = FastDensitySimulator(5)
    N, J_max, S_max = 1000, 5, 200
    budgets = (10000, 30000, 100000, 200000)
    methods = ["plain", "geometric", "zne_cnot", "insertion_basepaper"]
    arms = ["arm_A_fixed_J2", "arm_C_val_refit", "arm_D_cv_refit", "arm_E_oracle"]

    rows = []
    for s in range(1, 21):
        rng_seed = s + c_id * 1000 + int(round(p_pl * 100000))
        np.random.seed(rng_seed)
        srng = np.random.default_rng(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(S_max)]
        y_tr = np.array([sim5.exact_expval(c, w, a, p_cnot=0.0) for c in tr_set])

        ex_u_tr = np.array([sim5.exact_expval(c, w, a, p_cnot=p_pl) for c in tr_set])
        ex_u_tgt = sim5.exact_expval(g, w, a, p_cnot=p_pl)
        u_tr = np.array([sample_expval(ev, N, srng) for ev in ex_u_tr])
        u_tgt = sample_expval(ex_u_tgt, N, srng)

        p_blocks = np.zeros(J_max)
        p_blocks[0] = u_tgt
        for k in range(1, J_max):
            p_blocks[k] = sample_expval(ex_u_tgt, N, srng)

        cache = {"plain": (np.column_stack([np.ones(S_max), u_tr]), np.array([1.0, u_tgt]))}
        for m in ["geometric", "zne_cnot", "insertion_basepaper"]:
            tr_f = np.zeros((S_max, J_max + 1))
            tr_f[:, 0] = 1.0
            tr_f[:, 1] = u_tr
            tgt_f = np.zeros(J_max + 1)
            tgt_f[0] = 1.0
            tgt_f[1] = u_tgt
            for j in range(2, J_max + 1):
                s_cap_j = min(100, 200000 // (j * N))
                for idx in range(s_cap_j):
                    c = tr_set[idx]
                    if m == "geometric":
                        ng, nw, na = np.tile(c, j), [w[0] * j, w[1] * j], np.tile(a, j)
                    elif m == "zne_cnot":
                        ng, nw, na = circuit_3_CNOT_individual(c, w, a, rep=j - 1)
                    else:
                        mid = int(np.floor(len(c) / 2))
                        t_rep = j - 1
                        ng = np.concatenate([c[:mid], np.full(t_rep, 1, dtype=c.dtype), c[mid:]])
                        nw = [list(w[0][:mid]) + [1] * t_rep + list(w[0][mid:]), list(w[1][:mid]) + [2] * t_rep + list(w[1][mid:])]
                        na = np.concatenate([a[:mid], np.full(t_rep, np.pi / 8.0), a[mid:]])
                    tr_f[idx, j] = sample_expval(sim5.exact_expval(ng, nw, na, p_cnot=p_pl), N, srng)

                if m == "geometric":
                    ng_t, nw_t, na_t = np.tile(g, j), [w[0] * j, w[1] * j], np.tile(a, j)
                elif m == "zne_cnot":
                    ng_t, nw_t, na_t = circuit_3_CNOT_individual(g, w, a, rep=j - 1)
                else:
                    mid_t = int(np.floor(len(g) / 2))
                    t_rep = j - 1
                    ng_t = np.concatenate([g[:mid_t], np.full(t_rep, 1, dtype=g.dtype), g[mid_t:]])
                    nw_t = [list(w[0][:mid_t]) + [1] * t_rep + list(w[0][mid_t:]), list(w[1][:mid_t]) + [2] * t_rep + list(w[1][mid_t:])]
                    na_t = np.concatenate([a[:mid_t], np.full(t_rep, np.pi / 8.0), a[mid_t:]])
                tgt_f[j] = sample_expval(sim5.exact_expval(ng_t, nw_t, na_t, p_cnot=p_pl), N, srng)
            cache[m] = (tr_f, tgt_f)

        for mode_name, inc_tgt in [("mode_i_inclusive", True), ("mode_ii_parity", False)]:
            for B in budgets:
                tr_p, tgt_p = cache["plain"]
                p_arms = evaluate_all_arms_at_budget(
                    tr_p, tgt_p, y_tr, y_ideal, B, N, "plain", J_max=1, S_cap=S_max,
                    include_target_in_budget=inc_tgt, enforce_dof=True
                )
                p_cands = get_candidate_configs(B, N, "plain", J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, min_S=5)
                for arm in arms:
                    rows.append((p_pl, mode_name, arm, B, "plain", c_id, s, p_arms[arm]["loss"]))
                for m in [x for x in methods if x != "plain"]:
                    tr_f, tgt_f = cache[m]
                    f_arms = evaluate_all_arms_at_budget(
                        tr_f, tgt_f, y_tr, y_ideal, B, N, m, J_max=J_max, S_cap=S_max,
                        include_target_in_budget=inc_tgt, enforce_dof=True
                    )
                    for arm in arms:
                        rows.append((p_pl, mode_name, arm, B, m, c_id, s, f_arms[arm]["loss"]))
                        if not inc_tgt:
                            j_m = f_arms[arm].get("J") or 1
                            pm = evaluate_matched_plain_parity(
                                p_arms[arm], p_blocks, j_m, y_ideal,
                                cached_train_plain=tr_p, y_train=y_tr, plain_candidates=p_cands, arm_name=arm
                            )
                            rows.append((p_pl, mode_name, arm, B, f"plain_matched_{m}", c_id, s, pm["loss"]))
    return rows


def summarize_error_df(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    out = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))
        for m, m_grp in grp.groupby("method"):
            m_grp = m_grp.sort_values(["circuit_id", "seed"])
            mat = m_grp.pivot(index="circuit_id", columns="seed", values="error").values
            rmse = float(np.sqrt(np.mean(mat ** 2)))
            mae = float(np.mean(np.abs(mat)))
            r_lo, r_hi = _cluster_bootstrap_ci(mat, "rmse")

            mode_val = key_dict.get("mode", "mode_i_inclusive")
            if mode_val == "mode_i_inclusive" or m == "plain" or m.startswith("plain_matched_"):
                ref_key = "plain"
            else:
                ref_key = f"plain_matched_{m}"
            ref_grp = grp[grp["method"] == ref_key].sort_values(["circuit_id", "seed"])
            ref_mat = ref_grp.pivot(index="circuit_id", columns="seed", values="error").values
            diff = np.sqrt(np.mean(mat ** 2, axis=1)) - np.sqrt(np.mean(ref_mat ** 2, axis=1))
            p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
            out.append({
                **key_dict, "method": m,
                "rmse": rmse, "rmse_ci_lo": r_lo, "rmse_ci_hi": r_hi,
                "mae": mae, "delta_rmse_vs_plain": float(np.mean(diff)), "p_raw_vs_plain": p_raw,
            })
    return pd.DataFrame(out)


def fit_m3_decomposition(m3_df: pd.DataFrame, out_json: str):
    """
    Fits MSE(B, J, N) = bias^2(J) + C_1 * (J / S) + C_2 * (||w_J||^2 / N)
    exclusively on B in {30000, 100000} and N in {500, 1000} to predict crossover B*
    and evaluates prediction accuracy on held-out budgets {20000, 50000, 200000, 400000}.
    """
    agg = m3_df.groupby(["method", "J", "budget", "N", "S"]).agg(
        mse=("sq_error", "mean"),
        w_norm2=("w_norm2", "mean"),
    ).reset_index()

    fit_sub = agg[(agg["budget"].isin([30000, 100000])) & (agg["N"].isin([500, 1000]))]
    results = {"fit_budgets": [30000, 100000], "fit_N": [500, 1000], "models": {}, "crossovers": {}}

    for m in ["plain", "zne_cnot", "insertion_basepaper"]:
        sub_fit = fit_sub[fit_sub["method"] == m]
        # Params: [bias2, C1, C2] >= 0
        def resid(params):
            b2, c1, c2 = params
            pred = b2 + c1 * (sub_fit["J"].values / sub_fit["S"].values) + c2 * (sub_fit["w_norm2"].values / sub_fit["N"].values)
            return pred - sub_fit["mse"].values

        res = least_squares(resid, x0=[0.01, 0.5, 0.5], bounds=(0.0, np.inf))
        b2, c1, c2 = [float(x) for x in res.x]

        sub_all = agg[(agg["method"] == m) & (agg["N"] == 1000)].sort_values("budget")
        held_out = sub_all[~sub_all["budget"].isin([30000, 100000])].copy()
        held_out["pred_mse"] = b2 + c1 * (held_out["J"] / held_out["S"]) + c2 * (held_out["w_norm2"] / 1000.0)
        held_out["pred_rmse"] = np.sqrt(held_out["pred_mse"])
        held_out["obs_rmse"] = np.sqrt(held_out["mse"])
        rel_err = float(np.mean(np.abs(held_out["pred_rmse"] - held_out["obs_rmse"]) / held_out["obs_rmse"]))

        results["models"][m] = {
            "J": int(sub_all["J"].iloc[0]),
            "bias2": b2, "C1": c1, "C2": c2,
            "mean_w_norm2": float(sub_all["w_norm2"].mean()),
            "heldout_rmse_rel_err": rel_err,
            "curve_N1000": [
                {
                    "budget": int(r["budget"]), "S": int(r["S"]),
                    "obs_mse": float(r["mse"]), "obs_rmse": float(np.sqrt(r["mse"])),
                    "pred_mse": float(b2 + c1 * (r["J"] / r["S"]) + c2 * (r["w_norm2"] / 1000.0)),
                    "pred_rmse": float(np.sqrt(b2 + c1 * (r["J"] / r["S"]) + c2 * (r["w_norm2"] / 1000.0))),
                    "w_norm2": float(r["w_norm2"]),
                }
                for _, r in sub_all.iterrows()
            ],
        }

    # Solve predicted crossover B* where MSE(B*, J=2) == MSE(B*, J=1) at N=1000
    # Using S ≈ B / (J * N): MSE(B, J) ≈ a_J + c1_J * J^2 * N / B, where a_J = bias2_J + C2_J * mean_w2_J / N
    m_pl = results["models"]["plain"]
    a_pl = m_pl["bias2"] + m_pl["C2"] * m_pl["mean_w_norm2"] / 1000.0
    slope_pl = m_pl["C1"] * (1 ** 2) * 1000.0

    for fm in ["zne_cnot", "insertion_basepaper"]:
        m_f = results["models"][fm]
        a_f = m_f["bias2"] + m_f["C2"] * m_f["mean_w_norm2"] / 1000.0
        slope_f = m_f["C1"] * (2 ** 2) * 1000.0
        if a_pl > a_f and slope_f > slope_pl:
            b_star_pred = (slope_f - slope_pl) / (a_pl - a_f)
        else:
            b_star_pred = None

        # Empirical crossover on N=1000 curve (linearly interpolated in log-B or B)
        c_pl = m_pl["curve_N1000"]
        c_f = m_f["curve_N1000"]
        b_star_emp = None
        for i in range(1, len(c_pl)):
            d_prev = c_f[i - 1]["obs_mse"] - c_pl[i - 1]["obs_mse"]
            d_curr = c_f[i]["obs_mse"] - c_pl[i]["obs_mse"]
            if d_prev > 0 and d_curr <= 0:
                frac = d_prev / (d_prev - d_curr)
                b_star_emp = c_pl[i - 1]["budget"] + frac * (c_pl[i]["budget"] - c_pl[i - 1]["budget"])
                break

        results["crossovers"][fm] = {
            "B_star_predicted": float(b_star_pred) if b_star_pred is not None else None,
            "B_star_empirical": float(b_star_emp) if b_star_emp is not None else None,
            "a_plain": float(a_pl), "a_folded": float(a_f),
            "slope_plain": float(slope_pl), "slope_folded": float(slope_f),
        }

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] M3 decomposition & crossover fit: {out_json}")


def main():
    t0 = time.time()
    out_dir = os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark")
    os.makedirs(out_dir, exist_ok=True)
    verify_fast_engine_against_pennylane(3, 0.015)
    circuits_3q, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)

    # 1. Low-noise p_CNOT = 0.02 (p_PL = 0.015)
    print("[1/3] Running p_CNOT = 0.02 (30x30)...")
    p02_raw = []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for res in pool.map(_worker_p02, circuits_3q):
            p02_raw.extend(res)
    df_p02 = pd.DataFrame(p02_raw, columns=["mode", "arm", "budget", "method", "circuit_id", "seed", "error"])
    sum_p02 = summarize_error_df(df_p02, ["mode", "arm", "budget"])
    sum_p02.to_csv(os.path.join(out_dir, "sim_p02_summary.csv"), index=False)
    print(f"  p_CNOT=0.02 done at {time.time()-t0:.1f}s ({len(sum_p02)} rows)")

    # 2. N-sweep & M3 decomposition
    print("[2/3] Running N-sweep and M3 bias-variance decomposition (30x30)...")
    nsweep_raw, m3_raw = [], []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for ns_r, m3_r in pool.map(_worker_nsweep_and_m3, circuits_3q):
            nsweep_raw.extend(ns_r)
            m3_raw.extend(m3_r)
    df_ns = pd.DataFrame(nsweep_raw, columns=["budget", "N", "arm", "method", "circuit_id", "seed", "error", "S"])
    sum_ns = summarize_error_df(df_ns, ["budget", "N", "arm"])
    sum_ns.to_csv(os.path.join(out_dir, "sim_nsweep_summary.csv"), index=False)

    df_m3 = pd.DataFrame(m3_raw, columns=["budget", "N", "method", "J", "S", "circuit_id", "seed", "sq_error", "w_norm2"])
    fit_m3_decomposition(df_m3, os.path.join(out_dir, "sim_m3_crossover_fit.json"))
    print(f"  N-sweep & M3 done at {time.time()-t0:.1f}s")

    # 3. n=5 confirmatory check (20 circuits x 20 seeds at p_CNOT=0.10 and 0.02)
    print("[3/3] Running n=5 confirmatory check (20x20 at p_CNOT=0.10 and 0.02)...")
    verify_fast_engine_against_pennylane(5, 0.075)
    library_QEM.n = 5
    c5q = generate_5q_circuits(n_circuits=20, length=30, base_seed=5000)
    tasks_5q = [(c, p_pl) for p_pl in (0.075, 0.015) for c in c5q]
    n5_raw = []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for res in pool.map(_worker_n5, tasks_5q):
            n5_raw.extend(res)
    df_n5 = pd.DataFrame(n5_raw, columns=["p_pl", "mode", "arm", "budget", "method", "circuit_id", "seed", "error"])
    sum_n5 = summarize_error_df(df_n5, ["p_pl", "mode", "arm", "budget"])
    sum_n5.to_csv(os.path.join(out_dir, "sim_n5_confirmatory.csv"), index=False)
    print(f"[COMPLETE] All M11 & M3 extensions finished in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
