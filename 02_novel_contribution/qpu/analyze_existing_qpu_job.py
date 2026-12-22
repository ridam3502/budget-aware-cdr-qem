#!/usr/bin/env python3
"""
Offline QPU Data Recovery & Comprehensive Statistical Analysis (Major Revision)
for IBM ibm_marrakesh Job ID: dbt835fasvbs73b9e0dg.

Reads strictly from cached raw counts in results/qpu_raw_dbt835fasvbs73b9e0dg.json
(never submits live QPU jobs unless cache missing).
Implements all Phase 2 statistical fixes:
  - M6: Circuit-level unit of analysis (average over 30 resampled permutations/seeds
        within each circuit first; compute means, 95% circuit-level bootstrap CIs,
        and paired Wilcoxon tests strictly across N=10 independent circuits).
  - M6: Effective number of unique training subsets & mean pairwise Jaccard overlap
        across the 30 resampled seeds per (Budget, Feature_Map) cell.
  - M7: Clearly labels S>=5 (Phase-3-aligned) vs S>=4 (post-hoc audit).
  - M8: Adds Arm F (exact LOOCV refit) and Arm A (fixed J=2, lambda=1e-3).
  - M9: Logs unclipped RMSE/MAE alongside [-1, 1]-clipped metrics and clip-hit fraction.
  - m1: Redefines Validation Tax as (B - E) and (C - E) so positive = accuracy lost.
  - m8: Monotone Holm-Bonferroni over M=9 comparisons per (Mode, Min_S_Rule, Arm).
"""

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.stats import wilcoxon

JOB_ID = "dbt835fasvbs73b9e0dg"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RAW_CACHE_PATH = os.path.join(RESULTS_DIR, f"qpu_raw_{JOB_ID}.json")
BACKEND_FALLBACK = "ibm_marrakesh"

N_QUBITS = 3
NUM_CIRCUITS = 10
SEEDS_PER_CIRCUIT = 30
J_MAX = 3
S_POOL = 30
S_FOLDED_POOL = 15
N_SHOTS = 1000
MULTIPLEX_FACTOR = 8
LAM_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
BUDGETS = [10000, 20000, 30000]
METHODS = ["plain", "zne_cnot", "geometric", "insertion_1d"]


def qpu_seed_for_circuit(c_idx: int, s_idx: int) -> int:
    """Budget-independent RNG seed shared across N=10, N=5, and pooled N=15 QPU analyses (M2a, m2)."""
    return 90000 + int(c_idx) * 100 + int(s_idx)


def generate_random_target_ops(n_qubits: int = 3, num_gates: int = 30, seed: int = 100):
    rng = np.random.default_rng(seed)
    ops = []
    for i in range(num_gates):
        if i % 4 == 3:
            q0, q1 = rng.choice(n_qubits, size=2, replace=False)
            ops.append(("cx", [int(q0), int(q1)], None))
        else:
            gate = str(rng.choice(["rx", "ry", "rz"]))
            q = int(rng.integers(0, n_qubits))
            theta = float(rng.uniform(0.2, 2.8))
            ops.append((gate, [q], theta))
    return ops


def generate_buggy_qft_21gate_ops_for_key_alignment():
    return [
        ("rx", [0], np.pi / 4), ("ry", [1], np.pi / 3), ("rz", [2], np.pi / 5),
        ("h", [0], None),
        ("rz", [0], np.pi / 4), ("rz", [1], np.pi / 4), ("cx", [1, 0], None), ("rz", [0], -np.pi / 4), ("cx", [1, 0], None),
        ("rz", [0], np.pi / 8), ("rz", [2], np.pi / 8), ("cx", [2, 0], None), ("rz", [0], -np.pi / 8), ("cx", [2, 0], None),
        ("h", [1], None),
        ("rz", [1], np.pi / 4), ("rz", [2], np.pi / 4), ("cx", [2, 1], None), ("rz", [1], -np.pi / 4), ("cx", [2, 1], None),
        ("h", [2], None),
    ]


def sample_clifford_circuit_ops(target_ops, rng, keep_fraction: float = 0.20):
    rot_idx = [i for i, op in enumerate(target_ops) if op[0] in ("rx", "ry", "rz")]
    n_keep = max(1, int(len(rot_idx) * keep_fraction))
    keep_set = set(rng.choice(rot_idx, size=n_keep, replace=False))
    cliffords = ["id", "x", "y", "z", "h", "s"]
    out = []
    for idx, (gname, qubits, theta) in enumerate(target_ops):
        if gname in ("rx", "ry", "rz") and idx not in keep_set:
            c = str(rng.choice(cliffords))
            if c != "id":
                out.append((c, qubits, None))
        else:
            out.append((gname, qubits, theta))
    return out


def append_gate(qc: QuantumCircuit, gname: str, qubits: list, theta: float):
    q0 = qubits[0]
    if gname == "cx":
        qc.cx(qubits[0], qubits[1])
    elif gname == "rx":
        qc.rx(theta, q0)
    elif gname == "ry":
        qc.ry(theta, q0)
    elif gname == "rz":
        qc.rz(theta, q0)
    elif gname == "x":
        qc.x(q0)
    elif gname == "y":
        qc.y(q0)
    elif gname == "z":
        qc.z(q0)
    elif gname == "h":
        qc.h(q0)
    elif gname == "s":
        qc.s(q0)


def compute_ideal_zzz(ops, n_qubits: int = 3) -> float:
    qc = QuantumCircuit(n_qubits)
    for gname, qubits, theta in ops:
        append_gate(qc, gname, qubits, theta)
    obs = SparsePauliOp.from_list([("Z" * n_qubits, 1.0)])
    return float(np.real(Statevector.from_instruction(qc).expectation_value(obs)))


def reconstruct_keys_and_ideals():
    circuit_keys = []
    ideal_lookup = {}
    total_targets = NUM_CIRCUITS + 1

    for c_idx in range(total_targets):
        rng = np.random.default_rng(2000 + c_idx)
        if c_idx < NUM_CIRCUITS:
            target_ops = generate_random_target_ops(N_QUBITS, 30, seed=500 + c_idx)
        else:
            target_ops = generate_buggy_qft_21gate_ops_for_key_alignment()

        y_tar_ideal = compute_ideal_zzz(target_ops, N_QUBITS)
        train_ops_pool = [sample_clifford_circuit_ops(target_ops, rng) for _ in range(S_POOL)]
        y_tr_ideal_pool = [compute_ideal_zzz(ops, N_QUBITS) for ops in train_ops_pool]
        if c_idx < NUM_CIRCUITS:
            ideal_lookup[c_idx] = (y_tar_ideal, y_tr_ideal_pool)

        for s in range(S_POOL):
            circuit_keys.append((c_idx, "train", s, "base", 1))
        for s in range(S_FOLDED_POOL):
            for j in range(1, J_MAX + 1):
                circuit_keys.append((c_idx, "train", s, "insertion_1d", j))
            for m_name in ["zne_cnot", "geometric"]:
                for j in range(2, J_MAX + 1):
                    circuit_keys.append((c_idx, "train", s, m_name, j))
        for r in range(J_MAX):
            circuit_keys.append((c_idx, "target", r, "base", 1))
        for j in range(1, J_MAX + 1):
            circuit_keys.append((c_idx, "target", 0, "insertion_1d", j))
        for m_name in ["zne_cnot", "geometric"]:
            for j in range(2, J_MAX + 1):
                circuit_keys.append((c_idx, "target", 0, m_name, j))

    chunk_slices = []
    for start in range(0, len(circuit_keys), MULTIPLEX_FACTOR):
        chunk_slices.append(min(MULTIPLEX_FACTOR, len(circuit_keys) - start))
    return circuit_keys, chunk_slices, ideal_lookup


def load_cached_raw_counts() -> Tuple[str, Dict[tuple, dict]]:
    if not os.path.exists(RAW_CACHE_PATH):
        raise FileNotFoundError(f"Offline QPU cache missing: {RAW_CACHE_PATH}")
    print(f"[CACHE HIT] Loading offline QPU data from {RAW_CACHE_PATH}")
    with open(RAW_CACHE_PATH, "r") as f:
        payload = json.load(f)
    backend_name = payload.get("backend", BACKEND_FALLBACK)
    counts_bank = {}
    for rec in payload["records"]:
        key = (int(rec["c_idx"]), rec["role"], int(rec["sample_idx"]), rec["map_name"], int(rec["j_level"]))
        counts_bank[key] = rec["counts"]
    return backend_name, counts_bank


def counts_to_zzz_outcomes(counts: dict) -> np.ndarray:
    outcomes = []
    for bitstr, cnt in counts.items():
        clean_bits = bitstr.replace(" ", "")[-3:]
        val = -1.0 if (clean_bits.count("1") % 2 == 1) else 1.0
        outcomes.extend([val] * int(cnt))
    return np.array(outcomes, dtype=np.float32)


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    dim = X.shape[1]
    reg = lam * np.eye(dim)
    reg[0, 0] = 1e-9
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def evaluate_seed_all_arms(
    shot_bank: dict,
    y_train_pool: list,
    y_target_ideal: float,
    c_idx: int,
    map_name: str,
    budget: int,
    N_shots: int,
    J_max: int,
    mode: str,
    rng: np.random.Generator,
    min_S: int = 5,
    val_ratio: float = 0.20,
    enforce_dof: bool = False,
) -> Dict[str, float]:
    J_candidates = [1] if map_name == "plain" else list(range(1, J_max + 1))
    delta_target = 1 if mode == "Mode_I" else 0
    S_pool_total = len(y_train_pool)
    S_folded_pool = S_FOLDED_POOL

    perm_plain = rng.permutation(S_pool_total)
    perm_folded = rng.permutation(S_folded_pool)
    shot_idx_N = rng.integers(0, N_shots, size=N_shots)

    raw_target = float(np.mean(shot_bank[(c_idx, "target", 0, "base", 1)][shot_idx_N]))
    err_unmit = abs(raw_target - y_target_ideal)

    def get_feature_matrix_and_target(S: int, J: int, cur_map: str):
        perm = perm_plain[:S] if J == 1 else perm_folded[:S]
        X = np.ones((S, J + 1), dtype=float)
        for row_i, s_pool_idx in enumerate(perm):
            for j in range(1, J + 1):
                k_map = "base" if (cur_map in ("plain", "zne_cnot", "geometric") and j == 1) else cur_map
                arr = shot_bank[(c_idx, "train", int(s_pool_idx), k_map, j)]
                X[row_i, j] = float(np.mean(arr[shot_idx_N]))
        y_sub = np.array([y_train_pool[int(idx)] for idx in perm], dtype=float)

        max_admissible_J = 1
        for J_chk in range(2, J_max + 1):
            S_chk = min(S_folded_pool, (budget // (J_chk * N_shots)) - delta_target)
            req_S_chk = max(10, 2 * (J_chk + 1)) if enforce_dof else max(min_S, J_chk + 1)
            if S_chk >= req_S_chk:
                max_admissible_J = J_chk

        if cur_map == "plain":
            n_tar_reps = max_admissible_J if (mode == "Mode_II" and map_name == "plain") else 1
            tar_vals = [
                float(np.mean(shot_bank[(c_idx, "target", r, "base", 1)][shot_idx_N]))
                for r in range(n_tar_reps)
            ]
            f_tar = np.array([1.0, float(np.mean(tar_vals))], dtype=float)
        else:
            f_tar = np.ones(J + 1, dtype=float)
            for j in range(1, J + 1):
                k_map = "base" if (cur_map in ("zne_cnot", "geometric") and j == 1) else cur_map
                f_tar[j] = float(np.mean(shot_bank[(c_idx, "target", 0, k_map, j)][shot_idx_N]))
        return X, y_sub, f_tar, tuple(sorted(int(x) for x in perm))

    candidates = []
    for J in J_candidates:
        K_m = 1 if map_name == "plain" else J
        max_avail = S_pool_total if J == 1 else S_folded_pool
        S = min(max_avail, (budget // (K_m * N_shots)) - delta_target)
        req_S = max(10, 2 * (J + 1)) if (enforce_dof and J >= 2) else max(min_S, J + 1)
        if S >= req_S:
            for lam in LAM_GRID:
                candidates.append((S, J, lam))

    if not candidates:
        S_fb = min(S_pool_total, (budget // N_shots) - delta_target)
        for lam in LAM_GRID:
            candidates.append((S_fb, 1, lam))

    # Fixed J=2 (or fallback J=1), lam=1e-3 selection-free baseline + Equal-4pt-Grid Oracle (M3d)
    S_j2 = min(S_folded_pool, (budget // (2 * N_shots)) - delta_target)
    req_S_a = max(10, 6) if enforce_dof else max(min_S, 3)
    if map_name == "plain":
        S_eq4, J_eq4, cur_map_eq4 = min(S_pool_total, (budget // N_shots) - delta_target), 1, "plain"
    elif S_j2 >= req_S_a:
        S_eq4, J_eq4, cur_map_eq4 = S_j2, 2, map_name
    else:
        S_eq4, J_eq4, cur_map_eq4 = min(S_pool_total, (budget // N_shots) - delta_target), 1, "plain"

    Xf, yf, ftf, _ = get_feature_matrix_and_target(S_eq4, J_eq4, cur_map_eq4)
    wf = fit_ridge(Xf, yf, 1e-3)
    pred_a_raw = float(ftf @ wf)
    pred_a = float(np.clip(pred_a_raw, -1.0, 1.0))

    best_e_eq4_err = float("inf")
    pred_e_eq4 = 0.0
    for lam in LAM_GRID:
        w_eq = fit_ridge(Xf, yf, lam)
        p_eq = float(np.clip(float(ftf @ w_eq), -1.0, 1.0))
        e_eq = abs(p_eq - y_target_ideal)
        if e_eq < best_e_eq4_err:
            best_e_eq4_err = e_eq
            pred_e_eq4 = p_eq

    best_val_loss = float("inf")
    best_d_val = float("inf")
    best_f_val = float("inf")
    best_e_err = float("inf")
    pred_b, pred_c, pred_d, pred_f, pred_e = 0.0, 0.0, 0.0, 0.0, 0.0
    pred_c_raw, pred_d_raw = 0.0, 0.0
    subset_c = ()

    for (S, J, lam) in candidates:
        cur_map = "plain" if J == 1 else map_name
        X, y_sub, f_tar, perm_tuple = get_feature_matrix_and_target(S, J, cur_map)
        dim = X.shape[1]
        reg_mat = lam * np.eye(dim)
        reg_mat[0, 0] = 1e-9
        A_inv = np.linalg.inv(X.T @ X + reg_mat)
        w_full = A_inv @ (X.T @ y_sub)
        y_hat_raw = float(f_tar @ w_full)
        y_hat_full = float(np.clip(y_hat_raw, -1.0, 1.0))

        # Arm B (No-Refit) & Arm C (Refit)
        s_tr = max(2, int(np.floor((1.0 - val_ratio) * S)))
        if S - s_tr < 1:
            s_tr = S - 1
        w_tr = fit_ridge(X[:s_tr], y_sub[:s_tr], lam)
        val_loss = float(np.mean(np.abs(X[s_tr:] @ w_tr - y_sub[s_tr:])))
        y_hat_norefit = float(np.clip(f_tar @ w_tr, -1.0, 1.0))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            pred_b = y_hat_norefit
            pred_c = y_hat_full
            pred_c_raw = y_hat_raw
            subset_c = (J, perm_tuple)

        # Arm D: 5-fold CV + full-data refit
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

        # Arm F: Exact LOOCV + full-data refit
        preds_tr = X @ w_full
        h_diag = np.sum((X @ A_inv) * X, axis=1)
        denom = 1.0 - h_diag
        if not np.any(denom <= 1e-8):
            val_f = float(np.mean(np.abs((y_sub - preds_tr) / denom)))
            if np.isfinite(val_f) and val_f < best_f_val:
                best_f_val = val_f
                pred_f = y_hat_full

        # Arm E: Oracle
        err_e = abs(y_hat_full - y_target_ideal)
        if err_e < best_e_err:
            best_e_err = err_e
            pred_e = y_hat_full

    return {
        "unmitigated": err_unmit,
        "arm_a": abs(pred_a - y_target_ideal),
        "arm_b": abs(pred_b - y_target_ideal),
        "arm_c": abs(pred_c - y_target_ideal),
        "arm_c_unclipped": abs(pred_c_raw - y_target_ideal),
        "arm_c_clip_hit": 1.0 if abs(pred_c_raw) > 1.0 else 0.0,
        "arm_d": abs(pred_d - y_target_ideal),
        "arm_d_unclipped": abs(pred_d_raw - y_target_ideal),
        "arm_d_clip_hit": 1.0 if abs(pred_d_raw) > 1.0 else 0.0,
        "arm_f": abs(pred_f - y_target_ideal),
        "arm_e": abs(pred_e - y_target_ideal),
        "arm_e_eq4": abs(pred_e_eq4 - y_target_ideal),
        "subset_c": subset_c,
    }


def circuit_level_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 2000, seed: int = 42):
    """
    M6 Fix: Circuit-level unit of analysis.
    1. Average over the 30 resampled pool permutations within each circuit first.
    2. Compute point estimate and bootstrap 95% CI strictly across the N independent circuits.
    """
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
        boot_stats = np.sqrt(np.mean(sampled ** 2, axis=1))
    else:
        boot_stats = np.mean(sampled, axis=1)
    return point, float(np.percentile(boot_stats, 2.5)), float(np.percentile(boot_stats, 97.5))


def monotone_holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, p_adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def summarize_matrix(err_mat: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    rmse, ci_r_lo, ci_r_hi = circuit_level_bootstrap_ci(err_mat, "rmse")
    mae, ci_m_lo, ci_m_hi = circuit_level_bootstrap_ci(err_mat, "mae")
    return rmse, ci_r_lo, ci_r_hi, mae, ci_m_lo, ci_m_hi


def compute_subset_diversity(subsets_per_circuit: List[List[tuple]]) -> Tuple[float, float, float]:
    """
    Computes across N circuits:
      - mean number of unique training subsets (out of 30 resampled seeds),
      - mean Kish effective number of unique subsets (1 / sum p_u^2),
      - mean pairwise Jaccard overlap across the 30 resampled subsets.
    """
    uniq_counts, kish_counts, jaccards = [], [], []
    for subs in subsets_per_circuit:
        counts = {}
        sets = []
        for j_val, perm_t in subs:
            key = (j_val, perm_t)
            counts[key] = counts.get(key, 0) + 1
            sets.append(set(perm_t))
        uniq_counts.append(len(counts))
        probs = np.array(list(counts.values()), dtype=float) / len(subs)
        kish_counts.append(1.0 / float(np.sum(probs ** 2)))
        pair_j = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                pair_j.append(len(sets[i] & sets[j]) / u if u > 0 else 1.0)
        jaccards.append(float(np.mean(pair_j)) if pair_j else 1.0)
    return float(np.mean(uniq_counts)), float(np.mean(kish_counts)), float(np.mean(jaccards))


def run_mode_evaluation(
    shot_bank: dict,
    ideal_lookup: dict,
    backend_name: str,
    mode: str,
    min_S: int,
    val_ratio: float = 0.20,
    budgets: List[int] = None,
    enforce_dof: bool = False,
    rule_label: str = None,
):
    if budgets is None:
        budgets = BUDGETS
    if rule_label is None:
        rule_label = "DoF_Strict" if enforce_dof else f"S>={min_S}"
    summary_rows = []
    stat_rows = []
    vs_unmit_rows = []
    tax_rows = []
    eff_rows = []

    for budget in budgets:
        b_idx = BUDGETS.index(budget)
        err_a = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_b = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_c = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_c_unclip = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        clip_c = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_d = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_f = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_e = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_e_eq4 = {m: np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT)) for m in METHODS}
        err_unmit = np.zeros((NUM_CIRCUITS, SEEDS_PER_CIRCUIT))
        subsets_c = {m: [[] for _ in range(NUM_CIRCUITS)] for m in METHODS}

        for c_idx in range(NUM_CIRCUITS):
            y_tar_ideal, y_tr_pool = ideal_lookup[c_idx]
            for s_idx in range(SEEDS_PER_CIRCUIT):
                for m in METHODS:
                    seed_rng = np.random.default_rng(qpu_seed_for_circuit(c_idx, s_idx))
                    res = evaluate_seed_all_arms(
                        shot_bank, y_tr_pool, y_tar_ideal, c_idx, m,
                        budget, N_SHOTS, J_MAX, mode, seed_rng,
                        min_S=min_S, val_ratio=val_ratio, enforce_dof=enforce_dof,
                    )
                    err_a[m][c_idx, s_idx] = res["arm_a"]
                    err_b[m][c_idx, s_idx] = res["arm_b"]
                    err_c[m][c_idx, s_idx] = res["arm_c"]
                    err_c_unclip[m][c_idx, s_idx] = res["arm_c_unclipped"]
                    clip_c[m][c_idx, s_idx] = res["arm_c_clip_hit"]
                    err_d[m][c_idx, s_idx] = res["arm_d"]
                    err_f[m][c_idx, s_idx] = res["arm_f"]
                    err_e[m][c_idx, s_idx] = res["arm_e"]
                    err_e_eq4[m][c_idx, s_idx] = res["arm_e_eq4"]
                    subsets_c[m][c_idx].append(res["subset_c"])
                    if m == "plain":
                        err_unmit[c_idx, s_idx] = res["unmitigated"]

        u_rmse, u_rlo, u_rhi, u_mae, u_mlo, u_mhi = summarize_matrix(err_unmit)
        summary_rows.append({
            "Backend": backend_name, "Mode": mode, "Min_S_Rule": rule_label, "Budget_B": budget,
            "Feature_Map": "unmitigated",
            "Arm_C_RMSE_val": u_rmse, "Arm_C_RMSE_lo": u_rlo, "Arm_C_RMSE_hi": u_rhi,
            "Arm_C_MAE_val": u_mae, "Arm_C_MAE_lo": u_mlo, "Arm_C_MAE_hi": u_mhi,
            "Arm_D_RMSE_val": u_rmse, "Arm_D_RMSE_lo": u_rlo, "Arm_D_RMSE_hi": u_rhi,
            "Arm_D_MAE_val": u_mae, "Arm_D_MAE_lo": u_mlo, "Arm_D_MAE_hi": u_mhi,
            "Arm_F_RMSE_val": u_rmse, "Arm_F_RMSE_lo": u_rlo, "Arm_F_RMSE_hi": u_rhi,
            "Arm_A_J2_RMSE_val": u_rmse, "Arm_C_Unclipped_RMSE": u_rmse, "Arm_C_Clip_Hit_Frac": 0.0,
            "Arm_C_RMSE": f"{u_rmse:.4f} [{u_rlo:.4f}, {u_rhi:.4f}]",
            "Arm_C_MAE": f"{u_mae:.4f} [{u_mlo:.4f}, {u_mhi:.4f}]",
            "Arm_D_RMSE": f"{u_rmse:.4f} [{u_rlo:.4f}, {u_rhi:.4f}]",
            "Arm_D_MAE": f"{u_mae:.4f} [{u_mlo:.4f}, {u_mhi:.4f}]",
            "Arm_F_RMSE": f"{u_rmse:.4f} [{u_rlo:.4f}, {u_rhi:.4f}]",
        })

        for m in METHODS:
            label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
            c_rmse, c_rlo, c_rhi, c_mae, c_mlo, c_mhi = summarize_matrix(err_c[m])
            d_rmse, d_rlo, d_rhi, d_mae, d_mlo, d_mhi = summarize_matrix(err_d[m])
            f_rmse, f_rlo, f_rhi, f_mae, f_mlo, f_mhi = summarize_matrix(err_f[m])
            a_rmse, _, _, _, _, _ = summarize_matrix(err_a[m])
            c_unclip_rmse = float(np.sqrt(np.mean(err_c_unclip[m] ** 2)))
            c_clip_frac = float(np.mean(clip_c[m]))

            summary_rows.append({
                "Backend": backend_name, "Mode": mode, "Min_S_Rule": rule_label, "Budget_B": budget,
                "Feature_Map": label,
                "Arm_C_RMSE_val": c_rmse, "Arm_C_RMSE_lo": c_rlo, "Arm_C_RMSE_hi": c_rhi,
                "Arm_C_MAE_val": c_mae, "Arm_C_MAE_lo": c_mlo, "Arm_C_MAE_hi": c_mhi,
                "Arm_D_RMSE_val": d_rmse, "Arm_D_RMSE_lo": d_rlo, "Arm_D_RMSE_hi": d_rhi,
                "Arm_D_MAE_val": d_mae, "Arm_D_MAE_lo": d_mlo, "Arm_D_MAE_hi": d_mhi,
                "Arm_F_RMSE_val": f_rmse, "Arm_F_RMSE_lo": f_rlo, "Arm_F_RMSE_hi": f_rhi,
                "Arm_A_J2_RMSE_val": a_rmse, "Arm_C_Unclipped_RMSE": c_unclip_rmse, "Arm_C_Clip_Hit_Frac": c_clip_frac,
                "Arm_C_RMSE": f"{c_rmse:.4f} [{c_rlo:.4f}, {c_rhi:.4f}]",
                "Arm_C_MAE": f"{c_mae:.4f} [{c_mlo:.4f}, {c_mhi:.4f}]",
                "Arm_D_RMSE": f"{d_rmse:.4f} [{d_rlo:.4f}, {d_rhi:.4f}]",
                "Arm_D_MAE": f"{d_mae:.4f} [{d_mlo:.4f}, {d_mhi:.4f}]",
                "Arm_F_RMSE": f"{f_rmse:.4f} [{f_rlo:.4f}, {f_rhi:.4f}]",
            })

            b_rmse, _, _, b_mae, _, _ = summarize_matrix(err_b[m])
            e_rmse, _, _, e_mae, _, _ = summarize_matrix(err_e[m])
            e_eq4_rmse, _, _, e_eq4_mae, _, _ = summarize_matrix(err_e_eq4[m])
            tax_rows.append({
                "Backend": backend_name, "Mode": mode, "Min_S_Rule": rule_label,
                "Split_Ratio": f"{int((1-val_ratio)*100)}/{int(val_ratio*100)}",
                "Budget_B": budget, "Feature_Map": label,
                "Arm_E_Oracle_RMSE": e_rmse, "Arm_E_Oracle_MAE": e_mae,
                "Arm_E_Eq4_Oracle_RMSE": e_eq4_rmse, "Arm_E_Eq4_Oracle_MAE": e_eq4_mae,
                "Arm_B_NoRefit_RMSE": b_rmse, "Arm_B_NoRefit_MAE": b_mae,
                "Arm_C_Refit_RMSE": c_rmse, "Arm_C_Refit_MAE": c_mae,
                "Arm_D_CVRefit_RMSE": d_rmse, "Arm_D_CVRefit_MAE": d_mae,
                "Arm_F_LOOCV_RMSE": f_rmse, "Arm_F_LOOCV_MAE": f_mae,
                "Val_Tax_MAE_B_minus_E": b_mae - e_mae,
                "Val_Tax_RMSE_B_minus_E": b_rmse - e_rmse,
                "Val_Tax_MAE_C_minus_E": c_mae - e_mae,
                "Val_Tax_RMSE_C_minus_E": c_rmse - e_rmse,
                "Val_Tax_MAE_B_minus_E_Eq4": b_mae - e_eq4_mae,
                "Val_Tax_RMSE_B_minus_E_Eq4": b_rmse - e_eq4_rmse,
                "Val_Tax_MAE_C_minus_E_Eq4": c_mae - e_eq4_mae,
                "Val_Tax_RMSE_C_minus_E_Eq4": c_rmse - e_eq4_rmse,
                "Refit_Gain_MAE_B_minus_C": b_mae - c_mae,
                "Refit_Gain_RMSE_B_minus_C": b_rmse - c_rmse,
            })

            if abs(val_ratio - 0.20) < 1e-9:
                uniq_m, kish_m, jacc_m = compute_subset_diversity(subsets_c[m])
                eff_rows.append({
                    "Mode": mode, "Min_S_Rule": rule_label, "Budget_B": budget,
                    "Feature_Map": label, "Unique_Subsets_of_30": uniq_m,
                    "Kish_Effective_Subsets": kish_m, "Mean_Pairwise_Jaccard": jacc_m,
                })

        for arm_label, store in [("Arm_C", err_c), ("Arm_D", err_d), ("Arm_F", err_f)]:
            plain_circ_rmse = np.sqrt(np.mean(store["plain"] ** 2, axis=1))
            plain_circ_mae = np.mean(store["plain"], axis=1)
            for m in ["geometric", "zne_cnot", "insertion_1d"]:
                fold_circ_rmse = np.sqrt(np.mean(store[m] ** 2, axis=1))
                fold_circ_mae = np.mean(store[m], axis=1)
                diff_r = fold_circ_rmse - plain_circ_rmse
                diff_m = fold_circ_mae - plain_circ_mae

                mean_diff_r = float(np.mean(diff_r))
                std_diff_r = float(np.std(diff_r, ddof=1))
                cohen_d_r = mean_diff_r / std_diff_r if std_diff_r > 1e-12 else 0.0

                mean_diff_m = float(np.mean(diff_m))
                std_diff_m = float(np.std(diff_m, ddof=1))
                cohen_d_m = mean_diff_m / std_diff_m if std_diff_m > 1e-12 else 0.0

                if np.allclose(diff_r, 0.0):
                    w_r, p_r = 0.0, 1.0
                else:
                    res_w = wilcoxon(diff_r, zero_method="wilcox", alternative="two-sided")
                    w_r, p_r = float(res_w.statistic), float(res_w.pvalue)

                if np.allclose(diff_m, 0.0):
                    w_m, p_m = 0.0, 1.0
                else:
                    res_wm = wilcoxon(diff_m, zero_method="wilcox", alternative="two-sided")
                    w_m, p_m = float(res_wm.statistic), float(res_wm.pvalue)

                stat_rows.append({
                    "Backend": backend_name, "Mode": mode, "Min_S_Rule": rule_label,
                    "Arm": arm_label, "Budget_B": budget, "Comparison": f"{m} vs Plain",
                    "Mean_Delta_RMSE": mean_diff_r, "Cohens_d_RMSE": cohen_d_r,
                    "W_Stat_RMSE": w_r, "p_raw_RMSE": p_r,
                    "Mean_Delta_MAE": mean_diff_m, "Cohens_d_MAE": cohen_d_m,
                    "W_Stat_MAE": w_m, "p_raw_MAE": p_m,
                })

        # Paired Mitigated vs Unmitigated (Raw Hardware) tests per circuit (Item 2 Round 2B)
        unmit_circ_rmse = np.sqrt(np.mean(err_unmit ** 2, axis=1))
        unmit_circ_mae = np.mean(err_unmit, axis=1)
        rng_ci = np.random.default_rng(42)
        c_boot_idx = rng_ci.integers(0, NUM_CIRCUITS, size=(2000, NUM_CIRCUITS))
        for arm_label, store in [("Arm_C", err_c), ("Arm_D", err_d), ("Arm_F", err_f)]:
            for m_cmp in ["plain", "zne_cnot"]:
                mit_circ_rmse = np.sqrt(np.mean(store[m_cmp] ** 2, axis=1))
                mit_circ_mae = np.mean(store[m_cmp], axis=1)
                diff_r = mit_circ_rmse - unmit_circ_rmse
                diff_m = mit_circ_mae - unmit_circ_mae
                mean_diff_r = float(np.mean(diff_r))
                std_diff_r = float(np.std(diff_r, ddof=1))
                cohen_d_r = mean_diff_r / std_diff_r if std_diff_r > 1e-12 else 0.0
                boot_deltas = np.mean(diff_r[c_boot_idx], axis=1)
                ci_lo_r = float(np.percentile(boot_deltas, 2.5))
                ci_hi_r = float(np.percentile(boot_deltas, 97.5))
                if np.allclose(diff_r, 0.0):
                    w_r, p_r = 0.0, 1.0
                else:
                    res_w = wilcoxon(diff_r, zero_method="wilcox", alternative="two-sided")
                    w_r, p_r = float(res_w.statistic), float(res_w.pvalue)
                vs_unmit_rows.append({
                    "Backend": backend_name, "Mode": mode, "Min_S_Rule": rule_label,
                    "Arm": arm_label, "Budget_B": budget, "Feature_Map": m_cmp,
                    "Comparison": f"{m_cmp} vs Unmitigated",
                    "Mean_Delta_RMSE": mean_diff_r, "Delta_RMSE_CI_lo": ci_lo_r, "Delta_RMSE_CI_hi": ci_hi_r,
                    "Cohens_d_RMSE": cohen_d_r, "W_Stat_RMSE": w_r, "p_raw_RMSE": p_r,
                    "Mean_Delta_MAE": float(np.mean(diff_m)),
                    "Cohens_d_MAE": float(np.mean(diff_m) / max(1e-12, float(np.std(diff_m, ddof=1)))),
                    "W_Stat_MAE": 0.0 if np.allclose(diff_m, 0.0) else float(wilcoxon(diff_m, zero_method="wilcox", alternative="two-sided").statistic),
                    "p_raw_MAE": 1.0 if np.allclose(diff_m, 0.0) else float(wilcoxon(diff_m, zero_method="wilcox", alternative="two-sided").pvalue),
                })

    return summary_rows, stat_rows, tax_rows, eff_rows, vs_unmit_rows


def main():
    _, _, ideal_lookup = reconstruct_keys_and_ideals()
    backend_name, counts_bank = load_cached_raw_counts()
    shot_bank = {k: counts_to_zzz_outcomes(v) for k, v in counts_bank.items()}

    m1_rows_dof, m1_stats_dof, m1_tax_dof, m1_eff_dof, m1_unmit_dof = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_I", min_S=5, enforce_dof=True, rule_label="DoF_Strict"
    )
    m2_rows_dof, m2_stats_dof, m2_tax_dof, m2_eff_dof, m2_unmit_dof = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_II", min_S=5, enforce_dof=True, rule_label="DoF_Strict"
    )
    m1_rows_s5, m1_stats_s5, m1_tax_s5, m1_eff_s5, m1_unmit_s5 = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_I", min_S=5
    )
    m2_rows_s5, m2_stats_s5, m2_tax_s5, m2_eff_s5, m2_unmit_s5 = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_II", min_S=5
    )
    m1_rows_s4_10k, _, _, m1_eff_s4, _ = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_I", min_S=4, budgets=[10000]
    )
    _, m1_stats_s4_full, _, _, _ = run_mode_evaluation(
        shot_bank, ideal_lookup, backend_name, "Mode_I", min_S=4
    )

    vs_unmit_df = pd.DataFrame(m1_unmit_dof + m2_unmit_dof + m1_unmit_s5 + m2_unmit_s5)
    for (mode, rule, arm, fmap), idx in vs_unmit_df.groupby(["Mode", "Min_S_Rule", "Arm", "Feature_Map"]).groups.items():
        vs_unmit_df.loc[idx, "p_Holm_RMSE_m3"] = monotone_holm_bonferroni(vs_unmit_df.loc[idx, "p_raw_RMSE"].tolist())
    # Non-redundant Mode I/II Strict DoF Mitigated vs Unmitigated family (excludes 10k/20k ZNE duplicates that equal Plain)
    vs_unmit_df["p_Holm_RMSE_nondup"] = np.nan
    for (mode, rule, arm), idx in vs_unmit_df.groupby(["Mode", "Min_S_Rule", "Arm"]).groups.items():
        sub = vs_unmit_df.loc[list(idx)]
        keep_mask = (
            (sub["Feature_Map"] == "plain")
            | (sub["Budget_B"] >= 30000)
            | ((mode == "Mode_II") & (sub["Budget_B"] >= 20000))
            | ((rule != "DoF_Strict") & (sub["Budget_B"] >= 20000))
        )
        keep_idx = sub[keep_mask].index
        if len(keep_idx) > 0:
            vs_unmit_df.loc[keep_idx, "p_Holm_RMSE_nondup"] = monotone_holm_bonferroni(vs_unmit_df.loc[keep_idx, "p_raw_RMSE"].tolist())
    vs_unmit_df["p_Holm_RMSE_nondup"] = vs_unmit_df["p_Holm_RMSE_nondup"].fillna(vs_unmit_df["p_Holm_RMSE_m3"])

    df_m1 = pd.DataFrame(m1_rows_dof + m1_rows_s5 + m1_rows_s4_10k)
    df_m2 = pd.DataFrame(m2_rows_dof + m2_rows_s5)
    eff_df = pd.DataFrame(m1_eff_dof + m2_eff_dof + m1_eff_s5 + m2_eff_s5 + m1_eff_s4)

    stat_df = pd.DataFrame(m1_stats_dof + m2_stats_dof + m1_stats_s5 + m2_stats_s5 + m1_stats_s4_full)
    for (mode, rule, arm), idx in stat_df.groupby(["Mode", "Min_S_Rule", "Arm"]).groups.items():
        stat_df.loc[idx, "p_Holm_RMSE"] = monotone_holm_bonferroni(stat_df.loc[idx, "p_raw_RMSE"].tolist())
        stat_df.loc[idx, "p_Holm_MAE"] = monotone_holm_bonferroni(stat_df.loc[idx, "p_raw_MAE"].tolist())
        idx_list = list(idx)
        sub_g = stat_df.loc[idx_list]
        nondeg = sub_g[sub_g["Mean_Delta_RMSE"].abs() > 1e-12]
        stat_df.loc[idx_list, "p_Holm_NonDeg_RMSE"] = 1.0
        if len(nondeg) > 0:
            stat_df.loc[nondeg.index, "p_Holm_NonDeg_RMSE"] = monotone_holm_bonferroni(nondeg["p_raw_RMSE"].tolist())

    tax_all = list(m1_tax_dof) + list(m2_tax_dof) + list(m1_tax_s5) + list(m2_tax_s5)
    for val_ratio in [0.30, 0.10]:
        for mode in ["Mode_I", "Mode_II"]:
            _, _, t_rows_dof, _, _ = run_mode_evaluation(
                shot_bank, ideal_lookup, backend_name, mode, min_S=5, val_ratio=val_ratio, enforce_dof=True, rule_label="DoF_Strict"
            )
            _, _, t_rows, _, _ = run_mode_evaluation(
                shot_bank, ideal_lookup, backend_name, mode, min_S=5, val_ratio=val_ratio
            )
            tax_all.extend(t_rows_dof)
            tax_all.extend(t_rows)
    tax_df = pd.DataFrame(tax_all)

    for name, df in [
        ("qpu_mode1_confirmatory_full.csv", df_m1),
        ("qpu_mode2_confirmatory_full.csv", df_m2),
        ("qpu_hypothesis_tests_holm_full.csv", stat_df),
        ("qpu_vs_unmitigated_tests.csv", vs_unmit_df),
        ("qpu_validation_tax.csv", tax_df),
        ("qpu_effective_subsets.csv", eff_df),
    ]:
        assert len(df) > 0 and not df.isna().any().any()
        out_path = os.path.join(RESULTS_DIR, name)
        df.to_csv(out_path, index=False)
        print(f"[WROTE] {out_path} ({len(df)} rows)")

    print("\n=== CIRCUIT-LEVEL MODE I (S>=5) ===")
    print(df_m1[df_m1["Min_S_Rule"] == "S>=5"][["Budget_B", "Feature_Map", "Arm_C_RMSE", "Arm_D_RMSE", "Arm_F_RMSE", "Arm_A_J2_RMSE_val"]].to_string(index=False))
    print("\n=== EFFECTIVE UNIQUE SUBSETS (OUT OF 30 RESAMPLED SEEDS) ===")
    print(eff_df[eff_df["Min_S_Rule"] == "S>=5"].to_string(index=False))


if __name__ == "__main__":
    main()
