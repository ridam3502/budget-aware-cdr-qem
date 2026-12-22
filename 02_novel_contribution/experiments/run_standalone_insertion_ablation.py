#!/usr/bin/env python3
"""
Phase 2.1 Confirmatory Simulator Ablation:
Compares:
1. Standalone Insertion CDR (Eq. 17 of Perez-Guijarro et al., IEEE TQE 2026:
   V^{t_j} = RX(t_j * pi/8) on wire 0, ZERO CNOT folding) vs. Plain, 1D Insertion
   (wire 1 sequential RX(pi/8)^t), Partial CNOT folding (lambda_i = 1 + 2(i-1)/k),
   and Global CNOT folding.
2. Channel-weighted Clifford sampling (Eqs. 8-10: generate_clifford_distribution_U
   over {I, X, Y, Z, sqrt(X), sqrt(Y), sqrt(Z)}) vs. Uniform Clifford sampling
   ({I, X, Y, Z, H, S}).

Uses exact 3-qubit (8x8) open-system density-matrix evolution (verified against
PennyLane default.mixed to < 1e-13 at startup) + Binomial(N=1000) projective
measurement sampling, parallelized across CPU cores.

Saves results to 02_novel_contribution/results/sim_standalone_insertion_ablation.csv.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pennylane as qml
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath("01_base_paper/scripts"))
sys.path.append(os.path.abspath("02_novel_contribution/experiments"))

import library_QEM
from library_QEM import (
    circuit_3_CNOT,
    circuit_3_CNOT_individual,
    circuit_ideal,
    generate_clifford,
    generate_clifford_distribution_U,
    generate_mask,
    noisy_circuit,
)
from phase3_circuit_generator import get_preregistered_circuits
from selection_protocols import (
    evaluate_matched_plain_parity,
    get_candidate_configs,
    run_arm_C_val_refit,
    run_arm_D_cv_refit,
    run_arm_E_oracle,
)


# =====================================================================
# EXACT 3-QUBIT DENSITY MATRIX ENGINE (EQUIVALENT TO PENNYLANE)
# =====================================================================
_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_H2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
_S2 = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
_SX2 = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
_SY2 = _S2 @ _SX2 @ _S2.conj().T

_Z3_DIAG = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.float64)


def _embed_1q(u2: np.ndarray, wire: int) -> np.ndarray:
    mats = [_I2, _I2, _I2]
    mats[wire] = u2
    return np.kron(np.kron(mats[0], mats[1]), mats[2])


_PAULIS_1Q = [
    [_embed_1q(_X2, w), _embed_1q(_Y2, w), _embed_1q(_Z2, w)]
    for w in range(3)
]

_FIXED_1Q_8X8 = {
    5: [_embed_1q(_X2, w) for w in range(3)],
    6: [_embed_1q(_Y2, w) for w in range(3)],
    7: [_embed_1q(_Z2, w) for w in range(3)],
    8: [np.eye(8, dtype=np.complex128) for _ in range(3)],
    9: [_embed_1q(_H2, w) for w in range(3)],
    10: [_embed_1q(_S2, w) for w in range(3)],
    11: [_embed_1q(_SX2, w) for w in range(3)],
    12: [_embed_1q(_SY2, w) for w in range(3)],
}


def _build_cnot_8x8(ctrl: int, targ: int) -> np.ndarray:
    u = np.zeros((8, 8), dtype=np.complex128)
    for b in range(8):
        bits = [(b >> (2 - q)) & 1 for q in range(3)]
        if bits[ctrl] == 1:
            bits[targ] ^= 1
        b_out = (bits[0] << 2) | (bits[1] << 1) | bits[2]
        u[b_out, b] = 1.0
    return u


_CNOT_8X8 = {
    (c, t): _build_cnot_8x8(c, t)
    for c in range(3) for t in range(3) if c != t
}


def _rx2(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), -1j * np.sin(theta / 2.0)
    return np.array([[c, s], [s, c]], dtype=np.complex128)


def _ry2(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz2(theta: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=np.complex128)


def _apply_depol_1q(rho: np.ndarray, wire: int, p: float) -> np.ndarray:
    if p <= 0.0:
        return rho
    px, py, pz = _PAULIS_1Q[wire]
    return (1.0 - p) * rho + (p / 3.0) * (px @ rho @ px + py @ rho @ py + pz @ rho @ pz)


def exact_noisy_expval(sequence_gates, sequence_wires, sequence_angles, p_cnot: float = 0.075) -> float:
    rho = np.zeros((8, 8), dtype=np.complex128)
    rho[0, 0] = 1.0
    w0_list, w1_list = sequence_wires[0], sequence_wires[1]
    for i in range(len(sequence_gates)):
        g = int(sequence_gates[i])
        q0 = int(w0_list[i])
        if g == 4:
            q1 = int(w1_list[i])
            u = _CNOT_8X8[(q0, q1)]
            rho = u @ rho @ u.T
            rho = _apply_depol_1q(rho, q0, p_cnot)
            rho = _apply_depol_1q(rho, q1, p_cnot)
        elif g in (1, 2, 3):
            phi = float(sequence_angles[i])
            u2 = _rx2(phi) if g == 1 else (_ry2(phi) if g == 2 else _rz2(phi))
            u = _embed_1q(u2, q0)
            rho = u @ rho @ u.conj().T
        elif g in _FIXED_1Q_8X8:
            if g != 8:
                u = _FIXED_1Q_8X8[g][q0]
                rho = u @ rho @ u.conj().T
    return float(np.real(np.dot(np.diag(rho), _Z3_DIAG)))


def sample_expval(expval: float, N: int, rng: np.random.Generator) -> float:
    p_plus = float(np.clip(0.5 * (1.0 + expval), 0.0, 1.0))
    k = int(rng.binomial(N, p_plus))
    return (2.0 * k - N) / float(N)


def verify_against_pennylane(p_cnot: float = 0.075):
    library_QEM.p_CNOT = p_cnot
    dev_exact = qml.device("default.mixed", wires=3)

    @qml.qnode(dev_exact)
    def pl_exact(sg, sw, sa):
        noisy_circuit(sg, sw, sa, 1)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2))

    circuits, _ = get_preregistered_circuits(n_circuits=2, base_seed=1000)
    for c_info in circuits:
        g, w, a = c_info["target_circuit"]
        pl_val = float(pl_exact(g, w, a))
        np_val = exact_noisy_expval(g, w, a, p_cnot=p_cnot)
        assert abs(pl_val - np_val) < 1e-13, f"Mismatch vs PennyLane: {pl_val} vs {np_val}"


# =====================================================================
# FEATURE EVALUATION & WORKER
# =====================================================================
def eval_ins_1d_fast(g, w, a, t_rep: int, p_cnot: float, N: int, rng: np.random.Generator) -> float:
    if t_rep == 0:
        return sample_expval(exact_noisy_expval(g, w, a, p_cnot), N, rng)
    l = len(g)
    mid = int(np.floor(l / 2))
    ng = np.concatenate([g[:mid], np.full(t_rep, 1, dtype=g.dtype), g[mid:]])
    nw0 = list(w[0][:mid]) + [1] * t_rep + list(w[0][mid:])
    nw1 = list(w[1][:mid]) + [2] * t_rep + list(w[1][mid:])
    na = np.concatenate([a[:mid], np.full(t_rep, np.pi / 8.0), a[mid:]])
    return sample_expval(exact_noisy_expval(ng, [nw0, nw1], na, p_cnot), N, rng)


def eval_ins_standalone_fast(g, w, a, t_rep: int, p_cnot: float, N: int, rng: np.random.Generator) -> float:
    if t_rep == 0:
        return sample_expval(exact_noisy_expval(g, w, a, p_cnot), N, rng)
    l = len(g)
    mid = int(round(l / 2))
    ng = np.concatenate([g[:mid], np.array([1], dtype=g.dtype), g[mid:]])
    nw0 = list(w[0][:mid]) + [0] + list(w[0][mid:])
    nw1 = list(w[1][:mid]) + [1] + list(w[1][mid:])
    na = np.concatenate([a[:mid], np.array([t_rep * (np.pi / 8.0)]), a[mid:]])
    return sample_expval(exact_noisy_expval(ng, [nw0, nw1], na, p_cnot), N, rng)


def evaluate_method_arm(tr_f, tgt_f, y_train, y_ideal, B, N, map_name_for_acct, J_max, S_cap, include_target, arm_name):
    cands = get_candidate_configs(
        B, N, map_name_for_acct, J_max=J_max, S_cap=S_cap,
        include_target_in_budget=include_target, min_S=5,
    )
    if arm_name == "arm_C_val_refit":
        return run_arm_C_val_refit(tr_f, tgt_f, y_train, y_ideal, cands, map_name_for_acct, val_ratio=0.20)
    elif arm_name == "arm_D_cv_refit":
        return run_arm_D_cv_refit(tr_f, tgt_f, y_train, y_ideal, cands, map_name_for_acct, K_folds=5)
    elif arm_name == "arm_E_oracle":
        return run_arm_E_oracle(tr_f, tgt_f, y_train, y_ideal, cands, map_name_for_acct)
    raise ValueError(arm_name)


def run_single_circuit_worker(task_args):
    c_i, c_info, num_seeds, budgets, p_cnot = task_args
    target_circuit = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]
    gates_seq, wires_seq, angles_seq = target_circuit

    N = 1000
    J_max = 7
    S_max = 200
    S_max_folded = 100
    B_max = max(budgets)

    methods = ["plain", "zne_cnot_partial", "zne_cnot_global", "insertion_basepaper", "insertion_standalone"]
    folded_methods = [m for m in methods if m != "plain"]
    arms = ["arm_C_val_refit", "arm_D_cv_refit", "arm_E_oracle"]
    samplers = ["uniform", "weighted"]
    modes = ["mode_i_inclusive", "mode_ii_parity"]

    out_errs = {}
    for samp in samplers:
        for mode in modes:
            for arm in arms:
                for B in budgets:
                    for m in methods:
                        out_errs[(samp, mode, arm, B, m)] = np.zeros(num_seeds)
                    if mode == "mode_ii_parity":
                        for fm in folded_methods:
                            out_errs[(samp, mode, arm, B, f"plain_matched_{fm}")] = np.zeros(num_seeds)

    for s_i, seed in enumerate(range(1, num_seeds + 1)):
        for samp in samplers:
            rng_seed = seed + (100000 if samp == "weighted" else 0) + c_i * 1000
            np.random.seed(rng_seed)
            shot_rng = np.random.default_rng(rng_seed)

            training_set = []
            y_train_list = []
            for _ in range(S_max):
                if samp == "uniform":
                    c = generate_clifford(gates_seq, t=3)
                else:
                    mask = generate_mask(gates_seq, t=3)
                    c, _, _ = generate_clifford_distribution_U(gates_seq, angles_seq, mask)
                training_set.append(c)
                y_train_list.append(exact_noisy_expval(c, wires_seq, angles_seq, p_cnot=0.0))
            y_train = np.array(y_train_list)

            unpert_tr = np.array([sample_expval(exact_noisy_expval(c, wires_seq, angles_seq, p_cnot), N, shot_rng) for c in training_set])
            unpert_tgt_exact = exact_noisy_expval(gates_seq, wires_seq, angles_seq, p_cnot)
            unpert_tgt = sample_expval(unpert_tgt_exact, N, shot_rng)

            parity_blocks = np.zeros(J_max)
            parity_blocks[0] = unpert_tgt
            for k in range(1, J_max):
                parity_blocks[k] = sample_expval(unpert_tgt_exact, N, shot_rng)

            tr_p = np.column_stack([np.ones(S_max), unpert_tr])
            tgt_p = np.array([1.0, unpert_tgt])

            # Build folded feature caches
            cache = {"plain": (tr_p, tgt_p)}
            for fm in folded_methods:
                tr_f = np.zeros((S_max, J_max + 1))
                tr_f[:, 0] = 1.0
                tr_f[:, 1] = unpert_tr
                tgt_f = np.zeros(J_max + 1)
                tgt_f[0] = 1.0
                tgt_f[1] = unpert_tgt
                for level in range(2, J_max + 1):
                    s_cap_j = min(S_max_folded, B_max // (level * N))
                    for idx in range(s_cap_j):
                        cg = training_set[idx]
                        if fm == "zne_cnot_partial":
                            fg, fw, fa = circuit_3_CNOT_individual(cg, wires_seq, angles_seq, rep=level - 1)
                            tr_f[idx, level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, shot_rng)
                        elif fm == "zne_cnot_global":
                            fg, fw, fa = circuit_3_CNOT(cg, wires_seq, angles_seq, rep=level - 1)
                            tr_f[idx, level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, shot_rng)
                        elif fm == "insertion_basepaper":
                            tr_f[idx, level] = eval_ins_1d_fast(cg, wires_seq, angles_seq, level - 1, p_cnot, N, shot_rng)
                        elif fm == "insertion_standalone":
                            tr_f[idx, level] = eval_ins_standalone_fast(cg, wires_seq, angles_seq, level - 1, p_cnot, N, shot_rng)

                    if fm == "zne_cnot_partial":
                        fg, fw, fa = circuit_3_CNOT_individual(gates_seq, wires_seq, angles_seq, rep=level - 1)
                        tgt_f[level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, shot_rng)
                    elif fm == "zne_cnot_global":
                        fg, fw, fa = circuit_3_CNOT(gates_seq, wires_seq, angles_seq, rep=level - 1)
                        tgt_f[level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, shot_rng)
                    elif fm == "insertion_basepaper":
                        tgt_f[level] = eval_ins_1d_fast(gates_seq, wires_seq, angles_seq, level - 1, p_cnot, N, shot_rng)
                    elif fm == "insertion_standalone":
                        tgt_f[level] = eval_ins_standalone_fast(gates_seq, wires_seq, angles_seq, level - 1, p_cnot, N, shot_rng)
                cache[fm] = (tr_f, tgt_f)

            for mode in modes:
                include_target = mode == "mode_i_inclusive"
                for B in budgets:
                    for arm in arms:
                        plain_res = evaluate_method_arm(tr_p, tgt_p, y_train, y_ideal, B, N, "plain", 1, S_max, include_target, arm)
                        out_errs[(samp, mode, arm, B, "plain")][s_i] = plain_res["loss"]

                        plain_cands = get_candidate_configs(
                            B, N, "plain", J_max=1, S_cap=S_max,
                            include_target_in_budget=include_target, min_S=5,
                        )
                        for fm in folded_methods:
                            tr_f, tgt_f = cache[fm]
                            res = evaluate_method_arm(tr_f, tgt_f, y_train, y_ideal, B, N, "zne_cnot", J_max, S_max, include_target, arm)
                            out_errs[(samp, mode, arm, B, fm)][s_i] = res["loss"]
                            if mode == "mode_ii_parity":
                                matched_J = res.get("J") or 1
                                pm_res = evaluate_matched_plain_parity(
                                    plain_res, parity_blocks, matched_J, y_ideal,
                                    cached_train_plain=tr_p, y_train=y_train,
                                    plain_candidates=plain_cands, arm_name=arm,
                                )
                                out_errs[(samp, mode, arm, B, f"plain_matched_{fm}")][s_i] = pm_res["loss"]
    return c_i, out_errs


def cluster_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_c, n_s = err_matrix.shape
    c_idx = rng.integers(0, n_c, size=(n_boot, n_c))
    s_idx = rng.integers(0, n_s, size=(n_boot, n_c, n_s))
    sampled = err_matrix[c_idx[:, :, None], s_idx]
    if metric == "rmse":
        stats = np.sqrt(np.mean(sampled ** 2, axis=(1, 2)))
    else:
        stats = np.mean(np.abs(sampled), axis=(1, 2))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_circuits", type=int, default=30)
    parser.add_argument("--num_seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    p_cnot = 0.075
    verify_against_pennylane(p_cnot=p_cnot)
    print(f"[VERIFIED] Fast 3-qubit density-matrix engine matches PennyLane default.mixed to < 1e-13.")

    budgets = (10000, 30000, 100000, 200000)
    circuits, _ = get_preregistered_circuits(n_circuits=args.num_circuits, base_seed=1000)
    tasks = [(i, c_info, args.num_seeds, budgets, p_cnot) for i, c_info in enumerate(circuits)]

    methods = ["plain", "zne_cnot_partial", "zne_cnot_global", "insertion_basepaper", "insertion_standalone"]
    folded_methods = [m for m in methods if m != "plain"]
    arms = ["arm_C_val_refit", "arm_D_cv_refit", "arm_E_oracle"]
    samplers = ["uniform", "weighted"]
    modes = ["mode_i_inclusive", "mode_ii_parity"]

    errors = {}
    for samp in samplers:
        for mode in modes:
            for arm in arms:
                for B in budgets:
                    for m in methods:
                        errors[(samp, mode, arm, B, m)] = np.zeros((args.num_circuits, args.num_seeds))
                    if mode == "mode_ii_parity":
                        for fm in folded_methods:
                            errors[(samp, mode, arm, B, f"plain_matched_{fm}")] = np.zeros((args.num_circuits, args.num_seeds))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for c_i, out_errs in pool.map(run_single_circuit_worker, tasks):
            for k, arr in out_errs.items():
                errors[k][c_i, :] = arr
            print(f"[DONE] Circuit {c_i + 1}/{args.num_circuits} (elapsed {time.time() - t0:.1f}s)")

    rows = []
    for samp in samplers:
        for mode in modes:
            for arm in arms:
                for B in budgets:
                    all_m = list(methods) + ([f"plain_matched_{fm}" for fm in folded_methods] if mode == "mode_ii_parity" else [])
                    for m in all_m:
                        mat = errors[(samp, mode, arm, B, m)]
                        rmse = float(np.sqrt(np.mean(mat ** 2)))
                        mae = float(np.mean(np.abs(mat)))
                        r_lo, r_hi = cluster_bootstrap_ci(mat, "rmse")
                        m_lo, m_hi = cluster_bootstrap_ci(mat, "mae")

                        ref_key = "plain" if mode == "mode_i_inclusive" else (
                            f"plain_matched_{m}" if m in folded_methods else "plain"
                        )
                        ref_mat = errors[(samp, mode, arm, B, ref_key)]
                        diff = np.sqrt(np.mean(mat ** 2, axis=1)) - np.sqrt(np.mean(ref_mat ** 2, axis=1))
                        delta_rmse = float(np.mean(diff))
                        p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)

                        rows.append({
                            "sampler": samp, "mode": mode, "arm": arm, "budget": B, "method": m,
                            "num_circuits": args.num_circuits, "num_seeds": args.num_seeds,
                            "rmse": rmse, "rmse_ci_lo": r_lo, "rmse_ci_hi": r_hi,
                            "mae": mae, "mae_ci_lo": m_lo, "mae_ci_hi": m_hi,
                            "delta_rmse_vs_plain": delta_rmse, "p_raw_vs_plain": p_raw,
                            "runtime_sec": round(time.time() - t0, 2),
                        })

    df = pd.DataFrame(rows)
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "sim_standalone_insertion_ablation.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} ({len(df)} rows) in {time.time() - t0:.1f}s")

    sub = df[(df["arm"] == "arm_C_val_refit") & (~df["method"].str.startswith("plain_matched"))]
    print("\n=== ARM C ABLATION SUMMARY (30x30) ===")
    print(sub[["sampler", "mode", "budget", "method", "rmse", "mae", "delta_rmse_vs_plain", "p_raw_vs_plain"]].to_string(index=False))


if __name__ == "__main__":
    main()
