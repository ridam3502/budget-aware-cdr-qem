#!/usr/bin/env python3
"""
Remaining IBM QPU Benchmark Suite (Single Multiplexed Session):
Supports --batch qft|high_budget|scaling|all (default: all).
Designed to run in ONE lightweight QPU session (~2-3 minutes QPU time) with
--multiplex 12, barrier-protected folding, optimization_level=1, and SamplerV2.

Batches:
  Batch A (qft):
    Exact 21-gate decomposed QFT circuit U = F_3 H^{\\otimes 3}
    (initial H(0), H(1), H(2) + 18 controlled-phase/Hadamard gates = 21 gates).
    Enforces pre-submission assertions: len(ops) == 21 and abs(ideal_zzz - 1.0) < 1e-9.
    Evaluates Plain, ZNE-CNOT, Geometric, 1D Insertion-ZNE, and Standalone Insertion
    (Eq. 17: V^{t_j} = RX(t_j * pi/8) on wire 0, zero CNOT folding) under Arm C, Arm D,
    and Arm E across B in {10000, 20000, 30000}.

  Batch B (high_budget):
    5 depth-30 random circuits (seed=500..504) at B = 100,000
    (S_pool = 100, S_folded_pool = 50, J_max = 3) under Mode I and Mode II.

  Batch C (scaling):
    Register scaling beyond classical density-matrix n<=5 across n in {4, 5, 6, 8}
    using local parity observable Z_0 Z_1 (verified |y_ideal| > 0.25 before submission)
    across B in {10000, 30000}.

DEFAULT EXECUTION MODE: Local dry-run on AerSimulator (NEVER submits to real QPU
unless --real_qpu is explicitly passed).
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2 as Sampler

LAM_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
ALL_METHODS = ["plain", "zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]


# =====================================================================
# 1. BACKEND SELECTION
# =====================================================================
def get_quantum_backend(use_real_qpu: bool = False, backend_name: str = None, dry_run_backend: str = "aer"):
    if use_real_qpu:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        if backend_name:
            backend = service.backend(backend_name)
        else:
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=36)
        print(f"[IBM QPU SELECTED] {backend.name} ({backend.num_qubits} qubits)")
        return backend

    if dry_run_backend == "fake":
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

        backend = FakeSherbrooke()
        print(f"[LOCAL DRY-RUN] Using calibrated {backend.name} ({backend.num_qubits} qubits)")
        return backend

    backend = AerSimulator()
    print("[LOCAL DRY-RUN] Using AerSimulator")
    return backend


# =====================================================================
# 2. TARGET CIRCUITS & OBSERVABLES
# =====================================================================
def generate_random_target_ops(n_qubits: int = 3, num_gates: int = 30, seed: int = 100):
    """Generates an n-qubit random circuit from {RX, RY, RZ, CNOT}."""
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


def generate_qft_21gate_ops():
    """
    Generates the exact 3-qubit, 21-gate decomposed QFT circuit (U = F_3 H^{\\otimes 3}):
    3 initial Hadamards H(0), H(1), H(2) followed by the 18 controlled-phase/Hadamard
    decomposed QFT gates (21 gates total). Ideal <ZZZ> == +1.0.
    """
    ops = [
        ("h", [0], None), ("h", [1], None), ("h", [2], None),
        ("h", [0], None),
        ("rz", [1], np.pi / 4), ("rz", [0], np.pi / 4), ("cx", [1, 0], None), ("rz", [0], -np.pi / 4), ("cx", [1, 0], None),
        ("rz", [2], np.pi / 8), ("rz", [0], np.pi / 8), ("cx", [2, 0], None), ("rz", [0], -np.pi / 8), ("cx", [2, 0], None),
        ("h", [1], None),
        ("rz", [2], np.pi / 4), ("rz", [1], np.pi / 4), ("cx", [2, 1], None), ("rz", [1], -np.pi / 4), ("cx", [2, 1], None),
        ("h", [2], None),
    ]
    assert len(ops) == 21, f"Expected 21 gates for QFT, got {len(ops)}"
    return ops


def generate_scaling_target_ops(n_qubits: int, seed_offset: int = 0):
    """
    Generates a non-trivial n-qubit circuit (30 gates) for local parity observable Z_0 Z_1,
    searching deterministically until |ideal <Z_0 Z_1>| > 0.25.
    """
    for attempt in range(500):
        seed = 7000 + n_qubits * 100 + seed_offset * 20 + attempt
        ops = generate_random_target_ops(n_qubits=n_qubits, num_gates=30, seed=seed)
        y_id = compute_ideal_expectation(ops, n_qubits=n_qubits, observable="z0z1")
        if abs(y_id) > 0.25 and abs(y_id) < 0.999:
            return ops, y_id, seed
    raise RuntimeError(f"Failed to find non-trivial scaling circuit for n={n_qubits}")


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


def compute_ideal_expectation(ops, n_qubits: int = 3, observable: str = "zzz") -> float:
    qc = QuantumCircuit(n_qubits)
    for gname, qubits, theta in ops:
        append_gate(qc, gname, qubits, theta)
    if observable == "zzz":
        pauli_str = "Z" * n_qubits
    elif observable == "z0z1":
        # Qiskit Pauli string convention: rightmost char is qubit 0
        chars = ["I"] * n_qubits
        chars[-1] = "Z"  # qubit 0
        chars[-2] = "Z"  # qubit 1
        pauli_str = "".join(chars)
    else:
        raise ValueError(f"Unknown observable: {observable}")
    obs = SparsePauliOp.from_list([(pauli_str, 1.0)])
    return float(np.real(Statevector.from_instruction(qc).expectation_value(obs)))


def compute_ideal_zzz(ops, n_qubits: int = 3) -> float:
    return compute_ideal_expectation(ops, n_qubits=n_qubits, observable="zzz")


# =====================================================================
# 3. BARRIER-PROTECTED FOLDED CIRCUIT BUILDER (5 FEATURE MAPS)
# =====================================================================
def build_folded_circuit(ops, map_name: str, j_level: int, n_qubits: int = 3) -> QuantumCircuit:
    """
    Builds an n-qubit unitary circuit with barriers preventing compiler gate cancellation.
    Supports: plain/base, zne_cnot, geometric, insertion_1d, insertion_standalone.
    """
    qc = QuantumCircuit(n_qubits)
    if map_name in ("plain", "base"):
        for gname, qubits, theta in ops:
            append_gate(qc, gname, qubits, theta)
        return qc

    elif map_name == "zne_cnot":
        fold_reps = j_level - 1
        for gname, qubits, theta in ops:
            append_gate(qc, gname, qubits, theta)
            if gname == "cx" and fold_reps > 0:
                for _ in range(fold_reps):
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
        return qc

    elif map_name == "geometric":
        base_qc = build_folded_circuit(ops, "base", 1, n_qubits)
        for r in range(j_level):
            qc.compose(base_qc, inplace=True)
            if r < j_level - 1:
                qc.barrier()
        return qc

    elif map_name == "insertion_1d":
        mid = len(ops) // 2
        fold_reps = j_level - 1
        for idx, (gname, qubits, theta) in enumerate(ops):
            if idx == mid:
                qc.barrier()
                qc.rx(np.pi / 8.0, 1)
                qc.barrier()
            append_gate(qc, gname, qubits, theta)
            if gname == "cx" and fold_reps > 0:
                for _ in range(fold_reps):
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
        return qc

    elif map_name == "insertion_standalone":
        # Eq. 17 of Perez-Guijarro et al., IEEE TQE 2026:
        # Split U = U_2 U_1 and insert V^{t_j} = RX((j-1) * pi/8) on wire 0, ZERO CNOT folding.
        t_rep = j_level - 1
        mid = int(round(len(ops) / 2))
        for idx, (gname, qubits, theta) in enumerate(ops):
            if idx == mid and t_rep > 0:
                qc.barrier()
                qc.rx(t_rep * (np.pi / 8.0), 0)
                qc.barrier()
            append_gate(qc, gname, qubits, theta)
        if mid >= len(ops) and t_rep > 0:
            qc.barrier()
            qc.rx(t_rep * (np.pi / 8.0), 0)
            qc.barrier()
        return qc

    raise ValueError(f"Unknown map_name: {map_name}")


# =====================================================================
# 4. SPATIAL QUBIT MULTIPLEXING ENGINE
# =====================================================================
def pack_multiplexed_circuits_variable_width(
    sub_items: List[Tuple[QuantumCircuit, tuple]],
    max_packed_qubits: int = 36,
    max_multiplex: int = 12,
):
    """
    Packs sub-circuits (possibly of varying qubit widths n_q) greedily into composite
    QuantumCircuits up to max_packed_qubits and max_multiplex slots per composite circuit.
    Returns (packed_circuits, chunk_metadata) where chunk_metadata lists (key, n_qubits, reg_name).
    """
    packed_circuits = []
    chunk_metadata = []

    idx = 0
    while idx < len(sub_items):
        cur_batch = []
        used_qubits = 0
        while idx < len(sub_items) and len(cur_batch) < max_multiplex:
            sub_qc, key = sub_items[idx]
            nq = sub_qc.num_qubits
            if used_qubits + nq > max_packed_qubits and len(cur_batch) > 0:
                break
            cur_batch.append((sub_qc, key, nq))
            used_qubits += nq
            idx += 1

        qreg = QuantumRegister(used_qubits, "q")
        cregs = [ClassicalRegister(nq, f"c{i}") for i, (_, _, nq) in enumerate(cur_batch)]
        comp_qc = QuantumCircuit(qreg, *cregs)

        q_offset = 0
        meta_list = []
        for i, (sub_qc, key, nq) in enumerate(cur_batch):
            q_slice = list(range(q_offset, q_offset + nq))
            comp_qc.compose(sub_qc, qubits=q_slice, inplace=True)
            comp_qc.measure(q_slice, cregs[i])
            meta_list.append((key, nq, f"c{i}"))
            q_offset += nq

        packed_circuits.append(comp_qc)
        chunk_metadata.append(meta_list)

    return packed_circuits, chunk_metadata


def counts_to_expectation_outcomes(counts: dict, n_qubits: int, observable: str = "zzz") -> np.ndarray:
    """Converts a Qiskit counts dict into +1/-1 outcomes for Z^{otimes n} or Z_0 Z_1."""
    outcomes = []
    for bitstr, cnt in counts.items():
        clean_bits = bitstr.replace(" ", "")[-n_qubits:]
        if observable == "zzz":
            parity = clean_bits.count("1") % 2
        elif observable == "z0z1":
            # Qiskit bitstring index -1 is qubit 0, -2 is qubit 1
            b0 = 1 if clean_bits[-1] == "1" else 0
            b1 = 1 if clean_bits[-2] == "1" else 0
            parity = (b0 + b1) % 2
        else:
            raise ValueError(f"Unknown observable: {observable}")
        val = -1.0 if parity == 1 else 1.0
        outcomes.extend([val] * int(cnt))
    return np.array(outcomes, dtype=np.float32)


# =====================================================================
# 5. RIDGE REGRESSION, ARMS C/D/E, BOOTSTRAP & STATS
# =====================================================================
def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    dim = X.shape[1]
    reg = lam * np.eye(dim)
    reg[0, 0] = 1e-9
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def evaluate_seed_arms(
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
):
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
        return X, y_sub, f_tar

    candidates = []
    for J in J_candidates:
        K_m = 1 if map_name == "plain" else J
        max_avail = S_pool_total if J == 1 else S_folded_pool
        S = min(max_avail, (budget // (K_m * N_shots)) - delta_target)
        if S >= max(min_S, J + 1):
            for lam in LAM_GRID:
                candidates.append((S, J, lam))

    if not candidates:
        S_fb = min(S_pool_total, (budget // N_shots) - delta_target)
        for lam in LAM_GRID:
            candidates.append((S_fb, 1, lam))

    best_c_val, best_d_val, best_e_err = float("inf"), float("inf"), float("inf")
    pred_c, pred_d, pred_e = 0.0, 0.0, 0.0

    for (S, J, lam) in candidates:
        cur_map = "plain" if J == 1 else map_name
        X, y_sub, f_tar = get_feature_matrix_and_target(S, J, cur_map)
        w_full = fit_ridge(X, y_sub, lam)
        y_hat_full = float(np.clip(f_tar @ w_full, -1.0, 1.0))

        # Arm C: 80/20 + full-data refit
        s_tr = max(2, int(np.floor(0.8 * S)))
        if S - s_tr < 1:
            s_tr = S - 1
        w_80 = fit_ridge(X[:s_tr], y_sub[:s_tr], lam)
        val_c = float(np.mean(np.abs(X[s_tr:] @ w_80 - y_sub[s_tr:])))
        if val_c < best_c_val:
            best_c_val = val_c
            pred_c = y_hat_full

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

        # Arm E: Oracle
        err_e = abs(y_hat_full - y_target_ideal)
        if err_e < best_e_err:
            best_e_err = err_e
            pred_e = y_hat_full

    return err_unmit, abs(pred_c - y_target_ideal), abs(pred_d - y_target_ideal), abs(pred_e - y_target_ideal)


def cluster_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 500, seed: int = 42):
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


# =====================================================================
# 6. CIRCUIT POOL BUILDERS FOR BATCHES A, B, C
# =====================================================================
def enqueue_target_pool(
    sub_items: list,
    target_ops: list,
    n_qubits: int,
    tag_key: tuple,
    observable: str,
    S_pool: int,
    S_folded_pool: int,
    J_max: int,
    rng_seed: int,
):
    rng = np.random.default_rng(rng_seed)
    y_tar_ideal = compute_ideal_expectation(target_ops, n_qubits=n_qubits, observable=observable)
    train_ops_pool = [sample_clifford_circuit_ops(target_ops, rng) for _ in range(S_pool)]
    y_tr_ideal_pool = [compute_ideal_expectation(ops, n_qubits=n_qubits, observable=observable) for ops in train_ops_pool]

    for s in range(S_pool):
        sub_items.append((build_folded_circuit(train_ops_pool[s], "base", 1, n_qubits), (tag_key, "train", s, "base", 1, n_qubits, observable)))

    for s in range(S_folded_pool):
        for m_name in ["zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]:
            for j in range(2, J_max + 1):
                sub_items.append((build_folded_circuit(train_ops_pool[s], m_name, j, n_qubits), (tag_key, "train", s, m_name, j, n_qubits, observable)))

    for r in range(J_max):
        sub_items.append((build_folded_circuit(target_ops, "base", 1, n_qubits), (tag_key, "target", r, "base", 1, n_qubits, observable)))

    for m_name in ["zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]:
        for j in range(2, J_max + 1):
            sub_items.append((build_folded_circuit(target_ops, m_name, j, n_qubits), (tag_key, "target", 0, m_name, j, n_qubits, observable)))

    return y_tar_ideal, y_tr_ideal_pool


# =====================================================================
# 7. MAIN EXECUTION DRIVER
# =====================================================================
def run_remaining_benchmarks(
    batch: str = "all",
    use_real_qpu: bool = False,
    backend_name: str = None,
    dry_run_backend: str = "aer",
    multiplex: int = 12,
    shots: int = 1000,
    seeds_per_circuit: int = 30,
    output_dir: str = None,
    fast_smoke: bool = False,
    scaling_circuits: int = 2,
):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(output_dir, exist_ok=True)
    sub_items = []
    meta_specs = {}

    if fast_smoke:
        qft_s_pool, qft_s_fold = 10, 8
        hb_circuits, hb_s_pool, hb_s_fold = 2, 12, 8
        sc_circuits, sc_widths, sc_s_pool, sc_s_fold = 1, [4, 5], 10, 6
        J_max = 3
        qft_budgets = [10000, 20000, 30000]
        hb_budgets = [20000]
        sc_budgets = [10000, 30000]
        min_S_eval = 4
    else:
        qft_s_pool, qft_s_fold = 30, 15
        hb_circuits, hb_s_pool, hb_s_fold = 5, 100, 50
        sc_circuits, sc_widths, sc_s_pool, sc_s_fold = scaling_circuits, [4, 5, 6, 8], 30, 15
        J_max = 3
        qft_budgets = [10000, 20000, 30000]
        hb_budgets = [100000]
        sc_budgets = [10000, 30000]
        min_S_eval = 5

    run_qft = batch in ("qft", "all")
    run_hb = batch in ("high_budget", "all")
    run_sc = batch in ("scaling", "all")

    # Batch A: Verified 21-gate QFT
    if run_qft:
        qft_ops = generate_qft_21gate_ops()
        ideal_zzz = compute_ideal_zzz(qft_ops, n_qubits=3)
        assert len(qft_ops) == 21, f"QFT gate count assertion failed: {len(qft_ops)}"
        assert abs(ideal_zzz - 1.0) < 1e-9, f"QFT ideal <ZZZ> assertion failed: {ideal_zzz}"
        tag = ("qft", 0)
        y_tar, y_tr = enqueue_target_pool(
            sub_items, qft_ops, 3, tag, "zzz",
            S_pool=qft_s_pool, S_folded_pool=qft_s_fold, J_max=J_max, rng_seed=3100,
        )
        meta_specs[tag] = {"y_tar": y_tar, "y_tr": y_tr, "s_folded": qft_s_fold, "n_qubits": 3, "obs": "zzz"}

    # Batch B: High-budget B=100,000 on 5 depth-30 random circuits
    if run_hb:
        for c_idx in range(hb_circuits):
            ops = generate_random_target_ops(n_qubits=3, num_gates=30, seed=500 + c_idx)
            tag = ("high_budget", c_idx)
            y_tar, y_tr = enqueue_target_pool(
                sub_items, ops, 3, tag, "zzz",
                S_pool=hb_s_pool, S_folded_pool=hb_s_fold, J_max=J_max, rng_seed=4000 + c_idx,
            )
            meta_specs[tag] = {"y_tar": y_tar, "y_tr": y_tr, "s_folded": hb_s_fold, "n_qubits": 3, "obs": "zzz"}

    # Batch C: Register scaling across n in {4, 5, 6, 8}
    if run_sc:
        for n_q in sc_widths:
            for c_idx in range(sc_circuits):
                ops, y_id_chk, sc_seed = generate_scaling_target_ops(n_qubits=n_q, seed_offset=c_idx)
                assert abs(y_id_chk) > 0.25, f"Scaling circuit n={n_q} collapsed to |y_ideal|={abs(y_id_chk)}"
                tag = ("scaling", n_q, c_idx)
                y_tar, y_tr = enqueue_target_pool(
                    sub_items, ops, n_q, tag, "z0z1",
                    S_pool=sc_s_pool, S_folded_pool=sc_s_fold, J_max=J_max, rng_seed=5000 + n_q * 10 + c_idx,
                )
                meta_specs[tag] = {"y_tar": y_tar, "y_tr": y_tr, "s_folded": sc_s_fold, "n_qubits": n_q, "obs": "z0z1", "seed": sc_seed}

    max_packed_qubits = 48 if use_real_qpu else 12
    packed_circuits, chunk_metadata = pack_multiplexed_circuits_variable_width(
        sub_items, max_packed_qubits=max_packed_qubits, max_multiplex=multiplex,
    )
    print(f"[PACKED] {len(sub_items)} sub-circuits -> {len(packed_circuits)} composite circuits (max_qubits={max_packed_qubits}, multiplex={multiplex})")

    backend = get_quantum_backend(use_real_qpu=use_real_qpu, backend_name=backend_name, dry_run_backend=dry_run_backend)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)

    # Pre-submission barrier preservation check
    sample_ops = generate_qft_21gate_ops() if run_qft else generate_random_target_ops(n_qubits=3, num_gates=30, seed=500)
    isa_j1 = pm.run(build_folded_circuit(sample_ops, "zne_cnot", 1, 3))
    isa_j3 = pm.run(build_folded_circuit(sample_ops, "zne_cnot", 3, 3))
    c2q_j1 = sum(1 for instr in isa_j1.data if instr.operation.num_qubits == 2)
    c2q_j3 = sum(1 for instr in isa_j3.data if instr.operation.num_qubits == 2)
    assert c2q_j3 > c2q_j1, f"Barrier check failed after opt_level=1: J=1 has {c2q_j1} 2Q gates, J=3 has {c2q_j3}"

    t0 = time.time()
    isa_circuits = pm.run(packed_circuits)
    print(f"[TRANSPILED] {len(isa_circuits)} circuits in {time.time() - t0:.2f}s (barrier 2Q check: {c2q_j1} -> {c2q_j3})")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = shots
    job = sampler.run(isa_circuits)
    job_id = job.job_id()
    print(f"[JOB] ID={job_id} — retrieving results...")
    result = job.result()

    shot_bank = {}
    raw_records = []
    for pub_idx, (pub_res, meta_list) in enumerate(zip(result, chunk_metadata)):
        for key, n_q, reg_name in meta_list:
            counts = getattr(pub_res.data, reg_name).get_counts()
            tag_key, role, s_idx, m_name, j_lvl, _, obs = key
            shot_bank[(tag_key, role, s_idx, m_name, j_lvl)] = counts_to_expectation_outcomes(
                counts, n_qubits=n_q, observable=obs
            )
            if use_real_qpu:
                raw_records.append({
                    "pub_idx": pub_idx, "reg_name": reg_name,
                    "tag": list(tag_key), "role": role, "s_idx": s_idx,
                    "map_name": m_name, "j_level": j_lvl, "n_qubits": n_q, "obs": obs,
                    "counts": {str(k): int(v) for k, v in counts.items()},
                })

    backend_label = getattr(backend, "name", "aer_simulator")
    if callable(backend_label):
        backend_label = backend_label()

    if use_real_qpu:
        raw_path = os.path.join(output_dir, f"qpu_raw_{batch}_{job_id}.json")
        with open(raw_path, "w") as f:
            json.dump(
                {
                    "job_id": job_id,
                    "batch": batch,
                    "backend": backend_label,
                    "num_pubs": len(isa_circuits),
                    "shots": shots,
                    "total_subcircuits": len(raw_records),
                    "records": raw_records,
                },
                f,
            )
        print(f"[CACHED] Saved raw QPU counts to {raw_path}")

    # Post-process Batch A (QFT)
    if run_qft:
        qft_rows = []
        tag = ("qft", 0)
        spec = meta_specs[tag]
        for mode in ["Mode_I", "Mode_II"]:
            for b_idx, budget in enumerate(qft_budgets):
                for m in ALL_METHODS:
                    ec_arr, ed_arr, ee_arr, eu_arr = [], [], [], []
                    for s_idx in range(seeds_per_circuit):
                        rng = np.random.default_rng(71000 + b_idx * 100 + s_idx)
                        eu, ec, ed, ee = evaluate_seed_arms(
                            shot_bank, spec["y_tr"], spec["y_tar"], tag, m,
                            budget, shots, J_max, mode, rng, spec["s_folded"], min_S=min_S_eval,
                        )
                        eu_arr.append(eu)
                        ec_arr.append(ec)
                        ed_arr.append(ed)
                        ee_arr.append(ee)
                    label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    qft_rows.append({
                        "Job_ID": job_id, "Backend": backend_label, "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                        "Ideal_ZZZ": spec["y_tar"],
                        "Unmitigated_RMSE": float(np.sqrt(np.mean(np.square(eu_arr)))),
                        "Unmitigated_MAE": float(np.mean(eu_arr)),
                        "Arm_C_RMSE": float(np.sqrt(np.mean(np.square(ec_arr)))),
                        "Arm_C_MAE": float(np.mean(ec_arr)),
                        "Arm_D_RMSE": float(np.sqrt(np.mean(np.square(ed_arr)))),
                        "Arm_D_MAE": float(np.mean(ed_arr)),
                        "Arm_E_Oracle_RMSE": float(np.sqrt(np.mean(np.square(ee_arr)))),
                        "Arm_E_Oracle_MAE": float(np.mean(ee_arr)),
                    })
        qft_df = pd.DataFrame(qft_rows)
        assert not qft_df.isna().any().any()
        qft_path = os.path.join(output_dir, "qpu_qft_benchmark_verified.csv")
        qft_df.to_csv(qft_path, index=False)
        print(f"[SAVED] {qft_path} ({len(qft_df)} rows)")

    # Post-process Batch B (High Budget)
    if run_hb:
        hb_rows = []
        for mode in ["Mode_I", "Mode_II"]:
            for b_idx, budget in enumerate(hb_budgets):
                for m in ALL_METHODS:
                    mat_u = np.zeros((hb_circuits, seeds_per_circuit))
                    mat_c = np.zeros((hb_circuits, seeds_per_circuit))
                    mat_d = np.zeros((hb_circuits, seeds_per_circuit))
                    mat_e = np.zeros((hb_circuits, seeds_per_circuit))
                    for c_idx in range(hb_circuits):
                        tag = ("high_budget", c_idx)
                        spec = meta_specs[tag]
                        for s_idx in range(seeds_per_circuit):
                            rng = np.random.default_rng(81000 + b_idx * 1000 + c_idx * 100 + s_idx)
                            eu, ec, ed, ee = evaluate_seed_arms(
                                shot_bank, spec["y_tr"], spec["y_tar"], tag, m,
                                budget, shots, J_max, mode, rng, spec["s_folded"], min_S=min_S_eval,
                            )
                            mat_u[c_idx, s_idx] = eu
                            mat_c[c_idx, s_idx] = ec
                            mat_d[c_idx, s_idx] = ed
                            mat_e[c_idx, s_idx] = ee
                    label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    c_lo, c_hi = cluster_bootstrap_ci(mat_c, "rmse")
                    d_lo, d_hi = cluster_bootstrap_ci(mat_d, "rmse")
                    hb_rows.append({
                        "Job_ID": job_id, "Backend": backend_label, "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                        "Unmitigated_RMSE": float(np.sqrt(np.mean(mat_u ** 2))),
                        "Unmitigated_MAE": float(np.mean(mat_u)),
                        "Arm_C_RMSE": float(np.sqrt(np.mean(mat_c ** 2))),
                        "Arm_C_RMSE_CI_Lo": c_lo, "Arm_C_RMSE_CI_Hi": c_hi,
                        "Arm_C_MAE": float(np.mean(mat_c)),
                        "Arm_D_RMSE": float(np.sqrt(np.mean(mat_d ** 2))),
                        "Arm_D_RMSE_CI_Lo": d_lo, "Arm_D_RMSE_CI_Hi": d_hi,
                        "Arm_D_MAE": float(np.mean(mat_d)),
                        "Arm_E_Oracle_RMSE": float(np.sqrt(np.mean(mat_e ** 2))),
                        "Arm_E_Oracle_MAE": float(np.mean(mat_e)),
                    })
        hb_df = pd.DataFrame(hb_rows)
        assert not hb_df.isna().any().any()
        hb_path = os.path.join(output_dir, "qpu_high_budget_100k.csv")
        hb_df.to_csv(hb_path, index=False)
        print(f"[SAVED] {hb_path} ({len(hb_df)} rows)")

    # Post-process Batch C (Scaling)
    if run_sc:
        sc_rows = []
        for n_q in sc_widths:
            for mode in ["Mode_I", "Mode_II"]:
                for b_idx, budget in enumerate(sc_budgets):
                    for m in ALL_METHODS:
                        mat_u = np.zeros((sc_circuits, seeds_per_circuit))
                        mat_c = np.zeros((sc_circuits, seeds_per_circuit))
                        mat_d = np.zeros((sc_circuits, seeds_per_circuit))
                        mat_e = np.zeros((sc_circuits, seeds_per_circuit))
                        for c_idx in range(sc_circuits):
                            tag = ("scaling", n_q, c_idx)
                            spec = meta_specs[tag]
                            for s_idx in range(seeds_per_circuit):
                                rng = np.random.default_rng(91000 + n_q * 10000 + b_idx * 1000 + c_idx * 100 + s_idx)
                                eu, ec, ed, ee = evaluate_seed_arms(
                                    shot_bank, spec["y_tr"], spec["y_tar"], tag, m,
                                    budget, shots, J_max, mode, rng, spec["s_folded"], min_S=min_S_eval,
                                )
                                mat_u[c_idx, s_idx] = eu
                                mat_c[c_idx, s_idx] = ec
                                mat_d[c_idx, s_idx] = ed
                                mat_e[c_idx, s_idx] = ee
                        label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                        sc_rows.append({
                            "Job_ID": job_id, "Backend": backend_label, "n_qubits": n_q, "Observable": "Z0Z1",
                            "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                            "Unmitigated_RMSE": float(np.sqrt(np.mean(mat_u ** 2))),
                            "Unmitigated_MAE": float(np.mean(mat_u)),
                            "Arm_C_RMSE": float(np.sqrt(np.mean(mat_c ** 2))),
                            "Arm_C_MAE": float(np.mean(mat_c)),
                            "Arm_D_RMSE": float(np.sqrt(np.mean(mat_d ** 2))),
                            "Arm_D_MAE": float(np.mean(mat_d)),
                            "Arm_E_Oracle_RMSE": float(np.sqrt(np.mean(mat_e ** 2))),
                            "Arm_E_Oracle_MAE": float(np.mean(mat_e)),
                        })
        sc_df = pd.DataFrame(sc_rows)
        assert not sc_df.isna().any().any()
        sc_path = os.path.join(output_dir, "qpu_scaling_n4_to_8.csv")
        sc_df.to_csv(sc_path, index=False)
        print(f"[SAVED] {sc_path} ({len(sc_df)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Remaining IBM QPU Benchmark Suite")
    parser.add_argument("--batch", type=str, default="all", choices=["qft", "high_budget", "scaling", "all"])
    parser.add_argument("--real_qpu", action="store_true", help="Submit to real IBM QPU (default: AerSimulator dry-run)")
    parser.add_argument("--backend", type=str, default=None, help="Specific IBM QPU name (e.g. ibm_marrakesh)")
    parser.add_argument("--dry_run_backend", type=str, default="aer", choices=["aer", "fake"])
    parser.add_argument("--multiplex", type=int, default=12)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seeds_per_circuit", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    parser.add_argument("--scaling_circuits", type=int, default=2)
    parser.add_argument("--fast_smoke", action="store_true", help="Small smoke run for fast CI verification")
    args = parser.parse_args()

    run_remaining_benchmarks(
        batch=args.batch,
        use_real_qpu=args.real_qpu,
        backend_name=args.backend,
        dry_run_backend=args.dry_run_backend,
        multiplex=args.multiplex,
        shots=args.shots,
        seeds_per_circuit=args.seeds_per_circuit,
        output_dir=args.output_dir,
        fast_smoke=args.fast_smoke,
        scaling_circuits=args.scaling_circuits,
    )


if __name__ == "__main__":
    main()
