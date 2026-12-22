import os
import time
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

# =====================================================================
# 1. BACKEND SELECTION
# =====================================================================
def get_quantum_backend(use_real_qpu: bool = False, backend_name: str = None):
    if use_real_qpu:
        service = QiskitRuntimeService()
        if backend_name:
            backend = service.backend(backend_name)
        else:
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=27)
        print(f"[IBM QPU SELECTED] {backend.name} ({backend.num_qubits} qubits | Pending jobs: {backend.status().pending_jobs})")
        return backend
    else:
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
        backend = FakeSherbrooke()
        print(f"[LOCAL DRY-RUN] Using calibrated {backend.name} ({backend.num_qubits} qubits)")
        return backend

# =====================================================================
# 2. TARGET CIRCUITS (Depth-30 Random + 21-Gate Decomposed QFT)
# =====================================================================
def generate_random_target_ops(n_qubits: int = 3, num_gates: int = 30, seed: int = 100):
    """Generates a 3-qubit, depth-30 circuit from {RX, RY, RZ, CNOT} matching Section 5.2."""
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
    r"""
    Generates the 3-qubit, 21-gate decomposed QFT circuit (U = F_3 H^{\\otimes 3})
    using the controlled-phase decomposition from Fig. 4 / Section 5.10 of the paper.
    """
    ops = [
        ("rx", [0], np.pi / 4), ("ry", [1], np.pi / 3), ("rz", [2], np.pi / 5),
        ("h", [0], None),
        ("rz", [0], np.pi / 4), ("rz", [1], np.pi / 4), ("cx", [1, 0], None), ("rz", [0], -np.pi / 4), ("cx", [1, 0], None),
        ("rz", [0], np.pi / 8), ("rz", [2], np.pi / 8), ("cx", [2, 0], None), ("rz", [0], -np.pi / 8), ("cx", [2, 0], None),
        ("h", [1], None),
        ("rz", [1], np.pi / 4), ("rz", [2], np.pi / 4), ("cx", [2, 1], None), ("rz", [1], -np.pi / 4), ("cx", [2, 1], None),
        ("h", [2], None),
    ]
    return ops  # Exactly 21 gates

def sample_clifford_circuit_ops(target_ops, rng, keep_fraction: float = 0.20):
    """Replaces non-Clifford rotations with random Clifford generators {I, X, Y, Z, H, S} (Eq. 8)."""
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

def append_gate(qc: QuantumCircuit, gname: str, qubits: list, theta: float, offset: int = 0):
    q0 = qubits[0] + offset
    if gname == "cx": qc.cx(qubits[0] + offset, qubits[1] + offset)
    elif gname == "rx": qc.rx(theta, q0)
    elif gname == "ry": qc.ry(theta, q0)
    elif gname == "rz": qc.rz(theta, q0)
    elif gname == "x": qc.x(q0)
    elif gname == "y": qc.y(q0)
    elif gname == "z": qc.z(q0)
    elif gname == "h": qc.h(q0)
    elif gname == "s": qc.s(q0)

def compute_ideal_zzz(ops, n_qubits: int = 3) -> float:
    qc = QuantumCircuit(n_qubits)
    for gname, qubits, theta in ops:
        append_gate(qc, gname, qubits, theta, offset=0)
    obs = SparsePauliOp.from_list([("Z" * n_qubits, 1.0)])
    return float(np.real(Statevector.from_instruction(qc).expectation_value(obs)))

# =====================================================================
# 3. BARRIER-PROTECTED FOLDED CIRCUIT BUILDER
# =====================================================================
def build_3q_folded_circuit(ops, map_name: str, j_level: int, n_qubits: int = 3) -> QuantumCircuit:
    """Builds a 3-qubit unitary circuit with barriers preventing compiler gate cancellation."""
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
        base_qc = build_3q_folded_circuit(ops, "base", 1, n_qubits)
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
                qc.rx(np.pi / 8.0, 1)  # 1D Insertion on wire 1 (Section 3.3.4)
                qc.barrier()
            append_gate(qc, gname, qubits, theta)
            if gname == "cx" and fold_reps > 0:
                for _ in range(fold_reps):
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
                    qc.barrier(qubits)
                    qc.cx(qubits[0], qubits[1])
        return qc

    raise ValueError(f"Unknown map_name: {map_name}")

# =====================================================================
# 4. SPATIAL QUBIT MULTIPLEXING ENGINE (8x QPU Time Reduction)
# =====================================================================
def pack_multiplexed_circuits(sub_circuits: list, multiplex_factor: int = 8):
    """
    Packs up to `multiplex_factor` independent 3-qubit circuits into a single composite
    QuantumCircuit with separate 3-bit ClassicalRegisters (c0, c1, ..., c_{m-1}).
    """
    packed_circuits = []
    chunk_slices = []
    for start in range(0, len(sub_circuits), multiplex_factor):
        chunk = sub_circuits[start : start + multiplex_factor]
        m = len(chunk)
        qreg = QuantumRegister(3 * m, "q")
        cregs = [ClassicalRegister(3, f"c{i}") for i in range(m)]
        comp_qc = QuantumCircuit(qreg, *cregs)

        for i, sub_qc in enumerate(chunk):
            qubits_slice = [3 * i, 3 * i + 1, 3 * i + 2]
            comp_qc.compose(sub_qc, qubits=qubits_slice, inplace=True)
            comp_qc.measure(qubits_slice, cregs[i])

        packed_circuits.append(comp_qc)
        chunk_slices.append(m)
    return packed_circuits, chunk_slices

def counts_to_zzz_outcomes(counts: dict) -> np.ndarray:
    r"""Converts a 3-bit Qiskit counts dict into a 1D array of +1/-1 outcomes for O = Z^{\\otimes 3}."""
    outcomes = []
    for bitstr, cnt in counts.items():
        clean_bits = bitstr.replace(" ", "")[-3:]
        val = -1.0 if (clean_bits.count("1") % 2 == 1) else 1.0
        outcomes.extend([val] * cnt)
    return np.array(outcomes, dtype=np.float32)

# =====================================================================
# 5. RIDGE REGRESSION & AUTONOMOUS ARMS (Arm C, Arm D, Arm E)
# =====================================================================
def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    dim = X.shape[1]
    reg = lam * np.eye(dim)
    reg[0, 0] = 1e-9
    return np.linalg.solve(X.T @ X + reg, X.T @ y)

def evaluate_single_seed(
    shot_bank, y_train_pool, y_target_ideal, c_idx, map_name, budget, N_shots, J_max, mode, rng
):
    """Evaluates Arm C (80/20 Refit), Arm D (5-Fold CV Refit), and Arm E (Oracle) for one resampled seed."""
    lam_grid = [1e-4, 1e-3, 1e-2, 1e-1]
    J_candidates = [1] if map_name == "plain" else list(range(1, J_max + 1))
    delta_target = 1 if mode == "Mode_I" else 0
    S_pool_total = len(y_train_pool)
    S_folded_pool = len([k for k in shot_bank if k[0] == c_idx and k[1] == "train" and k[3] == "insertion_1d" and k[4] == 1])

    perm_plain = rng.permutation(S_pool_total)
    perm_folded = rng.permutation(S_folded_pool)
    shot_idx_N = rng.integers(0, N_shots, size=N_shots)

    def get_feature_matrix_and_target(S: int, J: int, cur_map: str):
        perm = perm_plain[:S] if J == 1 else perm_folded[:S]
        X = np.ones((S, J + 1), dtype=float)
        for row_i, s_pool_idx in enumerate(perm):
            for j in range(1, J + 1):
                k_map = "base" if (cur_map in ("plain", "zne_cnot", "geometric") and j == 1) else cur_map
                arr = shot_bank[(c_idx, "train", int(s_pool_idx), k_map, j)]
                X[row_i, j] = float(np.mean(arr[shot_idx_N]))
        y_sub = np.array([y_train_pool[int(idx)] for idx in perm], dtype=float)

        if cur_map == "plain":
            n_tar_reps = J_max if (mode == "Mode_II" and map_name == "plain") else 1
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
        return X, y_sub, f_tar

    candidates = []
    for J in J_candidates:
        K_m = 1 if map_name == "plain" else J
        max_avail = S_pool_total if J == 1 else S_folded_pool
        S = min(max_avail, (budget // (K_m * N_shots)) - delta_target)
        if S >= max(4, J + 1):
            for lam in lam_grid:
                candidates.append((S, J, lam))

    if not candidates:
        S_fb = min(S_pool_total, (budget // N_shots) - delta_target)
        for lam in lam_grid:
            candidates.append((S_fb, 1, lam))

    best_c_val, best_d_val, best_e_err = float("inf"), float("inf"), float("inf")
    pred_c, pred_d, pred_e = 0.0, 0.0, 0.0

    for (S, J, lam) in candidates:
        cur_map = "plain" if J == 1 else map_name
        X, y_sub, f_tar = get_feature_matrix_and_target(S, J, cur_map)
        w_full = fit_ridge(X, y_sub, lam)
        y_hat_full = float(np.clip(f_tar @ w_full, -1.0, 1.0))

        # Arm C: 80/20 validation + full-data refit
        s_tr = max(2, int(0.8 * S))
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

        # Arm E: Theoretical Oracle
        err_e = abs(y_hat_full - y_target_ideal)
        if err_e < best_e_err:
            best_e_err = err_e
            pred_e = y_hat_full

    return abs(pred_c - y_target_ideal), abs(pred_d - y_target_ideal), abs(pred_e - y_target_ideal)

# =====================================================================
# 6. HIERARCHICAL CLUSTER BOOTSTRAP & HOLM-BONFERRONI STATS
# =====================================================================
def cluster_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 1000, seed: int = 42):
    """Computes 95% 2-stage hierarchical cluster-bootstrap CI (Section 4.4)."""
    rng = np.random.default_rng(seed)
    n_circ, n_seeds = err_matrix.shape
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        c_sample = rng.integers(0, n_circ, size=n_circ)
        s_sample = rng.integers(0, n_seeds, size=(n_circ, n_seeds))
        sampled = err_matrix[c_sample[:, None], s_sample]
        if metric == "rmse":
            stats[b] = np.sqrt(np.mean(sampled ** 2))
        else:
            stats[b] = np.mean(np.abs(sampled))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))

def monotone_holm_bonferroni(p_values: list) -> list:
    """Computes step-down monotone Holm-Bonferroni adjusted p-values (Section 4.4)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, p_adj)
        adjusted[idx] = running_max
    return adjusted.tolist()

# =====================================================================
# 7. MAIN EXECUTION DRIVER
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Ultra-Fast Multiplexed IBM QPU Runner for Budget-Aware CDR")
    parser.add_argument("--real_qpu", action="store_true", help="Run on real IBM QPU (default: FakeSherbrooke)")
    parser.add_argument("--backend", type=str, default=None, help="Specific IBM QPU name (e.g. ibm_brisbane)")
    parser.add_argument("--num_circuits", type=int, default=10, help="Number of random depth-30 target circuits")
    parser.add_argument("--seeds_per_circuit", type=int, default=30, help="Resampled seeds per circuit")
    parser.add_argument("--multiplex", type=int, default=8, help="Number of 3-qubit circuits packed in parallel per QPU shot")
    parser.add_argument("--shots", type=int, default=1000, help="Shots N per circuit execution")
    args = parser.parse_args()

    n_qubits = 3
    J_max = 3
    S_pool = 30
    S_folded_pool = 15

    sub_circuits = []
    circuit_keys = []
    ideal_lookup = {}

    total_targets = args.num_circuits + 1
    print(f"[1/5] Building deduplicated circuit pool ({args.num_circuits} depth-30 circuits + 1 21-gate QFT circuit)...")

    for c_idx in range(total_targets):
        rng = np.random.default_rng(2000 + c_idx)
        if c_idx < args.num_circuits:
            target_ops = generate_random_target_ops(n_qubits=n_qubits, num_gates=30, seed=500 + c_idx)
        else:
            target_ops = generate_qft_21gate_ops()

        y_tar_ideal = compute_ideal_zzz(target_ops, n_qubits)
        train_ops_pool = [sample_clifford_circuit_ops(target_ops, rng) for _ in range(S_pool)]
        y_tr_ideal_pool = [compute_ideal_zzz(ops, n_qubits) for ops in train_ops_pool]
        ideal_lookup[c_idx] = (y_tar_ideal, y_tr_ideal_pool)

        for s in range(S_pool):
            sub_circuits.append(build_3q_folded_circuit(train_ops_pool[s], "base", 1, n_qubits))
            circuit_keys.append((c_idx, "train", s, "base", 1))

        for s in range(S_folded_pool):
            for j in range(1, J_max + 1):
                sub_circuits.append(build_3q_folded_circuit(train_ops_pool[s], "insertion_1d", j, n_qubits))
                circuit_keys.append((c_idx, "train", s, "insertion_1d", j))
            for m_name in ["zne_cnot", "geometric"]:
                for j in range(2, J_max + 1):
                    sub_circuits.append(build_3q_folded_circuit(train_ops_pool[s], m_name, j, n_qubits))
                    circuit_keys.append((c_idx, "train", s, m_name, j))

        for r in range(J_max):
            sub_circuits.append(build_3q_folded_circuit(target_ops, "base", 1, n_qubits))
            circuit_keys.append((c_idx, "target", r, "base", 1))
        for j in range(1, J_max + 1):
            sub_circuits.append(build_3q_folded_circuit(target_ops, "insertion_1d", j, n_qubits))
            circuit_keys.append((c_idx, "target", 0, "insertion_1d", j))
        for m_name in ["zne_cnot", "geometric"]:
            for j in range(2, J_max + 1):
                sub_circuits.append(build_3q_folded_circuit(target_ops, m_name, j, n_qubits))
                circuit_keys.append((c_idx, "target", 0, m_name, j))

    packed_circuits, chunk_slices = pack_multiplexed_circuits(sub_circuits, multiplex_factor=args.multiplex)
    print(f"[2/5] Multiplexed {len(sub_circuits)} 3-qubit circuits -> {len(packed_circuits)} composite QPU circuits ({args.multiplex}x compression)")

    backend = get_quantum_backend(use_real_qpu=args.real_qpu, backend_name=args.backend)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    t0 = time.time()
    isa_circuits = pm.run(packed_circuits)
    print(f"[3/5] Transpiled {len(isa_circuits)} composite circuits for {backend.name} in {time.time() - t0:.1f}s")

    sampler = Sampler(mode=backend)
    sampler.options.default_shots = args.shots
    job = sampler.run(isa_circuits)
    print(f"[4/5] Submitted Single Batched Job ID: {job.job_id()} — waiting for QPU execution...")
    result = job.result()

    shot_bank = {}
    flat_idx = 0
    for pub_res, m_count in zip(result, chunk_slices):
        for reg_i in range(m_count):
            counts = getattr(pub_res.data, f"c{reg_i}").get_counts()
            shot_bank[circuit_keys[flat_idx]] = counts_to_zzz_outcomes(counts)
            flat_idx += 1

    print(f"[5/5] Computing Mode I, Mode II, QFT, Cluster-Bootstrap CIs, and Holm-Bonferroni Wilcoxon tests...")
    budgets = [10000, 20000, 30000]
    methods = ["plain", "zne_cnot", "geometric", "insertion_1d"]

    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_rows = []
    stat_rows = []

    for mode in ["Mode_I", "Mode_II"]:
        for b_idx, budget in enumerate(budgets):
            err_store_c = {m: np.zeros((args.num_circuits, args.seeds_per_circuit)) for m in methods}
            err_store_d = {m: np.zeros((args.num_circuits, args.seeds_per_circuit)) for m in methods}

            for c_idx in range(args.num_circuits):
                y_tar_ideal, y_tr_pool = ideal_lookup[c_idx]
                for s_idx in range(args.seeds_per_circuit):
                    seed_rng = np.random.default_rng(90000 + b_idx * 10000 + c_idx * 100 + s_idx)
                    for m in methods:
                        ec, ed, _ = evaluate_single_seed(
                            shot_bank, y_tr_pool, y_tar_ideal, c_idx, m, budget, args.shots, J_max, mode, seed_rng
                        )
                        err_store_c[m][c_idx, s_idx] = ec
                        err_store_d[m][c_idx, s_idx] = ed

            for m in methods:
                label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                rmse_c = float(np.sqrt(np.mean(err_store_c[m] ** 2)))
                mae_c = float(np.mean(err_store_c[m]))
                ci_rmse_c = cluster_bootstrap_ci(err_store_c[m], "rmse")
                ci_mae_c = cluster_bootstrap_ci(err_store_c[m], "mae")

                rmse_d = float(np.sqrt(np.mean(err_store_d[m] ** 2)))
                mae_d = float(np.mean(err_store_d[m]))
                ci_rmse_d = cluster_bootstrap_ci(err_store_d[m], "rmse")
                ci_mae_d = cluster_bootstrap_ci(err_store_d[m], "mae")

                summary_rows.append({
                    "Backend": backend.name, "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                    "Arm_C_RMSE": f"{rmse_c:.4f} [{ci_rmse_c[0]:.4f}, {ci_rmse_c[1]:.4f}]",
                    "Arm_C_MAE": f"{mae_c:.4f} [{ci_mae_c[0]:.4f}, {ci_mae_c[1]:.4f}]",
                    "Arm_D_RMSE": f"{rmse_d:.4f} [{ci_rmse_d[0]:.4f}, {ci_rmse_d[1]:.4f}]",
                    "Arm_D_MAE": f"{mae_d:.4f} [{ci_mae_d[0]:.4f}, {ci_mae_d[1]:.4f}]",
                })

            plain_circ_rmse_c = np.sqrt(np.mean(err_store_c["plain"] ** 2, axis=1))
            for m in ["geometric", "zne_cnot", "insertion_1d"]:
                fold_circ_rmse_c = np.sqrt(np.mean(err_store_c[m] ** 2, axis=1))
                diff_c = fold_circ_rmse_c - plain_circ_rmse_c
                mean_diff = float(np.mean(diff_c))
                std_diff = float(np.std(diff_c, ddof=1))
                cohen_d = mean_diff / std_diff if std_diff > 1e-12 else 0.0
                if np.allclose(diff_c, 0.0):
                    w_stat, p_raw = 0.0, 1.0
                else:
                    res_w = wilcoxon(diff_c, zero_method="wilcox", alternative="two-sided")
                    w_stat, p_raw = float(res_w.statistic), float(res_w.pvalue)
                stat_rows.append({
                    "Backend": backend.name, "Mode": mode, "Budget_B": budget,
                    "Comparison": f"{m} vs Plain", "Mean_Delta_RMSE": mean_diff,
                    "Cohens_d": cohen_d, "W_Stat": w_stat, "p_raw": p_raw
                })

    stat_df = pd.DataFrame(stat_rows)
    for mode in ["Mode_I", "Mode_II"]:
        mask = stat_df["Mode"] == mode
        stat_df.loc[mask, "p_Holm"] = monotone_holm_bonferroni(stat_df.loc[mask, "p_raw"].tolist())

    qft_idx = args.num_circuits
    y_qft_ideal, y_qft_pool = ideal_lookup[qft_idx]
    unmit_qft_err = abs(float(np.mean(shot_bank[(qft_idx, "target", 0, "base", 1)])) - y_qft_ideal)
    qft_rows = []
    for budget in budgets:
        row_qft = {"Backend": backend.name, "Budget_B": budget, "Unmitigated_Error": unmit_qft_err}
        for m in methods:
            errs_e = [
                evaluate_single_seed(
                    shot_bank, y_qft_pool, y_qft_ideal, qft_idx, m, budget, args.shots, J_max, "Mode_II",
                    np.random.default_rng(70000 + budget + s)
                )[2]
                for s in range(args.seeds_per_circuit)
            ]
            row_qft[f"{m}_MAE"] = f"{np.mean(errs_e):.4f} +/- {np.std(errs_e):.4f}"
        qft_rows.append(row_qft)

    sum_df = pd.DataFrame(summary_rows)
    qft_df = pd.DataFrame(qft_rows)

    sum_df[sum_df["Mode"] == "Mode_I"].to_csv(os.path.join(RESULTS_DIR, "qpu_mode1_confirmatory.csv"), index=False)
    sum_df[sum_df["Mode"] == "Mode_II"].to_csv(os.path.join(RESULTS_DIR, "qpu_mode2_confirmatory.csv"), index=False)
    stat_df.to_csv(os.path.join(RESULTS_DIR, "qpu_hypothesis_tests_holm.csv"), index=False)
    qft_df.to_csv(os.path.join(RESULTS_DIR, "qpu_qft_benchmark.csv"), index=False)

    print("\n=== MODE I & MODE II CONFIRMATORY HARDWARE TABLE ===")
    print(sum_df.to_string(index=False))
    print("\n=== PAIRED WILCOXON + HOLM-BONFERRONI TESTS ===")
    print(stat_df.to_string(index=False))
    print("\n=== 21-GATE QFT HARDWARE BENCHMARK ===")
    print(qft_df.to_string(index=False))

if __name__ == "__main__":
    main()