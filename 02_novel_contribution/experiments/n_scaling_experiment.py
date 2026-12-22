"""
Task 7: System Size Scaling (n = 3, 4, 5 Qubits)
Investigates whether our core budget-aware conclusions hold as the quantum register expands:
  - Tests n = 3, 4, 5 qubits
  - Streamlined budget grid: B in [10000, 50000, 100000]
  - S_max = 60 training circuits per seed
  - J_max = 5 folding levels
  - 3 seeds per system size (seed=1, 2, 3)
  - Evaluates Plain, Geometric, ZNE-CNOT, and Insertion-ZNE
  - Saves n_scaling_results.npy and n_scaling_comparison.png/.pdf
"""

import sys
import os
import time
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '01_base_paper', 'scripts'))
import library_QEM
from library_QEM import (
    generate_clifford, circuit_ideal,
    feature_vector_VANILLA, feature_vector_geometric,
    feature_vector_ZNE_CNOT, feature_vector_ZNE_insertion
)
import pennylane as qml
import numpy as np
from numpy.linalg import inv
import matplotlib
import matplotlib.pyplot as plt

try:
    from path_utils import save_result, resolve_path, get_results_dir
except ImportError:
    from experiments.path_utils import save_result, resolve_path, get_results_dir

from budget_experiments import feasible_configs
from experiment_2_noise_levels import evaluate_config, find_best_budget_config

COLORS = {
    'plain': '#1f77b4',
    'geometric': '#2ca02c',
    'zne_cnot': '#ff7f0e',
    'insertion_zne': '#d62728'
}

LABELS = {
    'plain': 'Plain CDR',
    'geometric': 'Geometric CDR',
    'zne_cnot': 'ZNE-CNOT CDR',
    'insertion_zne': 'Insertion-ZNE CDR'
}

MARKERS = {
    'plain': 'o',
    'geometric': 's',
    'zne_cnot': '^',
    'insertion_zne': 'D'
}


def configure_qubit_devices(n_qubits, shots=1000):
    """Dynamically binds PennyLane devices to library_QEM for arbitrary qubit count."""
    library_QEM.n = n_qubits
    dev_noisy = qml.device("default.mixed", wires=n_qubits, shots=shots)
    dev_ideal = qml.device("default.mixed", wires=n_qubits)
    library_QEM.circuit_ideal.device = dev_ideal
    library_QEM.circuit_noisy.device = dev_noisy
    library_QEM.circuit_noisy_rep.device = dev_noisy
    return dev_noisy, dev_ideal


def get_circuit_for_n(n_qubits):
    """Constructs a standard 10-gate near-Clifford benchmark circuit for n qubits."""
    if n_qubits == 3:
        gates = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
        wires = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
        angles = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    elif n_qubits == 4:
        gates = np.array([1, 4, 2, 4, 3, 4, 1, 4, 2, 3])
        wires = [[0, 0, 1, 1, 2, 2, 3, 3, 0, 2],
                 [1, 1, 2, 2, 3, 3, 0, 0, 1, 3]]
        angles = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    elif n_qubits == 5:
        gates = np.array([1, 4, 2, 4, 3, 4, 1, 4, 2, 4])
        wires = [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
                 [1, 1, 2, 2, 3, 3, 4, 4, 0, 0]]
        angles = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.0])
    else:
        raise ValueError(f"Unsupported qubit count: {n_qubits}")
    return gates, wires, angles


def precompute_n_features(training_set, target_circuit, type_noise, J_max=5):
    gates_seq, wires_seq, angles_seq = target_circuit
    S_total = len(training_set)
    
    # 1. Plain CDR
    feat_plain_tr = np.zeros((S_total, 2))
    for i, c in enumerate(training_set):
        feat_plain_tr[i] = feature_vector_VANILLA(c, wires_seq, angles_seq, type_noise)
    feat_plain_tgt = feature_vector_VANILLA(gates_seq, wires_seq, angles_seq, type_noise)
    
    # 2. Geometric
    feat_geom_tr = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_geom_tr[i] = feature_vector_geometric(c, wires_seq, angles_seq, J_max, type_noise)
    feat_geom_tgt = feature_vector_geometric(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 3. ZNE-CNOT
    feat_zne_tr = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_zne_tr[i] = feature_vector_ZNE_CNOT(c, wires_seq, angles_seq, J_max, type_noise)
    feat_zne_tgt = feature_vector_ZNE_CNOT(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 4. Insertion-ZNE
    feat_ins_tr = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_ins_tr[i] = feature_vector_ZNE_insertion(c, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    feat_ins_tgt = feature_vector_ZNE_insertion(gates_seq, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    
    return {
        'plain': (feat_plain_tr, feat_plain_tgt),
        'geometric': (feat_geom_tr, feat_geom_tgt),
        'zne_cnot': (feat_zne_tr, feat_zne_tgt),
        'insertion_zne': (feat_ins_tr, feat_ins_tgt)
    }


def run_n_scaling_experiment(p_CNOT=0.1, force=False, seeds=None):
    if seeds is None:
        seeds = [1, 2, 3, 4, 5]
    print("=" * 75)
    print(f"TASK 7: SYSTEM SIZE SCALING EXPERIMENT (n = 3, 4, 5 Qubits, p_CNOT = {p_CNOT}, seeds = {seeds})")
    print("=" * 75)
    
    qubit_list = [3, 4, 5]
    budgets = [10000, 50000, 100000]
    N = 1000
    S_max = 100
    J_max = 5
    type_noise = 1
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    library_QEM.p_CNOT = p_CNOT
    
    results = {}
    chk_file = resolve_path('n_scaling_results.npy')
    if os.path.exists(chk_file) and not force:
        try:
            chk_data = np.load(chk_file, allow_pickle=True).item()
            results = chk_data.get('results', {})
            saved_seeds = chk_data.get('seeds', [])
            if set(saved_seeds) == set(seeds):
                print(f"Loaded existing checkpoint for qubits: {list(results.keys())}")
            else:
                print(f"Checkpoint has different seeds ({saved_seeds} vs requested {seeds}). Running fresh.")
                results = {}
        except Exception:
            results = {}
            
    for n_qubits in qubit_list:
        print(f"\n--- Running n = {n_qubits} Qubits ---")
        if n_qubits in results:
            print(f"  n = {n_qubits} already evaluated in checkpoint. Skipping.")
            continue
            
        configure_qubit_devices(n_qubits, shots=N)
        gates_seq, wires_seq, angles_seq = get_circuit_for_n(n_qubits)
        target_circuit = (gates_seq, wires_seq, angles_seq)
        y_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
        print(f"  Ideal expectation value: {y_ideal:.4f}")
        
        n_raw = {s: {B: {} for B in budgets} for s in seeds}
        
        for seed in seeds:
            t0 = time.time()
            np.random.seed(seed)
            
            training_set = []
            y_train_list = []
            for _ in range(S_max):
                c = generate_clifford(gates_seq, t=3)
                training_set.append(c)
                y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
            y_train = np.array(y_train_list)
            
            feature_cache = precompute_n_features(training_set, target_circuit, type_noise, J_max=J_max)
            
            for B in budgets:
                for m in map_names:
                    feat_tr, feat_tgt = feature_cache[m]
                    loss, S_opt, J_opt = find_best_budget_config(
                        feat_tr, feat_tgt, y_train, y_ideal, B, N, m, J_max=J_max
                    )
                    n_raw[seed][B][m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                    
            print(f"  [n={n_qubits}] Seed {seed}/{len(seeds)} completed in {time.time()-t0:.1f}s")
            
        n_mean = {B: {m: float(np.mean([n_raw[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
        n_std = {B: {m: float(np.std([n_raw[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
        
        results[n_qubits] = {
            'y_ideal': y_ideal,
            'raw': n_raw,
            'mean': n_mean,
            'std': n_std
        }
        
        # Checkpoint
        save_result('n_scaling_results.npy', {
            'results': results,
            'budgets': budgets,
            'seeds': seeds,
            'model': 'corrected_budget_K_plain_1_K_folded_J'
        })
        print(f"  Checkpoint saved to n_scaling_results.npy")
        
    # Reset back to standard 3 qubits
    configure_qubit_devices(3, shots=N)
    
    # Generate Comparison Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for idx, n_q in enumerate(qubit_list):
        ax = axes[idx]
        if n_q in results:
            res = results[n_q]
            for m in map_names:
                m_losses = [res['mean'][B][m] for B in budgets]
                s_losses = [res['std'][B][m] for B in budgets]
                ax.errorbar(budgets, m_losses, yerr=s_losses, fmt=f"{MARKERS[m]}-",
                            color=COLORS[m], label=LABELS[m], linewidth=2.0, capsize=4)
        ax.set_xscale('log')
        ax.set_xlabel('Execution Budget B', fontsize=11)
        ax.set_title(f'{n_q}-Qubit System ($n={n_q}$)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        if idx == 0:
            ax.set_ylabel('Mean Absolute Error', fontsize=11)
            ax.legend(fontsize=9, loc='upper right')
            
    plt.suptitle('CDR Feature Map Performance Across System Sizes (n = 3, 4, 5 Qubits)', fontsize=13, y=0.98)
    plt.tight_layout()
    out_dir = get_results_dir('exp09_system_scaling')
    plt.savefig(os.path.join(out_dir, 'n_scaling_comparison.png'), dpi=300)
    plt.savefig(os.path.join(out_dir, 'n_scaling_comparison.pdf'))
    plt.close()
    print(f"Saved n_scaling_comparison.png and .pdf in {out_dir}")
    
    # Print Summary Table
    print("\n" + "=" * 90)
    print("SYSTEM SIZE SCALING SUMMARY (n = 3, 4, 5 Qubits)")
    print("=" * 90)
    print(f"{'Qubits':<8} {'Budget B':<10} {'Plain':<16} {'Geometric':<16} {'ZNE-CNOT':<16} {'Insertion':<16} {'Winner':<10}")
    print("-" * 90)
    for n_q in qubit_list:
        if n_q in results:
            for B in budgets:
                m_mean = results[n_q]['mean'][B]
                m_std = results[n_q]['std'][B]
                pl = f"{m_mean['plain']:.4f}+-{m_std['plain']:.4f}"
                gm = f"{m_mean['geometric']:.4f}+-{m_std['geometric']:.4f}"
                zn = f"{m_mean['zne_cnot']:.4f}+-{m_std['zne_cnot']:.4f}"
                ins = f"{m_mean['insertion_zne']:.4f}+-{m_std['insertion_zne']:.4f}"
                winner = min(map_names, key=lambda m: m_mean[m]).upper()
                print(f"{n_q:<8} {B:<10} {pl:<16} {gm:<16} {zn:<16} {ins:<16} {winner:<10}")
    print("=" * 90)
    
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="System Size Scaling Experiment")
    parser.add_argument('--force', action='store_true', help='Force re-evaluation ignoring old checkpoint')
    parser.add_argument('--seeds', type=int, default=5, help='Number of random seeds (default 5)')
    args = parser.parse_args()
    seed_list = list(range(1, args.seeds + 1))
    run_n_scaling_experiment(force=args.force, seeds=seed_list)
