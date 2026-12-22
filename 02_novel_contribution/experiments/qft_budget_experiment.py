"""
Task / Experiment 10: QFT Benchmark Under Equal Quantum Execution Budget
Replicates and extends Section 5.1 of Perez-Guijarro et al. (IEEE TQE 2026):
Evaluates CDR feature maps on structured Quantum Fourier Transform (QFT) circuits
under the rigorous method-specific quantum shot budget:
    B_m(S, J, N) = S * K_m(J) * N <= B

Features:
- QFT target circuit on n = 3 qubits (21 decomposed gates)
- 5 random seeds (seed = 1, 2, 3, 4, 5)
- Full 8-point budget sweep: B in [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
- All 4 feature maps: Plain, Geometric, ZNE-CNOT, Insertion-ZNE
- S_max = 200 training circuits per seed
- Saves results to results/exp10_qft_benchmark/qft_results.npy and qft_results.npy
- Renders figures/figure_H_qft.png and figures/figure_H_qft.pdf
"""

import sys
import os
import time
import warnings
warnings.filterwarnings('ignore')

try:
    from path_utils import save_result, resolve_path, get_figures_dir
except ImportError:
    from experiments.path_utils import save_result, resolve_path, get_figures_dir

import library_QEM
from library_QEM import (
    generate_clifford, circuit_ideal, circuit_noisy,
    generate_circuit_QFT,
    feature_vector_VANILLA, feature_vector_geometric,
    feature_vector_ZNE_CNOT, feature_vector_ZNE_insertion
)
import numpy as np
from numpy.linalg import inv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from budget_experiments import feasible_configs
from experiment_2_noise_levels import precompute_features_for_seed, evaluate_config, find_best_budget_config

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


def run_qft_experiment(p_CNOT=0.1, n_qubits=3, reuse_existing=True):
    print("=" * 75)
    print(f"EXPERIMENT 10: QFT BENCHMARK UNDER EQUAL QUANTUM BUDGET (n={n_qubits}, p_CNOT={p_CNOT})")
    print("=" * 75)

    library_QEM.n = n_qubits
    library_QEM.p_CNOT = p_CNOT
    type_noise = 1  # 1-qubit depolarizing

    # Generate 3-qubit QFT circuit decomposition
    gates_seq, wires_seq, angles_seq = generate_circuit_QFT(n_qubits)
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    y_noisy_raw = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))
    unmitigated_error = abs(y_target_ideal - y_noisy_raw)
    
    print(f"QFT Target Circuit: {len(gates_seq)} gates on {n_qubits} qubits")
    print(f"Ideal Expectation Value:      {y_target_ideal:.6f}")
    print(f"Noisy Expectation Value:      {y_noisy_raw:.6f}")
    print(f"Unmitigated Error |y_ideal - y_noisy|: {unmitigated_error:.6f}")
    print("-" * 75)

    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    S_max = 200
    J_max = 15
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']

    qft_file = resolve_path('qft_results.npy')
    if reuse_existing and os.path.exists(qft_file):
        print(f"Found existing {qft_file}, loading cached QFT results...")
        full_payload = np.load(qft_file, allow_pickle=True).item()
        mean_data = full_payload['mean']
        std_data = full_payload['std']
        raw_results = full_payload.get('raw_seeds', full_payload.get('raw', {}))
    else:
        raw_results = {s: {B: {} for B in budgets} for s in seeds}

        for seed in seeds:
            t0 = time.time()
            np.random.seed(seed)
            print(f"Processing Seed {seed}/5 (generating {S_max} training circuits)...")

            training_set = []
            y_train_list = []
            for _ in range(S_max):
                c = generate_clifford(gates_seq, t=3)
                training_set.append(c)
            y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
        y_train = np.array(y_train_list)

        # Precompute quantum feature vectors
        feat_cache = precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=J_max)

        for B in budgets:
            for m in map_names:
                feat_tr, feat_tgt = feat_cache[m]
                loss, S_opt, J_opt = find_best_budget_config(
                    feat_tr, feat_tgt, y_train, y_target_ideal, B, N, m, J_max=J_max
                )
                raw_results[seed][B][m] = {
                    'loss': loss,
                    'S': S_opt,
                    'J': J_opt
                }

        t_elapsed = time.time() - t0
        print(f"  Seed {seed}/5 completed in {t_elapsed:.1f}s")

    if not (reuse_existing and os.path.exists(qft_file)):
        # Aggregate statistics across seeds
        mean_data = {B: {} for B in budgets}
        std_data = {B: {} for B in budgets}
        for B in budgets:
            for m in map_names:
                losses = [raw_results[s][B][m]['loss'] for s in seeds if np.isfinite(raw_results[s][B][m]['loss'])]
                mean_data[B][m] = float(np.mean(losses)) if losses else float('nan')
                std_data[B][m] = float(np.std(losses)) if losses else float('nan')

        full_payload = {
            'circuit_name': f'QFT_{n_qubits}qubit',
            'n_qubits': n_qubits,
            'num_gates': len(gates_seq),
            'y_ideal': y_target_ideal,
            'unmitigated_error': unmitigated_error,
            'budgets': budgets,
            'seeds': seeds,
            'p_CNOT': p_CNOT,
            'raw_seeds': raw_results,
            'mean': mean_data,
            'std': std_data
        }

        save_result('qft_results.npy', full_payload)
        print("\nSaved QFT benchmark results to qft_results.npy and exp10_qft_benchmark/")

    # Print Summary Table
    print("\n" + "=" * 90)
    print(f"SUMMARY TABLE: QFT BENCHMARK ({n_qubits} QUBITS, p_CNOT={p_CNOT})")
    print("=" * 90)
    header = f"{'Budget B':<10} {'Plain':<16} {'Geometric':<16} {'ZNE-CNOT':<16} {'Insertion':<16} {'Winner':<12}"
    print(header)
    print("-" * 90)
    for B in budgets:
        p_str = f"{mean_data[B]['plain']:.4f}±{std_data[B]['plain']:.4f}"
        g_str = f"{mean_data[B]['geometric']:.4f}±{std_data[B]['geometric']:.4f}"
        z_str = f"{mean_data[B]['zne_cnot']:.4f}±{std_data[B]['zne_cnot']:.4f}"
        i_str = f"{mean_data[B]['insertion_zne']:.4f}±{std_data[B]['insertion_zne']:.4f}"
        winner = min(map_names, key=lambda m: mean_data[B][m])
        print(f"{B:<10} {p_str:<16} {g_str:<16} {z_str:<16} {i_str:<16} {winner.upper():<12}")

    # Plot Figure H: QFT Benchmark
    fig_dir = get_figures_dir()
    plt.figure(figsize=(9, 6))
    
    for m in map_names:
        y_vals = [mean_data[B][m] for B in budgets]
        y_errs = [std_data[B][m] for B in budgets]
        plt.errorbar(budgets, y_vals, yerr=y_errs, fmt=f"{MARKERS[m]}-",
                     label=LABELS[m], color=COLORS[m], linewidth=2.2, capsize=4, alpha=0.9)

    plt.axhline(unmitigated_error, color='#7f8c8d', linestyle='--', linewidth=1.8,
                label=f'Unmitigated Baseline ({unmitigated_error:.3f})')

    plt.xscale('log')
    plt.xlabel('Quantum Execution Budget $B$ (Total Shots)', fontsize=12)
    plt.ylabel('Mitigated Target Error $|\\langle O \\rangle_{ideal} - \\hat{O}|$', fontsize=12)
    plt.title(f'Figure H: QFT Benchmark Under Equal Budget ($n={n_qubits}$, $p_{{CNOT}}={p_CNOT}$)', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()

    out_png = os.path.join(fig_dir, 'figure_H_qft.png')
    out_pdf = os.path.join(fig_dir, 'figure_H_qft.pdf')
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()
    print(f"Generated Figure H: {out_png} and {out_pdf}")

    return full_payload


if __name__ == "__main__":
    run_qft_experiment()
