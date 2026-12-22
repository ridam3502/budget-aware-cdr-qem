"""
Experiment 2: Noise Level Sweep under Equal Execution Budgets
Compares CDR feature maps across noise levels: p_CNOT in [0.01, 0.05, 0.1]
Features:
- 5 random seeds (seed=1, 2, 3, 4, 5) with mean +- std reporting
- Dense budget grid: [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
- Side-by-side comparison with Base Paper baseline (fixed S=120, varying J)
- Saves plots as budget_p{p}.png and all structured results to noise_results.npy
- Prints comprehensive summary table of winners
"""

import sys
import os
import time
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '01_base_paper', 'scripts'))
import library_QEM
from library_QEM import (
    generate_clifford, circuit_ideal, circuit_noisy,
    feature_vector_VANILLA, feature_vector_geometric,
    feature_vector_ZNE_CNOT, feature_vector_ZNE_insertion
)
import numpy as np
from numpy.linalg import inv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from path_utils import save_result, get_results_dir, resolve_path
except ImportError:
    from experiments.path_utils import save_result, get_results_dir, resolve_path

from budget_experiments import compute_budget, feasible_configs


def precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=15):
    """
    Precompute feature vectors for all training circuits and target circuit.
    This executes quantum circuits once per configuration, giving identical
    mathematical regression results with maximum performance.
    """
    gates_seq, wires_seq, angles_seq = target_circuit
    S_total = len(training_set)
    
    # 1. Plain CDR (feature 0): length 2 [1, noisy]
    feat_plain_train = np.zeros((S_total, 2))
    for i, c in enumerate(training_set):
        feat_plain_train[i] = feature_vector_VANILLA(c, wires_seq, angles_seq, type_noise)
    feat_plain_target = feature_vector_VANILLA(gates_seq, wires_seq, angles_seq, type_noise)
    
    # 2. Geometric (feature 4): length J_max + 1
    feat_geom_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_geom_train[i] = feature_vector_geometric(c, wires_seq, angles_seq, J_max, type_noise)
    feat_geom_target = feature_vector_geometric(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 3. ZNE-CNOT (feature 1): length J_max + 1
    feat_zne_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_zne_train[i] = feature_vector_ZNE_CNOT(c, wires_seq, angles_seq, J_max, type_noise)
    feat_zne_target = feature_vector_ZNE_CNOT(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 4. Insertion-ZNE (feature 5): length J_max + 1 (with J_1=1, angle=0.1)
    feat_ins_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_ins_train[i] = feature_vector_ZNE_insertion(c, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    feat_ins_target = feature_vector_ZNE_insertion(gates_seq, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    
    return {
        'plain': (feat_plain_train, feat_plain_target),
        'geometric': (feat_geom_train, feat_geom_target),
        'zne_cnot': (feat_zne_train, feat_zne_target),
        'insertion_zne': (feat_ins_train, feat_ins_target),
    }


def evaluate_config(feat_train, feat_target, y_train, y_target_ideal, S, J, map_name, reg=0.001):
    """Solve ridge regression and compute target circuit error."""
    if map_name == 'plain':
        K = 2
    else:
        K = J + 1
        
    X = feat_train[:S, :K]
    yt = y_train[:S]
    target_f = feat_target[:K]
    
    try:
        A = inv(X.T @ X + reg * np.identity(K))
        weights = A @ X.T @ yt
        pred = float(np.dot(weights, target_f))
        loss = abs(y_target_ideal - pred)
        return loss, S, J
    except Exception:
        return float('inf'), S, J


def find_best_budget_config(feat_train, feat_target, y_train, y_target_ideal, B, N, map_name, J_max=15, S_cap=None):
    """Find best (S, J) at fixed execution budget B using method-specific quantum feature circuit counts."""
    if S_cap is None:
        S_cap = len(y_train)
    configs = feasible_configs(B, N, map_name=map_name, S_min=5, J_max=J_max, S_cap=S_cap)
    best = (float('inf'), 0, 0)
    for (S, J) in configs:
        loss, S_val, J_val = evaluate_config(feat_train, feat_target, y_train, y_target_ideal, S, J, map_name)
        if np.isfinite(loss) and loss < best[0]:
            best = (loss, S_val, J_val)
    return best


def find_best_base_paper_config(feat_train, feat_target, y_train, y_target_ideal, map_name, S_fixed=120, J_max=15):
    """
    Base paper setup: Fixed S = 120, vary J from 1 to J_max to find best J.
    (Plain uses J=1, length 2).
    """
    S_avail = min(S_fixed, len(y_train))
    if map_name == 'plain':
        loss, S_val, J_val = evaluate_config(feat_train, feat_target, y_train, y_target_ideal, S_avail, 1, map_name)
        return (loss, S_val, J_val)
    
    best = (float('inf'), 0, 0)
    for J in range(1, J_max + 1):
        loss, S_val, J_val = evaluate_config(feat_train, feat_target, y_train, y_target_ideal, S_avail, J, map_name)
        if np.isfinite(loss) and loss < best[0]:
            best = (loss, S_val, J_val)
    return best


def run_noise_level_experiment(noise_levels=None, reuse_existing=True):
    print("=" * 70)
    print("EXPERIMENT 2: Noise Level Sweep under Equal Execution Budgets")
    print("=" * 70)
    
    # Setup target circuit
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    print(f"Target Circuit Ideal Expectation Value: {y_target_ideal:.6f}")
    
    if noise_levels is None:
        noise_levels = [0.01, 0.05, 0.1]
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    type_noise = 1  # 1-qubit depolarizing
    S_max = 200
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    chk_file = resolve_path('noise_results.npy')
    if reuse_existing and os.path.exists(chk_file):
        try:
            cached_data = np.load(chk_file, allow_pickle=True).item()
            all_results = cached_data
            print(f"Found existing {chk_file}, containing noise levels: {list(all_results.get('p_CNOT_results', {}).keys())}")
        except Exception:
            all_results = {
                'budgets': budgets,
                'noise_levels': noise_levels,
                'seeds': seeds,
                'p_CNOT_results': {}
            }
    else:
        all_results = {
            'budgets': budgets,
            'noise_levels': noise_levels,
            'seeds': seeds,
            'p_CNOT_results': {}
        }
    
    summary_rows = []
    
    for p in noise_levels:
        print("\n" + "#" * 70)
        print(f"RUNNING NOISE LEVEL p_CNOT = {p}")
        print("#" * 70)
        library_QEM.p_CNOT = p
        
        if p in all_results.get('p_CNOT_results', {}):
            print(f"  Noise level p_CNOT = {p} already evaluated in checkpoint. Skipping simulation.")
            p_res = all_results['p_CNOT_results'][p]
            mean_data = p_res['mean']
            std_data = p_res['std']
            bp_mean = p_res['base_paper_mean']
            bp_std = p_res['base_paper_std']
        else:
            # Structure to accumulate runs across seeds
            raw_seed_data = {}
            base_paper_seed_data = {}
            
            for seed in seeds:
                t_seed_start = time.time()
                np.random.seed(seed)
                
                # Generate Clifford training set for this seed
                training_set = []
                y_train_list = []
                for _ in range(S_max):
                    c = generate_clifford(gates_seq, t=3)
                    training_set.append(c)
                    y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
                y_train = np.array(y_train_list)
                
                # Precompute features
                feature_cache = precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=15)
                
                # Sweep budgets
                seed_budget_data = {}
                for B in budgets:
                    map_data = {}
                    for m in map_names:
                        feat_train, feat_target = feature_cache[m]
                        loss, S_opt, J_opt = find_best_budget_config(
                            feat_train, feat_target, y_train, y_target_ideal, B, N, m
                        )
                        map_data[m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                    seed_budget_data[B] = map_data
                raw_seed_data[seed] = seed_budget_data
                
                # Base paper baseline for this seed (fixed S=120)
                bp_map_data = {}
                for m in map_names:
                    feat_train, feat_target = feature_cache[m]
                    loss, S_opt, J_opt = find_best_base_paper_config(
                        feat_train, feat_target, y_train, y_target_ideal, m, S_fixed=S_max
                    )
                    bp_map_data[m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                base_paper_seed_data[seed] = bp_map_data
                
                print(f"  [p={p}] Seed {seed}/5 completed in {time.time()-t_seed_start:.1f}s")
                
            # Compute mean and std across seeds for each budget and map
            mean_data = {}
            std_data = {}
            for B in budgets:
                mean_data[B] = {}
                std_data[B] = {}
                for m in map_names:
                    losses = [raw_seed_data[s][B][m]['loss'] for s in seeds]
                    mean_data[B][m] = float(np.mean(losses))
                    std_data[B][m] = float(np.std(losses))
                    
            # Base paper mean and std
            bp_mean = {}
            bp_std = {}
            for m in map_names:
                bp_losses = [base_paper_seed_data[s][m]['loss'] for s in seeds]
                bp_mean[m] = float(np.mean(bp_losses))
                bp_std[m] = float(np.std(bp_losses))
                
            all_results['p_CNOT_results'][p] = {
                'mean': mean_data,
                'std': std_data,
                'raw_seeds': raw_seed_data,
                'base_paper_mean': bp_mean,
                'base_paper_std': bp_std,
                'base_paper_seeds': base_paper_seed_data
            }
            save_result('noise_results.npy', all_results)
        
        # Plot budget_p{p}.png
        plt.figure(figsize=(10, 6))
        colors = {'plain': '#1f77b4', 'geometric': '#2ca02c', 'zne_cnot': '#ff7f0e', 'insertion_zne': '#d62728'}
        markers = {'plain': 'o', 'geometric': 's', 'zne_cnot': '^', 'insertion_zne': 'D'}
        
        for m in map_names:
            y_m = [mean_data[B][m] for B in budgets]
            y_s = [std_data[B][m] for B in budgets]
            plt.errorbar(budgets, y_m, yerr=y_s, fmt=f"{markers[m]}-",
                         label=f"{m} (equal budget)", color=colors[m],
                         linewidth=2, capsize=4, alpha=0.9)
            # Dashed line for base paper baseline (fixed S=120)
            plt.axhline(bp_mean[m], color=colors[m], linestyle='--', alpha=0.45,
                        label=f"{m} (base paper S=120: {bp_mean[m]:.4f})")
            
        plt.xscale('log')
        plt.xlabel(r'Execution Budget $B_m = S \times K_m(J) \times N$ ($K_{\mathrm{plain}}=1, K_{\mathrm{folded}}=J$) (log scale)', fontsize=11)
        plt.ylabel('Loss (Mean Absolute Error)', fontsize=12)
        plt.title(f'CDR Feature Maps at Equal Budget: p_CNOT = {p} (5 Seeds Mean ± Std)', fontsize=13)
        plt.grid(True, alpha=0.3, which='both')
        plt.legend(fontsize=9, loc='upper right', framealpha=0.9)
        plt.tight_layout()
        plot_dir = get_results_dir('exp02_noise_levels')
        plot_path = os.path.join(plot_dir, f'budget_p{p}.png')
        plt.savefig(plot_path, dpi=180)
        plt.close()
        print(f"  Saved plot: {plot_path}")
        
        # Determine winners per budget
        for B in budgets:
            best_map = min(map_names, key=lambda m: mean_data[B][m])
            summary_rows.append({
                'p': p,
                'budget': B,
                'plain': f"{mean_data[B]['plain']:.4f}±{std_data[B]['plain']:.4f}",
                'geometric': f"{mean_data[B]['geometric']:.4f}±{std_data[B]['geometric']:.4f}",
                'zne_cnot': f"{mean_data[B]['zne_cnot']:.4f}±{std_data[B]['zne_cnot']:.4f}",
                'insertion_zne': f"{mean_data[B]['insertion_zne']:.4f}±{std_data[B]['insertion_zne']:.4f}",
                'winner': best_map
            })
            
    # Save noise_results.npy
    save_result('noise_results.npy', all_results)
    print("\nSaved all structured results to noise_results.npy")
    
    # Print Summary Table
    print("\n" + "=" * 95)
    print("SUMMARY TABLE: NOISE LEVEL SWEEP (5 SEEDS MEAN ± STD)")
    print("=" * 95)
    header = f"{'p_CNOT':<8} {'Budget B':<10} {'Plain':<16} {'Geometric':<16} {'ZNE-CNOT':<16} {'Insertion':<16} {'Winner':<12}"
    print(header)
    print("-" * 95)
    for row in summary_rows:
        print(f"{row['p']:<8} {row['budget']:<10} {row['plain']:<16} {row['geometric']:<16} {row['zne_cnot']:<16} {row['insertion_zne']:<16} {row['winner'].upper():<12}")
    print("=" * 95)
    
    return all_results


if __name__ == "__main__":
    run_noise_level_experiment()
