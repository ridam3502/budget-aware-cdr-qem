"""
Task 5: Denser Noise Level Sweep (p_CNOT in [0.001, 0.005, 0.2])
Extends the noise sweep to span two full orders of magnitude:
  - p = 0.001 (0.1% near fault-tolerant threshold)
  - p = 0.005 (0.5% intermediate gate error)
  - p = 0.20  (20% high-noise regime)

Integrates cleanly with noise_results.npy alongside existing [0.01, 0.05, 0.1].
Produces individual plots budget_p{p}.png and updates crossover analysis.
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
import numpy as np
from numpy.linalg import inv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from budget_experiments import feasible_configs
from experiment_2_noise_levels import (
    precompute_features_for_seed,
    evaluate_config,
    find_best_budget_config,
    find_best_base_paper_config
)

try:
    from path_utils import save_result, resolve_path, get_results_dir
except ImportError:
    from experiments.path_utils import save_result, resolve_path, get_results_dir


def run_dense_noise_sweep(dense_levels=[0.001, 0.005, 0.2]):
    print("=" * 75)
    print(f"TASK 5: DENSER NOISE LEVEL SWEEP: p_CNOT in {dense_levels}")
    print("=" * 75)
    
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    print(f"Target Circuit Ideal Expectation Value: {y_target_ideal:.6f}")
    
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    type_noise = 1  # 1-qubit depolarizing
    S_max = 200
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    # Load existing noise_results.npy if available
    noise_file = resolve_path('noise_results.npy')
    if os.path.exists(noise_file):
        all_results = np.load(noise_file, allow_pickle=True).item()
    else:
        all_results = {
            'budgets': budgets,
            'noise_levels': [],
            'seeds': seeds,
            'p_CNOT_results': {}
        }
        
    for p in dense_levels:
        print("\n" + "#" * 70)
        print(f"RUNNING EXTENDED NOISE LEVEL p_CNOT = {p}")
        print("#" * 70)
        library_QEM.p_CNOT = p
        
        if p in all_results.get('p_CNOT_results', {}):
            print(f"  Noise level p_CNOT = {p} already evaluated in checkpoint. Skipping simulation.")
            p_res = all_results['p_CNOT_results'][p]
            mean_data = p_res['mean']
            std_data = p_res['std']
            bp_mean = p_res.get('bp_mean', p_res.get('base_paper_mean', {}))
            bp_std = p_res.get('bp_std', p_res.get('base_paper_std', {}))
        else:
            raw_seed_data = {}
            base_paper_seed_data = {}
        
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
                
                feature_cache = precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=15)
                
                seed_budget_results = {}
                for B in budgets:
                    seed_budget_results[B] = {}
                    for m in map_names:
                        feat_tr, feat_tgt = feature_cache[m]
                        loss, S_opt, J_opt = find_best_budget_config(
                            feat_tr, feat_tgt, y_train, y_target_ideal, B, N, m, J_max=15
                        )
                        seed_budget_results[B][m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                        
                raw_seed_data[seed] = seed_budget_results
                
                # Base paper baseline
                seed_bp_results = {}
                for m in map_names:
                    feat_tr, feat_tgt = feature_cache[m]
                    loss, S_opt, J_opt = find_best_base_paper_config(
                        feat_tr, feat_tgt, y_train, y_target_ideal, m, S_fixed=120, J_max=15
                    )
                    seed_bp_results[m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                base_paper_seed_data[seed] = seed_bp_results
                
                print(f"  Seed {seed}/5 completed in {time.time()-t0:.1f}s")
                
            # Aggregate statistics
            mean_data = {B: {m: float(np.mean([raw_seed_data[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
            std_data = {B: {m: float(np.std([raw_seed_data[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
            bp_mean = {m: float(np.mean([base_paper_seed_data[s][m]['loss'] for s in seeds])) for m in map_names}
            bp_std = {m: float(np.std([base_paper_seed_data[s][m]['loss'] for s in seeds])) for m in map_names}
            
            all_results['p_CNOT_results'][p] = {
                'raw': raw_seed_data,
                'base_paper_raw': base_paper_seed_data,
                'mean': mean_data,
                'std': std_data,
                'bp_mean': bp_mean,
                'bp_std': bp_std
            }
            if p not in all_results['noise_levels']:
                all_results['noise_levels'].append(p)
            all_results['noise_levels'] = sorted(all_results['noise_levels'])
            
            # Save checkpoint
            save_result('noise_results.npy', all_results)
            print(f"  Updated noise_results.npy with p={p}")
        
        # Plot individual curve
        plt.figure(figsize=(10, 6))
        colors = {'plain': '#1f77b4', 'geometric': '#2ca02c', 'zne_cnot': '#ff7f0e', 'insertion_zne': '#d62728'}
        markers = {'plain': 'o', 'geometric': 's', 'zne_cnot': '^', 'insertion_zne': 'D'}
        
        for m in map_names:
            y_m = [mean_data[B][m] for B in budgets]
            y_s = [std_data[B][m] for B in budgets]
            plt.errorbar(budgets, y_m, yerr=y_s, fmt=f"{markers[m]}-",
                         label=f"{m} (equal budget)", color=colors[m],
                         linewidth=2, capsize=4, alpha=0.9)
            plt.axhline(bp_mean[m], color=colors[m], linestyle='--', alpha=0.45,
                        label=f"{m} (base paper S=120: {bp_mean[m]:.4f})")
            
        plt.xscale('log')
        plt.xlabel(r'Execution Budget $B_m = S \times K_m(J) \times N$ ($K_{\mathrm{plain}}=1, K_{\mathrm{folded}}=J$) (log scale)', fontsize=12)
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
        
    print("\nDense noise level sweep complete! Updated noise_results.npy.")
    return all_results


if __name__ == "__main__":
    run_dense_noise_sweep()
