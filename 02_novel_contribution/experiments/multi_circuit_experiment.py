"""
Task 2: Multi-Circuit Generalization (5 Distinct Target Circuits)
Evaluates whether our budget-aware conclusions generalize across target circuit structures:
- Tests 5 distinct near-Clifford target circuits on n = 3 qubits
- 5 seeds per target circuit across the 8-point dense budget grid
- Evaluates Plain, Geometric, ZNE-CNOT, and Insertion-ZNE maps
- Checkpoints results after every target circuit
- Outputs multi_circuit_results.npy and multi_circuit_comparison.png/.pdf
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
import matplotlib.pyplot as plt

try:
    from path_utils import save_result, resolve_path, get_results_dir
except ImportError:
    from experiments.path_utils import save_result, resolve_path, get_results_dir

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


def get_five_target_circuits():
    """
    Returns 5 distinct, structurally diverse near-Clifford target circuits on n=3 qubits.
    All CNOT gates strictly satisfy wire[0] != wire[1].
    """
    circuits = []
    
    # Circuit 1: Reference circuit from base paper
    c1_gates = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    c1_wires = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    c1_angles = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    circuits.append({'id': 1, 'name': 'Ref Circuit (Base)', 'gates': c1_gates, 'wires': c1_wires, 'angles': c1_angles})
    
    # Circuit 2: Alternating ladder entangler
    c2_gates = np.array([9, 4, 1, 4, 9, 2, 4, 3, 9, 4])
    c2_wires = [[0, 0, 1, 1, 2, 0, 2, 1, 2, 0],
                [1, 1, 2, 2, 0, 2, 0, 2, 0, 2]]
    c2_angles = np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.4, 0.0, 0.8, 0.0, 0.0])
    circuits.append({'id': 2, 'name': 'Ladder Entangler', 'gates': c2_gates, 'wires': c2_wires, 'angles': c2_angles})
    
    # Circuit 3: Ring topology with displaced non-Clifford rotations
    c3_gates = np.array([1, 2, 4, 4, 9, 3, 4, 1, 2, 4])
    c3_wires = [[0, 1, 0, 1, 2, 0, 2, 1, 2, 0],
                [1, 2, 1, 2, 0, 1, 0, 2, 0, 2]]
    c3_angles = np.array([0.45, 0.35, 0.0, 0.0, 0.0, 0.55, 0.0, 0.25, 0.65, 0.0])
    circuits.append({'id': 3, 'name': 'Ring Topology', 'gates': c3_gates, 'wires': c3_wires, 'angles': c3_angles})
    
    # Circuit 4: Deeper circuit (12 gates, 4 CNOTs)
    c4_gates = np.array([9, 1, 4, 2, 9, 4, 3, 4, 1, 9, 4, 2])
    c4_wires = [[0, 0, 0, 1, 1, 1, 2, 2, 0, 2, 0, 1],
                [1, 1, 1, 2, 2, 2, 0, 0, 1, 0, 2, 0]]
    c4_angles = np.array([0.0, 0.8, 0.0, 0.3, 0.0, 0.0, 0.5, 0.0, 0.4, 0.0, 0.0, 0.6])
    circuits.append({'id': 4, 'name': 'Deep Entangled', 'gates': c4_gates, 'wires': c4_wires, 'angles': c4_angles})
    
    # Circuit 5: Dispersed phase rotations
    c5_gates = np.array([2, 4, 9, 1, 4, 3, 9, 4, 2, 1])
    c5_wires = [[0, 0, 1, 2, 1, 0, 2, 2, 1, 0],
                [1, 2, 0, 1, 2, 2, 1, 0, 0, 2]]
    c5_angles = np.array([0.3, 0.0, 0.0, 0.7, 0.0, 0.4, 0.0, 0.0, 0.5, 0.2])
    circuits.append({'id': 5, 'name': 'Dispersed Phases', 'gates': c5_gates, 'wires': c5_wires, 'angles': c5_angles})
    
    return circuits


def run_multi_circuit_experiment(p_CNOT=0.1):
    print("=" * 75)
    print(f"TASK 2: MULTI-CIRCUIT EXPERIMENT (5 TARGET CIRCUITS, p_CNOT = {p_CNOT})")
    print("=" * 75)
    
    library_QEM.p_CNOT = p_CNOT
    type_noise = 1  # 1-qubit depolarizing
    
    circuits = get_five_target_circuits()
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    S_max = 200
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    multi_results = {}
    cached_path = resolve_path('multi_circuit_results.npy')
    if os.path.exists(cached_path):
        try:
            cached_data = np.load(cached_path, allow_pickle=True).item()
            multi_results = cached_data.get('circuits', {})
            print(f"Loaded existing checkpoint containing circuits: {list(multi_results.keys())}")
        except Exception as e:
            print(f"Could not load existing checkpoint: {e}")
            multi_results = {}
            
    # If Circuit 1 is not in multi_results, check if we can populate from noise_results.npy
    noise_path = resolve_path('noise_results.npy')
    if 1 not in multi_results and os.path.exists(noise_path):
        try:
            nr = np.load(noise_path, allow_pickle=True).item()
            if p_CNOT in nr.get('p_CNOT_results', {}):
                nr_p = nr['p_CNOT_results'][p_CNOT]
                raw_data_dict = nr_p.get('raw_seeds', nr_p.get('raw'))
                multi_results[1] = {
                    'name': 'Ref Circuit (Base)',
                    'ideal_value': float(np.mean(circuit_ideal(circuits[0]['gates'], circuits[0]['wires'], circuits[0]['angles']))),
                    'raw': raw_data_dict,
                    'mean': nr_p['mean'],
                    'std': nr_p['std']
                }
                print("Populated Circuit 1 directly from noise_results.npy (identical circuit & seeds).")
        except Exception as e:
            print(f"Could not populate Circuit 1 from noise_results.npy: {e}")
            
    for c_idx, cinfo in enumerate(circuits):
        c_id = cinfo['id']
        c_name = cinfo['name']
        gates = cinfo['gates']
        wires = cinfo['wires']
        angles = cinfo['angles']
        target_circuit = (gates, wires, angles)
        
        y_ideal = float(np.mean(circuit_ideal(gates, wires, angles)))
        print(f"\nTarget Circuit {c_id}/5: {c_name} (Ideal Value = {y_ideal:.4f})")
        print("-" * 65)
        
        if c_id in multi_results:
            print(f"  Circuit {c_id} already evaluated in cache/checkpoint. Skipping simulation.")
            continue
            
        circuit_raw = {s: {B: {} for B in budgets} for s in seeds}
        
        for seed in seeds:
            t0 = time.time()
            np.random.seed(seed)
            
            training_set = []
            y_train_list = []
            for _ in range(S_max):
                c = generate_clifford(gates, t=3)
                training_set.append(c)
                y_train_list.append(float(np.mean(circuit_ideal(c, wires, angles))))
            y_train = np.array(y_train_list)
            
            feature_cache = precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=15)
            
            for B in budgets:
                for m in map_names:
                    feat_tr, feat_tgt = feature_cache[m]
                    loss, S_opt, J_opt = find_best_budget_config(
                        feat_tr, feat_tgt, y_train, y_ideal, B, N, m, J_max=15
                    )
                    circuit_raw[seed][B][m] = {'loss': loss, 'S': S_opt, 'J': J_opt}
                    
            print(f"  [Circuit {c_id}] Seed {seed}/5 completed in {time.time()-t0:.1f}s")
            
        # Aggregate across seeds for this circuit
        circuit_mean = {B: {m: float(np.mean([circuit_raw[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
        circuit_std = {B: {m: float(np.std([circuit_raw[s][B][m]['loss'] for s in seeds])) for m in map_names} for B in budgets}
        
        multi_results[c_id] = {
            'name': c_name,
            'ideal_value': y_ideal,
            'raw': circuit_raw,
            'mean': circuit_mean,
            'std': circuit_std
        }
        
        # Checkpoint incrementally
        save_result('multi_circuit_results.npy', {
            'circuits': multi_results,
            'budgets': budgets,
            'seeds': seeds,
            'map_names': map_names,
            'p_CNOT': p_CNOT
        })
        print(f"  Checkpoint saved to multi_circuit_results.npy")
        
    # Grand Macro-Average across all 5 circuits
    macro_mean = {B: {m: float(np.mean([multi_results[c]['mean'][B][m] for c in multi_results])) for m in map_names} for B in budgets}
    macro_std = {B: {m: float(np.std([multi_results[c]['mean'][B][m] for c in multi_results])) for m in map_names} for B in budgets}
    
    full_payload = {
        'circuits': multi_results,
        'macro_mean': macro_mean,
        'macro_std': macro_std,
        'budgets': budgets,
        'seeds': seeds,
        'map_names': map_names,
        'p_CNOT': p_CNOT
    }
    save_result('multi_circuit_results.npy', full_payload)
    print("\nSaved full multi_circuit_results.npy")
    
    # Plot multi-circuit comparison
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    axes_flat = axes.flatten()
    
    for idx, c_id in enumerate(multi_results):
        ax = axes_flat[idx]
        c_res = multi_results[c_id]
        for m in map_names:
            ax.errorbar(budgets, [c_res['mean'][B][m] for B in budgets],
                        yerr=[c_res['std'][B][m] for B in budgets],
                        fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                        linewidth=1.8, markersize=5, capsize=3)
        ax.set_xscale('log')
        ax.set_ylabel('Loss (MAE)', fontsize=10)
        ax.set_title(f"Circuit {c_id}: {c_res['name']}", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc='upper right')
            
    # Subplot 6: Macro-Average across all 5 circuits
    ax_macro = axes_flat[5]
    for m in map_names:
        ax_macro.errorbar(budgets, [macro_mean[B][m] for B in budgets],
                          yerr=[macro_std[B][m] for B in budgets],
                          fmt=f"{MARKERS[m]}-", color=COLORS[m], label=f"{LABELS[m]} (Macro)",
                          linewidth=2.2, markersize=6, capsize=4)
    ax_macro.set_xscale('log')
    ax_macro.set_xlabel('Execution Budget B', fontsize=11)
    ax_macro.set_ylabel('Mean Loss Across Circuits', fontsize=11)
    ax_macro.set_title('Macro-Average Across 5 Circuits', fontsize=12, fontweight='bold')
    ax_macro.grid(True, linestyle='--', alpha=0.3)
    ax_macro.legend(fontsize=9, loc='upper right')
    
    for ax in [axes_flat[3], axes_flat[4]]:
        ax.set_xlabel('Execution Budget B', fontsize=11)
        
    plt.suptitle('Multi-Circuit Generalization: CDR Feature Maps at Equal Budget (5 Circuits, 5 Seeds)', fontsize=14, y=0.99)
    plt.tight_layout()
    out_dir = get_results_dir('exp08_multi_circuit')
    plt.savefig(os.path.join(out_dir, 'multi_circuit_comparison.png'), dpi=300)
    plt.savefig(os.path.join(out_dir, 'multi_circuit_comparison.pdf'))
    plt.close()
    print(f"Saved multi_circuit_comparison.png and .pdf in {out_dir}")
    
    # Print Multi-Circuit Summary Table
    print("\n" + "=" * 95)
    print("MULTI-CIRCUIT MACRO-AVERAGE SUMMARY (5 Circuits x 5 Seeds)")
    print("=" * 95)
    print(f"{'Budget B':<10} {'Plain Mean':<18} {'Geometric Mean':<18} {'ZNE-CNOT Mean':<18} {'Insertion Mean':<18} {'Winner':<12}")
    print("-" * 95)
    for B in budgets:
        pl_str = f"{macro_mean[B]['plain']:.4f}+-{macro_std[B]['plain']:.4f}"
        gm_str = f"{macro_mean[B]['geometric']:.4f}+-{macro_std[B]['geometric']:.4f}"
        zn_str = f"{macro_mean[B]['zne_cnot']:.4f}+-{macro_std[B]['zne_cnot']:.4f}"
        ins_str = f"{macro_mean[B]['insertion_zne']:.4f}+-{macro_std[B]['insertion_zne']:.4f}"
        winner = min(map_names, key=lambda m: macro_mean[B][m]).upper()
        print(f"{B:<10} {pl_str:<18} {gm_str:<18} {zn_str:<18} {ins_str:<18} {winner:<12}")
    print("=" * 95)
    
    return full_payload


if __name__ == "__main__":
    run_multi_circuit_experiment()
