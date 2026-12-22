"""
Task 1: Base-Paper Baseline Replication (Fixed S = 120, Varying J)
Reproduces the original protocol from Perez-Guijarro et al. (IEEE TQE 2026):
- Training set size fixed at S = 120
- Sweeps J in [1, 15] for Geometric, ZNE-CNOT, and Insertion-ZNE (Plain CDR uses K=2, J=1)
- 5 random seeds (seed=1, 2, 3, 4, 5) with mean +- std reporting
- Side-by-side comparison with our equal-budget curve to expose the implied budget difference
- Saves basepaper_baseline_results.npy and basepaper_baseline_comparison.png/.pdf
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

from experiment_2_noise_levels import evaluate_config
from feature_maps import precompute_crn_feature_cache
try:
    from path_utils import get_results_dir, resolve_path, save_result
except ImportError:
    from experiments.path_utils import get_results_dir, resolve_path, save_result

COLORS = {
    'plain': '#1f77b4',
    'geometric': '#2ca02c',
    'zne_cnot': '#ff7f0e',
    'insertion_zne': '#d62728'
}

LABELS = {
    'plain': 'Plain CDR (K=2)',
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


def run_basepaper_baseline(p_CNOT=0.1, J_max=15, reuse_existing=True):
    print("=" * 75)
    print(f"TASK 1: REPRODUCING BASE-PAPER BASELINE (Fixed S = 120, p_CNOT = {p_CNOT})")
    print("=" * 75)
    
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    library_QEM.p_CNOT = p_CNOT
    type_noise = 1  # 1-qubit depolarizing
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    
    seeds = [1, 2, 3, 4, 5]
    S_fixed = 120
    J_values = list(range(1, J_max + 1))
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    chk_path = resolve_path('basepaper_baseline_results.npy')
    if reuse_existing and os.path.exists(chk_path):
        print(f"Found existing {chk_path}, loading results...")
        results_payload = np.load(chk_path, allow_pickle=True).item()
        raw_data = results_payload['raw_data']
        aggregated = results_payload['aggregated']
    else:
        raw_data = {s: {} for s in seeds}
        
        for seed in seeds:
            t0 = time.time()
            np.random.seed(seed)
            
            training_set = []
            y_train_list = []
            for _ in range(S_fixed):
                c = generate_clifford(gates_seq, t=3)
                training_set.append(c)
                y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
            y_train = np.array(y_train_list)
            
            raw_cache = precompute_crn_feature_cache(training_set, target_circuit, type_noise, J_max=J_max)
            feature_cache = {
                'plain': raw_cache['plain'],
                'geometric': raw_cache['geometric'],
                'zne_cnot': raw_cache['zne_cnot'],
                'insertion_zne': raw_cache['insertion_basepaper'],
            }
            
            seed_res = {}
            for m in map_names:
                feat_tr, feat_tgt = feature_cache[m]
                if m == 'plain':
                    # Plain CDR is invariant to J; evaluate once with K=2
                    loss, S_val, J_val = evaluate_config(feat_tr, feat_tgt, y_train, y_target_ideal, S_fixed, 1, m)
                    seed_res[m] = {J: loss for J in J_values}
                else:
                    seed_res[m] = {}
                    for J in J_values:
                        loss, S_val, J_val = evaluate_config(feat_tr, feat_tgt, y_train, y_target_ideal, S_fixed, J, m)
                        seed_res[m][J] = loss
                        
            raw_data[seed] = seed_res
            print(f"  Seed {seed}/5 completed in {time.time()-t0:.1f}s")
            
        # Aggregate statistics
        aggregated = {m: {'mean': [], 'std': []} for m in map_names}
        for m in map_names:
            for J in J_values:
                losses = [raw_data[s][m][J] for s in seeds]
                aggregated[m]['mean'].append(float(np.mean(losses)))
                aggregated[m]['std'].append(float(np.std(losses)))
                
        results_payload = {
            'p_CNOT': p_CNOT,
            'S_fixed': S_fixed,
            'J_values': J_values,
            'seeds': seeds,
            'raw_data': raw_data,
            'aggregated': aggregated
        }
        save_result('basepaper_baseline_results.npy', results_payload)
            
    # Load Equal Budget data for side-by-side comparison if available
    eq_data = None
    noise_file = resolve_path('noise_results.npy')
    if os.path.exists(noise_file):
        n_res = np.load(noise_file, allow_pickle=True).item()
        if p_CNOT in n_res.get('p_CNOT_results', {}):
            eq_data = n_res['p_CNOT_results'][p_CNOT]

    eq_crn_data = compute_equal_budget_crn(p_CNOT=p_CNOT, J_max=J_max, reuse_existing=reuse_existing)
    if eq_crn_data is not None:
        eq_data = eq_crn_data
            
    results_payload = {
        'p_CNOT': p_CNOT,
        'S_fixed': S_fixed,
        'J_values': J_values,
        'seeds': seeds,
        'raw_data': raw_data,
        'aggregated': aggregated
    }
    save_result('basepaper_baseline_results.npy', results_payload)
    print("\nSaved basepaper_baseline_results.npy")
    
    # Generate Comparison Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Subplot 1: Base-Paper Protocol (Fixed S = 120, Varying J)
    for m in map_names:
        m_mean = aggregated[m]['mean']
        m_std = aggregated[m]['std']
        ax1.errorbar(J_values, m_mean, yerr=m_std, fmt=f"{MARKERS[m]}-",
                     color=COLORS[m], label=LABELS[m], linewidth=2.0, capsize=4)
        
    ax1.set_xlabel('Folding Factor / Expansion Degree $J$', fontsize=12)
    ax1.set_ylabel('Mean Absolute Error (Target Circuit)', fontsize=12)
    ax1.set_title('(a) Base-Paper Setting: Fixed $S = 120$, Varying $J$', fontsize=13)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.legend(fontsize=9.5, loc='upper right')
    
    # Subplot 2: Equal Budget Comparison vs Implied Base-Paper Budget
    if eq_data is not None:
        budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
        for m in map_names:
            eq_m = [eq_data['mean'][B][m] for B in budgets]
            eq_s = [eq_data['std'][B][m] for B in budgets]
            ax2.errorbar(budgets, eq_m, yerr=eq_s, fmt=f"{MARKERS[m]}-",
                         color=COLORS[m], label=f"{LABELS[m]} (Equal Budget)",
                         linewidth=2.0, capsize=3, alpha=0.9)
            # Add horizontal marker for best base-paper performance
            best_bp = min(aggregated[m]['mean'])
            ax2.axhline(best_bp, color=COLORS[m], linestyle=':', alpha=0.6,
                        label=f"{LABELS[m]} Best BP: {best_bp:.4f}")
            
        ax2.set_xscale('log')
        ax2.set_xlabel(r'Equal Quantum Shot Budget $B_m = S \times K_m(J) \times N$ ($K_{\mathrm{plain}}=1$, $K_{\mathrm{folded}}=J$) (log scale)', fontsize=11)
        ax2.set_ylabel('Mean Absolute Error (Target Circuit)', fontsize=12)
        ax2.set_title('(b) Our Framework: Equal-Budget Comparison (B <= 200k)', fontsize=13)
        ax2.grid(True, which='both', linestyle='--', alpha=0.3)
        ax2.legend(fontsize=8, loc='upper right', ncol=1)
    else:
        ax2.text(0.5, 0.5, 'Equal Budget comparison data not found', ha='center', va='center')
        
    plt.tight_layout()
    out_dir = get_results_dir('exp07_basepaper_baseline')
    plt.savefig(os.path.join(out_dir, 'basepaper_baseline_comparison.png'), dpi=300)
    plt.savefig(os.path.join(out_dir, 'basepaper_baseline_comparison.pdf'))
    plt.close()
    print(f"Saved basepaper_baseline_comparison.png and .pdf in {out_dir}")
    
    # Print Summary Table
    print("\n" + "=" * 95)
    print("BASE-PAPER BASELINE SUMMARY (Fixed S = 120, 5 Seeds Mean +- Std)")
    print("=" * 95)
    print(f"{'J':<5} {'Plain B':<12} {'Folded B':<12} {'Plain':<18} {'Geometric':<18} {'ZNE-CNOT':<18} {'Insertion':<18}")
    print("-" * 95)
    for idx, J in enumerate(J_values):
        # Corrected accounting: Plain K=1 -> 120k at every row; folded K=J -> S*J*N.
        # (Legacy label used S*(J+1)*N; saved means/std unchanged.)
        b_plain = S_fixed * 1 * 1000
        b_folded = S_fixed * J * 1000
        pl_str = f"{aggregated['plain']['mean'][idx]:.4f}+-{aggregated['plain']['std'][idx]:.4f}"
        gm_str = f"{aggregated['geometric']['mean'][idx]:.4f}+-{aggregated['geometric']['std'][idx]:.4f}"
        zn_str = f"{aggregated['zne_cnot']['mean'][idx]:.4f}+-{aggregated['zne_cnot']['std'][idx]:.4f}"
        ins_str = f"{aggregated['insertion_zne']['mean'][idx]:.4f}+-{aggregated['insertion_zne']['std'][idx]:.4f}"
        print(f"{J:<5} {b_plain:<12,} {b_folded:<12,} {pl_str:<18} {gm_str:<18} {zn_str:<18} {ins_str:<18}")
    print("=" * 95)
    
    return results_payload


def _crn_seed_worker(args):
    seed, p_CNOT, J_max = args
    import time
    t0 = time.time()
    from budget_experiments import feasible_configs
    from library_QEM import circuit_noisy

    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)

    library_QEM.p_CNOT = p_CNOT
    type_noise = 1
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    N = 1000
    S_base = 120
    S_pool = 200
    J_values = list(range(1, J_max + 1))
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 120000, 150000, 200000]
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']

    np.random.seed(seed)
    det_rng = np.random.default_rng(seed)
    for fn in (circuit_noisy, library_QEM.circuit_noisy_rep):
        if hasattr(fn, "device") and hasattr(fn.device, "_rng"):
            fn.device._rng = det_rng
    if hasattr(library_QEM.dev_noisy, "_rng"):
        library_QEM.dev_noisy._rng = det_rng

    training_120 = []
    y_120 = []
    for _ in range(S_base):
        c = generate_clifford(gates_seq, t=3)
        training_120.append(c)
        y_120.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
    raw_cache_120 = precompute_crn_feature_cache(training_120, target_circuit, type_noise, J_max=J_max)

    # Extend pool to 200 circuits for Plain (and J=1 folded) at B=150k, 200k without altering circuits 0..119
    extra_n = S_pool - S_base
    training_ext = []
    y_ext = []
    unpert_ext = np.zeros(extra_n)
    for idx in range(extra_n):
        c = generate_clifford(gates_seq, t=3)
        training_ext.append(c)
        y_ext.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
    for idx, c in enumerate(training_ext):
        unpert_ext[idx] = float(np.mean(circuit_noisy(c, wires_seq, angles_seq, type_noise)))

    y_train = np.array(y_120 + y_ext)
    feature_cache = {}
    for m, cache_key in [
        ('plain', 'plain'),
        ('geometric', 'geometric'),
        ('zne_cnot', 'zne_cnot'),
        ('insertion_zne', 'insertion_basepaper'),
    ]:
        tr_120, tgt_vec = raw_cache_120[cache_key]
        width = tr_120.shape[1]
        tr_full = np.zeros((S_pool, width))
        tr_full[:S_base, :] = tr_120
        tr_full[S_base:, 0] = 1.0
        tr_full[S_base:, 1] = unpert_ext
        feature_cache[m] = (tr_full, tgt_vec)

    # Fig. 1(a) / Table 4: Fixed S=120, J in [1, J_max] using circuits 0..119 of feature_cache
    bp_seed_res = {}
    for m in map_names:
        feat_tr, feat_tgt = feature_cache[m]
        if m == 'plain':
            loss, _, _ = evaluate_config(feat_tr, feat_tgt, y_train, y_target_ideal, S_base, 1, m)
            bp_seed_res[m] = {J: loss for J in J_values}
        else:
            bp_seed_res[m] = {
                J: evaluate_config(feat_tr, feat_tgt, y_train, y_target_ideal, S_base, J, m)[0]
                for J in J_values
            }

    # Fig. 1(b): Equal-budget sweep using the exact same feature_cache
    budget_res = {}
    for B in budgets:
        map_data = {}
        for m in map_names:
            feat_tr, feat_tgt = feature_cache[m]
            cfgs = feasible_configs(B, N, map_name=m, S_min=5, J_max=J_max, S_cap=S_pool)
            best = (float('inf'), 0, 0)
            for (S, J) in cfgs:
                loss, S_val, J_val = evaluate_config(feat_tr, feat_tgt, y_train, y_target_ideal, S, J, m)
                if np.isfinite(loss) and loss < best[0]:
                    best = (loss, S_val, J_val)
            map_data[m] = {'loss': best[0], 'S': best[1], 'J': best[2]}
        budget_res[B] = map_data
    print(f"  [CRN Unified Fig.1(a/b)] Seed {seed}/5 finished in {time.time() - t0:.1f}s", flush=True)
    return seed, bp_seed_res, budget_res


def compute_unified_crn_fig1a_fig1b(p_CNOT=0.1, J_max=15, force=True):
    """
    R3-M4a: Deterministically generate BOTH basepaper_baseline_results.npy (Fig. 1a / Table 4)
    AND basepaper_equal_budget_crn.npy (Fig. 1b) from one shared seeded CRN feature cache,
    guaranteeing exact equality between Fig. 1(a) Plain (S=120, J=1) and Fig. 1(b) Plain (B_m=120k).
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    out_dir = get_results_dir('exp07_basepaper_baseline')
    bp_path = os.path.join(out_dir, 'basepaper_baseline_results.npy')
    eq_path = os.path.join(out_dir, 'basepaper_equal_budget_crn.npy')
    if (not force) and os.path.exists(bp_path) and os.path.exists(eq_path):
        return np.load(bp_path, allow_pickle=True).item(), np.load(eq_path, allow_pickle=True).item()

    seeds = [1, 2, 3, 4, 5]
    J_values = list(range(1, J_max + 1))
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 120000, 150000, 200000]
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']

    bp_raw = {}
    seed_budget_data = {}
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as pool:
        for seed, bpr, bres in pool.map(_crn_seed_worker, [(s, p_CNOT, J_max) for s in seeds]):
            bp_raw[seed] = bpr
            seed_budget_data[seed] = bres

    aggregated = {m: {'mean': [], 'std': []} for m in map_names}
    for m in map_names:
        for J in J_values:
            losses = [bp_raw[s][m][J] for s in seeds]
            aggregated[m]['mean'].append(float(np.mean(losses)))
            aggregated[m]['std'].append(float(np.std(losses)))

    bp_payload = {
        'p_CNOT': p_CNOT,
        'S_fixed': 120,
        'J_values': J_values,
        'seeds': seeds,
        'raw_data': bp_raw,
        'aggregated': aggregated,
    }

    mean_data = {}
    std_data = {}
    for B in budgets:
        mean_data[B] = {}
        std_data[B] = {}
        for m in map_names:
            losses = [seed_budget_data[s][B][m]['loss'] for s in seeds]
            mean_data[B][m] = float(np.mean(losses))
            std_data[B][m] = float(np.std(losses))

    eq_payload = {
        'p_CNOT': p_CNOT,
        'budgets': budgets,
        'seeds': seeds,
        'mean': mean_data,
        'std': std_data,
        'raw_seed_data': seed_budget_data,
    }
    os.makedirs(out_dir, exist_ok=True)
    np.save(bp_path, bp_payload)
    np.save(eq_path, eq_payload)
    print(f"Saved unified CRN {bp_path} & {eq_path}")
    return bp_payload, eq_payload


def compute_equal_budget_crn(p_CNOT=0.1, J_max=15, reuse_existing=True):
    _, eq_payload = compute_unified_crn_fig1a_fig1b(p_CNOT=p_CNOT, J_max=J_max, force=(not reuse_existing))
    return eq_payload


if __name__ == "__main__":
    run_basepaper_baseline()
