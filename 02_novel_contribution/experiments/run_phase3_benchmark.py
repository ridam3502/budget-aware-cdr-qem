"""
Phase 3 Main Experiment (Major Revision):
30 Target Circuits x 30 Seeds x 4 Budgets x Methods x 8 Arms x 3 Modes
- Uses FastDensitySimulator (3-qubit exact density matrix, verified < 1e-13 against PennyLane default.mixed).
- Unified PRNG seeding (rng_seed = seed + circuit_id * 1000) shared identically with ablation & Mode III.
- Fixes M1: Plain CDR always uses uncapped full budget S = floor(B/N) - delta_target (J_max=1, S_pool >= 200).
- Fixes M2: Folded maps (J >= 2) enforce DoF admissibility S >= max(10, 2*(J+1)), eliminating 10k->30k spikes.
- Adds M8: Arm F (exact LOOCV refit), Arm A Plain OLS (lam=1e-12), and Arm A folded J=2, J=3 (lam=1e-3).
- Adds M4: Mode III Neyman |w_j|-proportional target shot allocation & matched-S, matched-total-shot Plain.
"""

import sys
import os
if hasattr(sys.stdout, 'reconfigure') and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
import time
import json
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath('01_base_paper/scripts'))
sys.path.append(os.path.abspath('02_novel_contribution/experiments'))

import library_QEM
from library_QEM import (
    generate_clifford,
    generate_clifford_distribution_U,
    generate_mask,
    circuit_3_CNOT,
    circuit_3_CNOT_individual,
)
from budget_accounting import account_shots
from selection_protocols import (
    evaluate_all_arms_at_budget,
    evaluate_matched_plain_parity,
    get_candidate_configs,
    allocate_neyman_target_shots,
    fit_ridge_model,
)
from phase3_circuit_generator import get_preregistered_circuits
from fast_density_engine import FastDensitySimulator, sample_expval, verify_fast_engine_against_pennylane


CSV_HEADER = [
    'circuit_id', 'seed', 'budget', 'method', 'arm', 'mode',
    'J', 'S', 'lambda', 'prediction', 'true_value', 'error',
    'shots_calib', 'shots_train', 'shots_val', 'shots_target', 'shots_search', 'shots_total', 'shots_budgeted'
]

_SIM3 = FastDensitySimulator(n_qubits=3)


def _exact_ins_1d(g, w, a, t_rep: int, p_cnot: float) -> float:
    if t_rep == 0:
        return _SIM3.exact_expval(g, w, a, p_cnot=p_cnot)
    l = len(g)
    mid = int(np.floor(l / 2))
    ng = np.concatenate([g[:mid], np.full(t_rep, 1, dtype=g.dtype), g[mid:]])
    nw0 = list(w[0][:mid]) + [1] * t_rep + list(w[0][mid:])
    nw1 = list(w[1][:mid]) + [2] * t_rep + list(w[1][mid:])
    na = np.concatenate([a[:mid], np.full(t_rep, np.pi / 8.0), a[mid:]])
    return _SIM3.exact_expval(ng, [nw0, nw1], na, p_cnot=p_cnot)


def _exact_ins_standalone(g, w, a, t_rep: int, p_cnot: float) -> float:
    if t_rep == 0:
        return _SIM3.exact_expval(g, w, a, p_cnot=p_cnot)
    l = len(g)
    mid = int(round(l / 2))
    ng = np.concatenate([g[:mid], np.array([1], dtype=g.dtype), g[mid:]])
    nw0 = list(w[0][:mid]) + [0] + list(w[0][mid:])
    nw1 = list(w[1][:mid]) + [1] + list(w[1][mid:])
    na = np.concatenate([a[:mid], np.array([t_rep * (np.pi / 8.0)]), a[mid:]])
    return _SIM3.exact_expval(ng, [nw0, nw1], na, p_cnot=p_cnot)


def build_exact_cache_for_seed(
    training_set: List[np.ndarray],
    target_circuit: tuple,
    p_cnot: float,
    J_max: int = 7,
    S_max_folded: int = 100,
    include_ablation_maps: bool = True,
) -> Dict[str, Any]:
    """Precomputes exact noisy expectation values once so any shot count N can be sampled identically."""
    g, w, a = target_circuit
    S_total = len(training_set)

    exact_unpert_tr = np.array([_SIM3.exact_expval(c, w, a, p_cnot=p_cnot) for c in training_set])
    exact_unpert_tgt = _SIM3.exact_expval(g, w, a, p_cnot=p_cnot)

    maps = ['geometric', 'zne_cnot', 'insertion_basepaper']
    if include_ablation_maps:
        maps.extend(['zne_cnot_global', 'insertion_standalone'])

    exact_tr = {m: np.zeros((S_total, J_max + 1)) for m in maps}
    exact_tgt = {m: np.zeros(J_max + 1) for m in maps}
    for m in maps:
        exact_tr[m][:, 1] = exact_unpert_tr
        exact_tgt[m][1] = exact_unpert_tgt

    for j in range(2, J_max + 1):
        s_cap_j = min(S_max_folded, 200000 // (j * 1000))
        # Geometric
        for idx in range(s_cap_j):
            c = training_set[idx]
            ng = np.tile(c, j)
            nw = [w[0] * j, w[1] * j]
            na = np.tile(a, j)
            exact_tr['geometric'][idx, j] = _SIM3.exact_expval(ng, nw, na, p_cnot=p_cnot)
        ng_t = np.tile(g, j)
        nw_t = [w[0] * j, w[1] * j]
        na_t = np.tile(a, j)
        exact_tgt['geometric'][j] = _SIM3.exact_expval(ng_t, nw_t, na_t, p_cnot=p_cnot)

        # ZNE-CNOT partial
        for idx in range(s_cap_j):
            fg, fw, fa = circuit_3_CNOT_individual(training_set[idx], w, a, rep=j - 1)
            exact_tr['zne_cnot'][idx, j] = _SIM3.exact_expval(fg, fw, fa, p_cnot=p_cnot)
        fg, fw, fa = circuit_3_CNOT_individual(g, w, a, rep=j - 1)
        exact_tgt['zne_cnot'][j] = _SIM3.exact_expval(fg, fw, fa, p_cnot=p_cnot)

        # 1D Insertion
        for idx in range(s_cap_j):
            exact_tr['insertion_basepaper'][idx, j] = _exact_ins_1d(training_set[idx], w, a, j - 1, p_cnot)
        exact_tgt['insertion_basepaper'][j] = _exact_ins_1d(g, w, a, j - 1, p_cnot)

        if include_ablation_maps:
            for idx in range(s_cap_j):
                fg, fw, fa = circuit_3_CNOT(training_set[idx], w, a, rep=j - 1)
                exact_tr['zne_cnot_global'][idx, j] = _SIM3.exact_expval(fg, fw, fa, p_cnot=p_cnot)
                exact_tr['insertion_standalone'][idx, j] = _exact_ins_standalone(training_set[idx], w, a, j - 1, p_cnot)
            fg, fw, fa = circuit_3_CNOT(g, w, a, rep=j - 1)
            exact_tgt['zne_cnot_global'][j] = _SIM3.exact_expval(fg, fw, fa, p_cnot=p_cnot)
            exact_tgt['insertion_standalone'][j] = _exact_ins_standalone(g, w, a, j - 1, p_cnot)

    return {
        'unpert_tr': exact_unpert_tr,
        'unpert_tgt': exact_unpert_tgt,
        'tr': exact_tr,
        'tgt': exact_tgt,
    }


def sample_crn_cache_from_exact(
    exact_cache: Dict[str, Any],
    N: int,
    shot_rng: np.random.Generator,
    J_max: int = 7,
    S_max_folded: int = 100,
) -> Dict[str, Any]:
    exact_unpert_tr = exact_cache['unpert_tr']
    exact_unpert_tgt = exact_cache['unpert_tgt']
    S_total = len(exact_unpert_tr)

    unpert_tr = np.array([sample_expval(ev, N, shot_rng) for ev in exact_unpert_tr])
    unpert_tgt = sample_expval(exact_unpert_tgt, N, shot_rng)

    parity_blocks = np.zeros(J_max)
    parity_blocks[0] = unpert_tgt
    for k in range(1, J_max):
        parity_blocks[k] = sample_expval(exact_unpert_tgt, N, shot_rng)

    feat_plain_tr = np.column_stack([np.ones(S_total), unpert_tr])
    feat_plain_tgt = np.array([1.0, unpert_tgt])
    out = {
        'plain': (feat_plain_tr, feat_plain_tgt),
        'target_parity_plain_blocks': parity_blocks,
    }

    for m, ex_tr in exact_cache['tr'].items():
        tr_f = np.zeros((S_total, J_max + 1))
        tr_f[:, 0] = 1.0
        tr_f[:, 1] = unpert_tr
        tgt_f = np.zeros(J_max + 1)
        tgt_f[0] = 1.0
        tgt_f[1] = unpert_tgt
        for j in range(2, J_max + 1):
            s_cap_j = min(S_max_folded, 200000 // (j * 1000))
            for idx in range(s_cap_j):
                tr_f[idx, j] = sample_expval(ex_tr[idx, j], N, shot_rng)
            tgt_f[j] = sample_expval(exact_cache['tgt'][m][j], N, shot_rng)
        out[m] = (tr_f, tgt_f)
    return out


def run_circuit_chunk(
    c_info: Dict[str, Any],
    seeds: range = range(1, 31),
    budgets: tuple = (10000, 30000, 100000, 200000),
    p_CNOT: float = 0.075,
    N: int = 1000,
    J_max: int = 7,
    S_max: int = 200,
    checkpoint_dir: str = '02_novel_contribution/results/phase3_statistical_benchmark/checkpoints',
) -> Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs all 30 seeds for a single target circuit, returning:
      - Phase 3 checkpoint CSV path & rows (Modes I and II)
      - Ablation error rows (uniform + weighted, matching exact Plain baseline)
      - Mode III Neyman allocation rows
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    c_id = c_info['circuit_id']
    ckpt_csv = os.path.join(checkpoint_dir, f"circuit_{c_id:02d}_results.csv")

    folded_methods = ['geometric', 'zne_cnot', 'insertion_basepaper']
    arm_names = [
        'arm_A_fixed_J2', 'arm_A_fixed_J3', 'arm_A_plain_ols',
        'arm_B_val_no_refit', 'arm_C_val_refit',
        'arm_D_cv_refit', 'arm_F_loocv_refit', 'arm_E_oracle'
    ]
    ablation_methods = ['plain', 'zne_cnot', 'zne_cnot_global', 'insertion_basepaper', 'insertion_standalone']
    ablation_arms = ['arm_A_fixed_J2', 'arm_C_val_refit', 'arm_D_cv_refit', 'arm_F_loocv_refit', 'arm_E_oracle']
    mode3_arms = ['arm_C_val_refit', 'arm_D_cv_refit', 'arm_F_loocv_refit']

    target_circuit = c_info['target_circuit']
    y_ideal = c_info['y_ideal']
    gates_seq, wires_seq, angles_seq = target_circuit

    rows = []
    ablation_rows = []
    mode3_rows = []
    t0 = time.time()

    for s in seeds:
        # 1. UNIFORM SAMPLER (Shared across Phase 3, Ablation, and Mode III!)
        rng_seed_u = s + c_id * 1000
        np.random.seed(rng_seed_u)
        shot_rng_u = np.random.default_rng(rng_seed_u)

        training_set_u = [generate_clifford(gates_seq, t=3) for _ in range(S_max)]
        y_train_u = np.array([_SIM3.exact_expval(c, wires_seq, angles_seq, p_cnot=0.0) for c in training_set_u])
        exact_u = build_exact_cache_for_seed(
            training_set_u, target_circuit, p_cnot=p_CNOT, J_max=J_max, S_max_folded=100, include_ablation_maps=True
        )
        cache_u = sample_crn_cache_from_exact(exact_u, N=N, shot_rng=shot_rng_u, J_max=J_max, S_max_folded=100)
        parity_blocks_u = cache_u['target_parity_plain_blocks']

        # --- Phase 3 Mode I & Mode II ---
        for B in budgets:
            # Mode I: Plain (J_max=1 uncapped) + Folded (enforce_dof=True)
            for m in ['plain'] + folded_methods:
                tr_f, tgt_f = cache_u[m]
                res_arms = evaluate_all_arms_at_budget(
                    tr_f, tgt_f, y_train_u, y_ideal,
                    B=B, N=N, map_name=m, J_max=(1 if m == 'plain' else J_max),
                    S_cap=S_max, include_target_in_budget=True, enforce_dof=True
                )
                for arm in arm_names:
                    if arm == 'arm_A_plain_ols' and m != 'plain':
                        continue
                    info = res_arms[arm]
                    S_used = info.get('S', 0) or 0
                    J_used = info.get('J', 1) or 1
                    reg_used = info.get('lambda', 0.0) or 0.0
                    acc = account_shots(m, S_train=S_used, J=J_used, N=N, arm=arm, mode='mode_i_inclusive')
                    rows.append({
                        'circuit_id': c_id, 'seed': s, 'budget': B, 'method': m, 'arm': arm,
                        'mode': 'mode_i_inclusive', 'J': J_used, 'S': S_used, 'lambda': reg_used,
                        'prediction': info.get('prediction', float('nan')), 'true_value': y_ideal,
                        'error': info.get('loss', float('inf')),
                        'shots_calib': acc['shots_calib'], 'shots_train': acc['shots_train'],
                        'shots_val': acc['shots_val'], 'shots_target': acc['shots_target_feature'],
                        'shots_search': acc['shots_search'], 'shots_total': acc['shots_total_charged'],
                        'shots_budgeted': acc['shots_budgeted']
                    })

            # Mode II: Plain + Folded + Matched Plain
            tr_f_plain, tgt_f_plain = cache_u['plain']
            plain_cands_ii = get_candidate_configs(
                B, N, 'plain', J_max=1, S_cap=S_max, include_target_in_budget=False, min_S=5
            )
            plain_res_arms = evaluate_all_arms_at_budget(
                tr_f_plain, tgt_f_plain, y_train_u, y_ideal,
                B=B, N=N, map_name='plain', J_max=1, S_cap=S_max,
                include_target_in_budget=False, enforce_dof=True
            )
            for arm in arm_names:
                p_info = plain_res_arms[arm]
                p_S = p_info.get('S', 0) or 0
                p_reg = p_info.get('lambda', 0.0) or 0.0
                acc_plain = account_shots('plain', S_train=p_S, J=1, N=N, arm=arm, mode='mode_ii_parity')
                rows.append({
                    'circuit_id': c_id, 'seed': s, 'budget': B, 'method': 'plain', 'arm': arm,
                    'mode': 'mode_ii_parity', 'J': 1, 'S': p_S, 'lambda': p_reg,
                    'prediction': p_info.get('prediction', float('nan')), 'true_value': y_ideal,
                    'error': p_info.get('loss', float('inf')),
                    'shots_calib': acc_plain['shots_calib'], 'shots_train': acc_plain['shots_train'],
                    'shots_val': acc_plain['shots_val'], 'shots_target': acc_plain['shots_target_feature'],
                    'shots_search': acc_plain['shots_search'], 'shots_total': acc_plain['shots_total_charged'],
                    'shots_budgeted': acc_plain['shots_budgeted']
                })

            for m in folded_methods:
                tr_f, tgt_f = cache_u[m]
                res_arms = evaluate_all_arms_at_budget(
                    tr_f, tgt_f, y_train_u, y_ideal,
                    B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                    include_target_in_budget=False, enforce_dof=True
                )
                for arm in arm_names:
                    if arm == 'arm_A_plain_ols':
                        continue
                    info = res_arms[arm]
                    S_used = info.get('S', 0) or 0
                    J_used = info.get('J', 1) or 1
                    reg_used = info.get('lambda', 0.0) or 0.0
                    acc = account_shots(m, S_train=S_used, J=J_used, N=N, arm=arm, mode='mode_ii_parity')
                    rows.append({
                        'circuit_id': c_id, 'seed': s, 'budget': B, 'method': m, 'arm': arm,
                        'mode': 'mode_ii_parity', 'J': J_used, 'S': S_used, 'lambda': reg_used,
                        'prediction': info.get('prediction', float('nan')), 'true_value': y_ideal,
                        'error': info.get('loss', float('inf')),
                        'shots_calib': acc['shots_calib'], 'shots_train': acc['shots_train'],
                        'shots_val': acc['shots_val'], 'shots_target': acc['shots_target_feature'],
                        'shots_search': acc['shots_search'], 'shots_total': acc['shots_total_charged'],
                        'shots_budgeted': acc['shots_budgeted']
                    })

                    matched_plain_info = evaluate_matched_plain_parity(
                        plain_res_arms[arm], parity_blocks_u, matched_J=J_used,
                        y_target_ideal=y_ideal, cached_train_plain=tr_f_plain,
                        y_train=y_train_u, plain_candidates=plain_cands_ii, arm_name=arm
                    )
                    pm_S = matched_plain_info.get('S', 0) or 0
                    pm_reg = matched_plain_info.get('lambda', 0.0) or 0.0
                    acc_m = account_shots(
                        'plain', S_train=pm_S, J=1, N=N, arm=arm,
                        mode='mode_ii_parity', target_parity_J=J_used
                    )
                    rows.append({
                        'circuit_id': c_id, 'seed': s, 'budget': B, 'method': f"plain_matched_{m}", 'arm': arm,
                        'mode': 'mode_ii_parity', 'J': 1, 'S': pm_S, 'lambda': pm_reg,
                        'prediction': matched_plain_info.get('prediction', float('nan')), 'true_value': y_ideal,
                        'error': matched_plain_info.get('loss', float('inf')),
                        'shots_calib': acc_m['shots_calib'], 'shots_train': acc_m['shots_train'],
                        'shots_val': acc_m['shots_val'], 'shots_target': acc_m['shots_target_feature'],
                        'shots_search': acc_m['shots_search'], 'shots_total': acc_m['shots_total_charged'],
                        'shots_budgeted': acc_m['shots_budgeted']
                    })

            # --- Mode III (M4): Neyman |w_j| Target Shot Allocation + Matched-S, Matched-Total Plain ---
            neyman_rng = np.random.default_rng(rng_seed_u + 500000 + B)
            for m in ['zne_cnot', 'insertion_basepaper', 'geometric']:
                tr_f, tgt_f = cache_u[m]
                res_m1 = evaluate_all_arms_at_budget(
                    tr_f, tgt_f, y_train_u, y_ideal,
                    B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                    include_target_in_budget=True, enforce_dof=True
                )
                for arm in mode3_arms:
                    info = res_m1[arm]
                    S_sel = int(info['S'])
                    J_sel = int(info['J'])
                    lam_sel = float(info['lambda'])
                    w = info['weights']
                    err_uniform = float(info['loss'])
                    total_shots = (S_sel + 1) * J_sel * N

                    # Neyman allocation of J_sel * N target shots proportional to |w_j|
                    if J_sel == 1:
                        err_neyman = err_uniform
                        alloc_str = str([N])
                    else:
                        alloc = allocate_neyman_target_shots(w, J_sel * N)
                        tgt_neyman = np.ones(J_sel + 1)
                        tgt_neyman[1] = sample_expval(exact_u['unpert_tgt'], int(alloc[0]), neyman_rng)
                        for j_idx in range(2, J_sel + 1):
                            tgt_neyman[j_idx] = sample_expval(exact_u['tgt'][m][j_idx], int(alloc[j_idx - 1]), neyman_rng)
                        pred_neyman = float(np.dot(w, tgt_neyman))
                        err_neyman = abs(y_ideal - pred_neyman)
                        alloc_str = str(alloc.tolist())

                    # Matched-S & Matched-Total-Shots Plain:
                    # 1) Plain with N target shots and remaining (total_shots - N) shots split across S_sel calib circuits
                    n_cal_plain = max(1, (total_shots - N) // S_sel)
                    tr_plain_m3 = np.ones((S_sel, 2))
                    for ii in range(S_sel):
                        tr_plain_m3[ii, 1] = sample_expval(exact_u['unpert_tr'][ii], n_cal_plain, neyman_rng)
                    tgt_plain_N = np.array([1.0, sample_expval(exact_u['unpert_tgt'], N, neyman_rng)])
                    # Use Plain's autonomous validation rule on S_sel circuits
                    plain_cands_m3 = [(S_sel, 1, reg) for reg in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]]
                    p_m3_res = evaluate_all_arms_at_budget(
                        tr_plain_m3, tgt_plain_N, y_train_u[:S_sel], y_ideal,
                        B=S_sel * N, N=N, map_name='plain', J_max=1, S_cap=S_sel,
                        include_target_in_budget=False, enforce_dof=True
                    )[arm]
                    err_plain_m3_N = float(p_m3_res['loss'])

                    # 2) Plain with J_sel * N target shots and J_sel * N shots per S_sel calib circuit (total = total_shots)
                    tr_plain_m3_jn = np.ones((S_sel, 2))
                    for ii in range(S_sel):
                        tr_plain_m3_jn[ii, 1] = sample_expval(exact_u['unpert_tr'][ii], J_sel * N, neyman_rng)
                    tgt_plain_JN = np.array([1.0, sample_expval(exact_u['unpert_tgt'], J_sel * N, neyman_rng)])
                    p_m3_jn_res = evaluate_all_arms_at_budget(
                        tr_plain_m3_jn, tgt_plain_JN, y_train_u[:S_sel], y_ideal,
                        B=S_sel * N, N=N, map_name='plain', J_max=1, S_cap=S_sel,
                        include_target_in_budget=False, enforce_dof=True
                    )[arm]
                    err_plain_m3_JN = float(p_m3_jn_res['loss'])

                    mode3_rows.append({
                        'circuit_id': c_id, 'seed': s, 'budget': B, 'method': m, 'arm': arm,
                        'J_sel': J_sel, 'S_sel': S_sel, 'total_shots': total_shots,
                        'err_folded_uniform': err_uniform,
                        'err_folded_neyman': err_neyman,
                        'err_plain_matched_S_N_target': err_plain_m3_N,
                        'err_plain_matched_S_JN_target': err_plain_m3_JN,
                        'alloc': alloc_str,
                    })

        # --- Unified Table V Ablation (Uniform + Weighted) ---
        for samp_name, samp_cache, samp_y in [('uniform', cache_u, y_train_u)]:
            for mode_name, inc_tgt in [('mode_i_inclusive', True), ('mode_ii_parity', False)]:
                for B in budgets:
                    tr_p, tgt_p = samp_cache['plain']
                    p_arms = evaluate_all_arms_at_budget(
                        tr_p, tgt_p, samp_y, y_ideal, B=B, N=N, map_name='plain',
                        J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True
                    )
                    p_cands = get_candidate_configs(
                        B, N, 'plain', J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, min_S=5
                    )
                    for arm in ablation_arms:
                        ablation_rows.append({
                            'sampler': samp_name, 'mode': mode_name, 'arm': arm, 'budget': B,
                            'method': 'plain', 'circuit_id': c_id, 'seed': s, 'error': p_arms[arm]['loss']
                        })
                    for m_ab in [x for x in ablation_methods if x != 'plain']:
                        m_key = 'zne_cnot_partial' if m_ab == 'zne_cnot' else m_ab
                        tr_f, tgt_f = samp_cache[m_ab]
                        f_arms = evaluate_all_arms_at_budget(
                            tr_f, tgt_f, samp_y, y_ideal, B=B, N=N, map_name='zne_cnot',
                            J_max=J_max, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True
                        )
                        for arm in ablation_arms:
                            ablation_rows.append({
                                'sampler': samp_name, 'mode': mode_name, 'arm': arm, 'budget': B,
                                'method': m_key, 'circuit_id': c_id, 'seed': s, 'error': f_arms[arm]['loss']
                            })
                            if not inc_tgt:
                                j_m = f_arms[arm].get('J') or 1
                                pm_res = evaluate_matched_plain_parity(
                                    p_arms[arm], samp_cache['target_parity_plain_blocks'], j_m, y_ideal,
                                    cached_train_plain=tr_p, y_train=samp_y, plain_candidates=p_cands, arm_name=arm
                                )
                                ablation_rows.append({
                                    'sampler': samp_name, 'mode': mode_name, 'arm': arm, 'budget': B,
                                    'method': f'plain_matched_{m_key}', 'circuit_id': c_id, 'seed': s, 'error': pm_res['loss']
                                })

        # 2. WEIGHTED SAMPLER D(U) FOR ABLATION TABLE V
        rng_seed_w = s + 100000 + c_id * 1000
        np.random.seed(rng_seed_w)
        shot_rng_w = np.random.default_rng(rng_seed_w)
        training_set_w = []
        for _ in range(S_max):
            mask = generate_mask(gates_seq, t=3)
            cw, _, _ = generate_clifford_distribution_U(gates_seq, angles_seq, mask)
            training_set_w.append(cw)
        y_train_w = np.array([_SIM3.exact_expval(c, wires_seq, angles_seq, p_cnot=0.0) for c in training_set_w])
        exact_w = build_exact_cache_for_seed(
            training_set_w, target_circuit, p_cnot=p_CNOT, J_max=J_max, S_max_folded=100, include_ablation_maps=True
        )
        cache_w = sample_crn_cache_from_exact(exact_w, N=N, shot_rng=shot_rng_w, J_max=J_max, S_max_folded=100)

        for mode_name, inc_tgt in [('mode_i_inclusive', True), ('mode_ii_parity', False)]:
            for B in budgets:
                tr_p, tgt_p = cache_w['plain']
                p_arms = evaluate_all_arms_at_budget(
                    tr_p, tgt_p, y_train_w, y_ideal, B=B, N=N, map_name='plain',
                    J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True
                )
                p_cands = get_candidate_configs(
                    B, N, 'plain', J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, min_S=5
                )
                for arm in ablation_arms:
                    ablation_rows.append({
                        'sampler': 'weighted', 'mode': mode_name, 'arm': arm, 'budget': B,
                        'method': 'plain', 'circuit_id': c_id, 'seed': s, 'error': p_arms[arm]['loss']
                    })
                for m_ab in [x for x in ablation_methods if x != 'plain']:
                    m_key = 'zne_cnot_partial' if m_ab == 'zne_cnot' else m_ab
                    tr_f, tgt_f = cache_w[m_ab]
                    f_arms = evaluate_all_arms_at_budget(
                        tr_f, tgt_f, y_train_w, y_ideal, B=B, N=N, map_name='zne_cnot',
                        J_max=J_max, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True
                    )
                    for arm in ablation_arms:
                        ablation_rows.append({
                            'sampler': 'weighted', 'mode': mode_name, 'arm': arm, 'budget': B,
                            'method': m_key, 'circuit_id': c_id, 'seed': s, 'error': f_arms[arm]['loss']
                        })
                        if not inc_tgt:
                            j_m = f_arms[arm].get('J') or 1
                            pm_res = evaluate_matched_plain_parity(
                                p_arms[arm], cache_w['target_parity_plain_blocks'], j_m, y_ideal,
                                cached_train_plain=tr_p, y_train=y_train_w, plain_candidates=p_cands, arm_name=arm
                            )
                            ablation_rows.append({
                                'sampler': 'weighted', 'mode': mode_name, 'arm': arm, 'budget': B,
                                'method': f'plain_matched_{m_key}', 'circuit_id': c_id, 'seed': s, 'error': pm_res['loss']
                            })

    tmp_csv = ckpt_csv + f".tmp.{os.getpid()}"
    with open(tmp_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, ckpt_csv)
    print(f"[SAVED] Circuit {c_id:02d} ({len(rows)} rows) in {time.time()-t0:.1f}s")
    return c_id, rows, ablation_rows, mode3_rows


def _worker_wrapper(args):
    c_info, seeds, p_CNOT, checkpoint_dir = args
    return run_circuit_chunk(c_info, seeds=seeds, p_CNOT=p_CNOT, checkpoint_dir=checkpoint_dir)


def _cluster_bootstrap_ci(err_matrix: np.ndarray, metric: str = "rmse", n_boot: int = 1000, seed: int = 42):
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


def _summarize_ablation(ab_df: pd.DataFrame, out_csv: str, num_circuits: int, num_seeds: int, elapsed: float):
    rows = []
    for (samp, mode, arm, B), grp in ab_df.groupby(['sampler', 'mode', 'arm', 'budget']):
        methods_here = sorted(grp['method'].unique())
        for m in methods_here:
            sub = grp[grp['method'] == m].sort_values(['circuit_id', 'seed'])
            mat = sub.pivot(index='circuit_id', columns='seed', values='error').values
            rmse = float(np.sqrt(np.mean(mat ** 2)))
            mae = float(np.mean(np.abs(mat)))
            r_lo, r_hi = _cluster_bootstrap_ci(mat, "rmse")
            m_lo, m_hi = _cluster_bootstrap_ci(mat, "mae")

            if mode == "mode_i_inclusive" or m == "plain" or m.startswith("plain_matched_"):
                ref_key = "plain"
            else:
                ref_key = f"plain_matched_{m}"
            ref_sub = grp[grp['method'] == ref_key].sort_values(['circuit_id', 'seed'])
            ref_mat = ref_sub.pivot(index='circuit_id', columns='seed', values='error').values
            diff = np.sqrt(np.mean(mat ** 2, axis=1)) - np.sqrt(np.mean(ref_mat ** 2, axis=1))
            delta_rmse = float(np.mean(diff))
            p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
            rows.append({
                "sampler": samp, "mode": mode, "arm": arm, "budget": int(B), "method": m,
                "num_circuits": num_circuits, "num_seeds": num_seeds,
                "rmse": rmse, "rmse_ci_lo": r_lo, "rmse_ci_hi": r_hi,
                "mae": mae, "mae_ci_lo": m_lo, "mae_ci_hi": m_hi,
                "delta_rmse_vs_plain": delta_rmse, "p_raw_vs_plain": p_raw,
                "runtime_sec": round(elapsed, 2),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[SAVED] Unified ablation summary: {out_csv} ({len(rows)} rows)")


def _summarize_mode3(m3_df: pd.DataFrame, out_csv: str):
    rows = []
    for (arm, B, m), grp in m3_df.groupby(['arm', 'budget', 'method']):
        grp = grp.sort_values(['circuit_id', 'seed'])
        mat_u = grp.pivot(index='circuit_id', columns='seed', values='err_folded_uniform').values
        mat_n = grp.pivot(index='circuit_id', columns='seed', values='err_folded_neyman').values
        mat_pn = grp.pivot(index='circuit_id', columns='seed', values='err_plain_matched_S_N_target').values
        mat_pjn = grp.pivot(index='circuit_id', columns='seed', values='err_plain_matched_S_JN_target').values

        def _stats_pair(mat_a, mat_b):
            d_c = np.sqrt(np.mean(mat_a ** 2, axis=1)) - np.sqrt(np.mean(mat_b ** 2, axis=1))
            p_val = 1.0 if np.allclose(d_c, 0.0) else float(wilcoxon(d_c, zero_method="wilcox", alternative="two-sided").pvalue)
            return float(np.mean(d_c)), p_val

        d_nu, p_nu = _stats_pair(mat_n, mat_u)
        d_npn, p_npn = _stats_pair(mat_n, mat_pn)
        d_npjn, p_npjn = _stats_pair(mat_n, mat_pjn)

        rows.append({
            'arm': arm, 'budget': int(B), 'method': m,
            'mean_J': float(grp['J_sel'].mean()), 'mean_S': float(grp['S_sel'].mean()),
            'mean_total_shots': float(grp['total_shots'].mean()),
            'rmse_uniform': float(np.sqrt(np.mean(mat_u ** 2))),
            'rmse_neyman': float(np.sqrt(np.mean(mat_n ** 2))),
            'rmse_neyman_ci_lo': _cluster_bootstrap_ci(mat_n, 'rmse')[0],
            'rmse_neyman_ci_hi': _cluster_bootstrap_ci(mat_n, 'rmse')[1],
            'rmse_plain_matched_S_N': float(np.sqrt(np.mean(mat_pn ** 2))),
            'rmse_plain_matched_S_JN': float(np.sqrt(np.mean(mat_pjn ** 2))),
            'delta_neyman_vs_uniform': d_nu, 'p_neyman_vs_uniform': p_nu,
            'delta_neyman_vs_plain_N': d_npn, 'p_neyman_vs_plain_N': p_npn,
            'delta_neyman_vs_plain_JN': d_npjn, 'p_neyman_vs_plain_JN': p_npjn,
        })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[SAVED] Mode III Neyman summary: {out_csv} ({len(rows)} rows)")


def run_full_phase3_benchmark(
    n_circuits: int = 30,
    seeds: range = range(1, 31),
    p_CNOT: float = 0.075,
    workers: int = 10,
    output_dir: str = '02_novel_contribution/results/phase3_statistical_benchmark'
):
    verify_fast_engine_against_pennylane(n_qubits=3, p_cnot=p_CNOT)
    print(f"[VERIFIED] FastDensitySimulator(n=3) matches PennyLane default.mixed to < 1e-13.")

    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    valid_circuits, excluded_log = get_preregistered_circuits(n_circuits=n_circuits)
    with open(os.path.join(output_dir, 'target_circuit_exclusion_log.json'), 'w') as f:
        json.dump(excluded_log, f, indent=2)

    tasks = [(c_info, seeds, p_CNOT, checkpoint_dir) for c_info in valid_circuits]
    t_start = time.time()
    all_rows, all_ablation, all_mode3 = [], [], []

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
            for c_id, r_list, ab_list, m3_list in pool.map(_worker_wrapper, tasks):
                all_rows.extend(r_list)
                all_ablation.extend(ab_list)
                all_mode3.extend(m3_list)
    else:
        for task in tasks:
            c_id, r_list, ab_list, m3_list = _worker_wrapper(task)
            all_rows.extend(r_list)
            all_ablation.extend(ab_list)
            all_mode3.extend(m3_list)

    elapsed = time.time() - t_start
    print(f"\n[COMPLETE] Simulation finished in {elapsed:.1f}s ({len(all_rows)} Phase 3 rows)")

    final_csv = os.path.join(output_dir, 'phase3_results.csv')
    tmp_final = final_csv + f".tmp.{os.getpid()}"
    with open(tmp_final, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(all_rows)
    os.replace(tmp_final, final_csv)
    print(f"[SAVED] {final_csv}")

    ab_csv = os.path.join(os.path.dirname(output_dir), 'sim_standalone_insertion_ablation.csv')
    _summarize_ablation(pd.DataFrame(all_ablation), ab_csv, n_circuits, len(list(seeds)), elapsed)

    m3_csv = os.path.join(output_dir, 'sim_mode_iii_neyman.csv')
    _summarize_mode3(pd.DataFrame(all_mode3), m3_csv)

    from analyze_phase3_results import run_full_phase3_analysis
    run_full_phase3_analysis(final_csv, output_dir=output_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Unified Phase 3 Benchmark Orchestrator")
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--n_circuits', type=int, default=30)
    parser.add_argument('--p_CNOT', type=float, default=0.075)
    parser.add_argument('--output_dir', type=str, default='02_novel_contribution/results/phase3_statistical_benchmark')
    args = parser.parse_args()
    run_full_phase3_benchmark(
        n_circuits=args.n_circuits, workers=args.workers, p_CNOT=args.p_CNOT, output_dir=args.output_dir
    )
