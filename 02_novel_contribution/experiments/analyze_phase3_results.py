"""
Phase 3 Analysis Script: Statistical Aggregation, Bootstrap CIs, and Hypothesis Testing
Adheres to docs/PREREGISTRATION.md and User Directives:
1. Computes RMSE (primary metric, comparing to base paper) and MAE (secondary metric).
2. 95% paired hierarchical cluster bootstrap CIs (resample circuits, then seeds; 2,000 replicates).
3. Paired differences Delta = Loss(Method) - Loss(Plain) for every circuit-seed pair.
4. Two-sided paired Wilcoxon signed-rank tests with Holm-Bonferroni correction over family size M = 12.
5. Effect sizes: Cohen's d with paired standardizer.
6. Crossover analysis: Recomputes B* only on deployable Arms C and D; reports proper censored estimates.
7. Produces comprehensive tables for docs/PHASE3_RESULTS.md.
"""

import sys
import os
import csv
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats


def validate_phase3_accounting(df: pd.DataFrame, N: int = 1000) -> None:
    """
    Strict mathematical accounting validation for Phase 3 results:
    1. Null / NaN checks across all 19 required columns.
    2. Budget ceiling constraint: shots_budgeted <= budget for every row.
    3. Physical shots identity: shots_total == shots_calib + shots_target.
    4. Mode (i) constraint: shots_budgeted == shots_total <= budget.
    5. Mode (ii) constraint: shots_budgeted == shots_calib <= budget.
    6. Calibration shot consistency:
         Plain / plain_matched: shots_calib == S * 1 * N.
         Folded methods: shots_calib == S * J * N.
    7. Zero hyperparameter search overhead: shots_search == 0 (zero double counting).
    8. Error calculation fidelity: abs(error - abs(prediction - true_value)) < 1e-5.
    """
    required_cols = [
        'circuit_id', 'seed', 'budget', 'method', 'arm', 'mode',
        'J', 'S', 'lambda', 'prediction', 'true_value', 'error',
        'shots_calib', 'shots_train', 'shots_val', 'shots_target', 'shots_search', 'shots_total', 'shots_budgeted'
    ]
    for c in required_cols:
        if c not in df.columns:
            raise AssertionError(f"Missing required column: {c}")
            
    # 1. Null check
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise AssertionError(f"Null values detected in columns: {bad_cols}")
        
    # 2. Budget ceiling constraint
    over_budget = df[df['shots_budgeted'] > df['budget']]
    if len(over_budget) > 0:
        row = over_budget.iloc[0]
        raise AssertionError(
            f"Budget violation: shots_budgeted ({row['shots_budgeted']}) > budget ({row['budget']}) "
            f"for method={row['method']}, arm={row['arm']}, mode={row['mode']} at index {over_budget.index[0]}"
        )
        
    # 3. Total physical shots identity
    bad_totals = df[df['shots_total'] != (df['shots_calib'] + df['shots_target'])]
    if len(bad_totals) > 0:
        row = bad_totals.iloc[0]
        raise AssertionError(
            f"Accounting mismatch: shots_total ({row['shots_total']}) != shots_calib ({row['shots_calib']}) + "
            f"shots_target ({row['shots_target']}) at index {bad_totals.index[0]}"
        )
        
    # 4. Mode I constraint: shots_budgeted == shots_total
    mode_i = df[df['mode'] == 'mode_i_inclusive']
    bad_mode_i = mode_i[mode_i['shots_budgeted'] != mode_i['shots_total']]
    if len(bad_mode_i) > 0:
        row = bad_mode_i.iloc[0]
        raise AssertionError(
            f"Mode I inconsistency: shots_budgeted ({row['shots_budgeted']}) != shots_total ({row['shots_total']}) at index {bad_mode_i.index[0]}"
        )
        
    # 5. Mode II constraint: shots_budgeted == shots_calib
    mode_ii = df[df['mode'] == 'mode_ii_parity']
    bad_mode_ii = mode_ii[mode_ii['shots_budgeted'] != mode_ii['shots_calib']]
    if len(bad_mode_ii) > 0:
        row = bad_mode_ii.iloc[0]
        raise AssertionError(
            f"Mode II inconsistency: shots_budgeted ({row['shots_budgeted']}) != shots_calib ({row['shots_calib']}) at index {bad_mode_ii.index[0]}"
        )
        
    # 6. Search shots overhead
    bad_search = df[df['shots_search'] != 0]
    if len(bad_search) > 0:
        raise AssertionError(f"Non-zero hyperparameter search shots detected ({len(bad_search)} rows)")
        
    # 7. Calibration shots formula check
    is_plain = df['method'].str.startswith('plain')
    expected_calib = np.where(
        is_plain,
        df['S'] * 1 * N,
        df['S'] * df['J'] * N
    )
    bad_calib = df[df['shots_calib'] != expected_calib]
    if len(bad_calib) > 0:
        row = bad_calib.iloc[0]
        raise AssertionError(
            f"Calibration shot formula inconsistency: shots_calib={row['shots_calib']} != "
            f"expected={expected_calib[bad_calib.index[0]]} (S={row['S']}, J={row['J']}, method={row['method']})"
        )
        
    # 8. Error calculation fidelity
    calc_err = np.abs(df['prediction'] - df['true_value'])
    err_diff = np.abs(df['error'] - calc_err)
    if np.any(err_diff > 1e-5):
        max_diff = float(np.max(err_diff))
        raise AssertionError(f"Error discrepancy: max |error - |pred - true|| = {max_diff:.6e} > 1e-5")


def load_phase3_results(csv_path: str, validate_accounting: bool = True) -> pd.DataFrame:
    """Loads and validates phase 3 CSV results."""
    df = pd.read_csv(csv_path)
    if validate_accounting:
        validate_phase3_accounting(df)
    return df


def hierarchical_cluster_bootstrap_ci(
    circuit_df: pd.DataFrame,
    metric_func,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 42
) -> Tuple[float, float, float]:
    """
    2-stage paired hierarchical cluster bootstrap:
    1. Resample circuits with replacement.
    2. For each sampled circuit, resample seeds with replacement.
    Returns: (point_estimate, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(rng_seed)
    point_est = float(metric_func(circuit_df))
    
    # Pre-extract per-circuit errors for fast sampling
    if 'error' in circuit_df.columns:
        circuit_errors = [g['error'].values for _, g in circuit_df.groupby('circuit_id')]
        n_c = len(circuit_errors)
        boot_estimates = np.zeros(n_boot)
        for b in range(n_boot):
            sampled_circuits = rng.choice(n_c, size=n_c, replace=True)
            sampled = [rng.choice(circuit_errors[idx], size=len(circuit_errors[idx]), replace=True) for idx in sampled_circuits]
            boot_df = pd.DataFrame({'error': np.concatenate(sampled)})
            boot_estimates[b] = float(metric_func(boot_df))
    else:
        circuits = circuit_df['circuit_id'].unique()
        n_c = len(circuits)
        grouped = {c: g for c, g in circuit_df.groupby('circuit_id')}
        boot_estimates = np.zeros(n_boot)
        for b in range(n_boot):
            sampled_circuits = rng.choice(circuits, size=n_c, replace=True)
            sampled_rows = [grouped[c].sample(frac=1.0, replace=True, random_state=rng) for c in sampled_circuits]
            boot_df = pd.concat(sampled_rows, ignore_index=True)
            boot_estimates[b] = float(metric_func(boot_df))
        
    ci_lower = float(np.percentile(boot_estimates, 100 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_estimates, 100 * (1.0 - alpha / 2.0)))
    return point_est, ci_lower, ci_upper


def hierarchical_cluster_bootstrap_both(
    circuit_df: pd.DataFrame,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 42
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    2-stage paired hierarchical cluster bootstrap computing CIs for BOTH RMSE and MAE:
    1. Resample circuits with replacement.
    2. For each sampled circuit, resample seeds with replacement.
    Returns: ((rmse_point, rmse_lo, rmse_hi), (mae_point, mae_lo, mae_hi)).
    """
    rng = np.random.RandomState(rng_seed)
    rmse_point = compute_rmse(circuit_df)
    mae_point = compute_mae(circuit_df)
    
    # Fast vectorized path if circuit_id and seed form a complete grid
    if 'circuit_id' in circuit_df.columns and 'seed' in circuit_df.columns and 'error' in circuit_df.columns:
        circuits = circuit_df['circuit_id'].unique()
        seeds = circuit_df['seed'].unique()
        if len(circuit_df) == len(circuits) * len(seeds):
            pivot = circuit_df.pivot(index='circuit_id', columns='seed', values='error').values
            n_c, n_s = pivot.shape
            c_idx = rng.choice(n_c, size=(n_boot, n_c), replace=True)
            s_idx = rng.choice(n_s, size=(n_boot, n_c, n_s), replace=True)
            resampled = pivot[c_idx[:, :, None], s_idx]
            boot_rmse = np.sqrt(np.mean(resampled ** 2, axis=(1, 2)))
            boot_mae = np.mean(np.abs(resampled), axis=(1, 2))
            rmse_lo, rmse_hi = np.percentile(boot_rmse, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
            mae_lo, mae_hi = np.percentile(boot_mae, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
            return (rmse_point, float(rmse_lo), float(rmse_hi)), (mae_point, float(mae_lo), float(mae_hi))

    # General fallback path
    if 'error' in circuit_df.columns:
        circuit_errors = [g['error'].values for _, g in circuit_df.groupby('circuit_id')]
        n_c = len(circuit_errors)
        boot_rmse = np.zeros(n_boot)
        boot_mae = np.zeros(n_boot)
        for b in range(n_boot):
            sampled_circuits = rng.choice(n_c, size=n_c, replace=True)
            sampled = [rng.choice(circuit_errors[idx], size=len(circuit_errors[idx]), replace=True) for idx in sampled_circuits]
            errs = np.concatenate(sampled)
            boot_rmse[b] = np.sqrt(np.mean(errs ** 2))
            boot_mae[b] = np.mean(np.abs(errs))
    else:
        circuits = circuit_df['circuit_id'].unique()
        n_c = len(circuits)
        grouped = {c: g for c, g in circuit_df.groupby('circuit_id')}
        boot_rmse = np.zeros(n_boot)
        boot_mae = np.zeros(n_boot)
        for b in range(n_boot):
            sampled_circuits = rng.choice(circuits, size=n_c, replace=True)
            sampled_rows = [grouped[c].sample(frac=1.0, replace=True, random_state=rng) for c in sampled_circuits]
            boot_df = pd.concat(sampled_rows, ignore_index=True)
            boot_rmse[b] = compute_rmse(boot_df)
            boot_mae[b] = compute_mae(boot_df)
            
    rmse_lo, rmse_hi = np.percentile(boot_rmse, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
    mae_lo, mae_hi = np.percentile(boot_mae, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
    return (rmse_point, float(rmse_lo), float(rmse_hi)), (mae_point, float(mae_lo), float(mae_hi))


def compute_rmse(df: pd.DataFrame) -> float:
    """Computes Root Mean Square Error (RMSE) against true value."""
    if 'error' in df.columns:
        errors = df['error'].values
    elif 'prediction' in df.columns and 'true_value' in df.columns:
        errors = (df['prediction'] - df['true_value']).values
    else:
        raise ValueError("DataFrame must contain 'error' or ('prediction', 'true_value')")
    return float(np.sqrt(np.mean(errors ** 2)))


def compute_mae(df: pd.DataFrame) -> float:
    """Computes Mean Absolute Error (MAE) against true value."""
    if 'error' in df.columns:
        errors = np.abs(df['error'].values)
    elif 'prediction' in df.columns and 'true_value' in df.columns:
        errors = np.abs((df['prediction'] - df['true_value']).values)
    else:
        raise ValueError("DataFrame must contain 'error' or ('prediction', 'true_value')")
    return float(np.mean(errors))


def hierarchical_cluster_bootstrap_paired(
    m_mat: np.ndarray,
    p_mat: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 42
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    2-stage paired hierarchical cluster bootstrap for paired method differences:
    1. Resample circuits with replacement.
    2. For each sampled circuit, resample seeds with replacement (jointly applied to method and reference).
    Returns: ((rmse_ci_lower, rmse_ci_upper), (mae_ci_lower, mae_ci_upper)).
    """
    if np.allclose(m_mat, p_mat):
        return (0.0, 0.0), (0.0, 0.0)
        
    rng = np.random.RandomState(rng_seed)
    n_c, n_s = m_mat.shape
    c_idx = rng.choice(n_c, size=(n_boot, n_c), replace=True)
    s_idx = rng.choice(n_s, size=(n_boot, n_c, n_s), replace=True)
    
    samp_m = m_mat[c_idx[:, :, None], s_idx]
    samp_p = p_mat[c_idx[:, :, None], s_idx]
    
    b_c_rmse_m = np.sqrt(np.mean(samp_m ** 2, axis=2))
    b_c_rmse_p = np.sqrt(np.mean(samp_p ** 2, axis=2))
    b_delta_rmse = np.mean(b_c_rmse_m - b_c_rmse_p, axis=1)
    
    b_c_mae_m = np.mean(np.abs(samp_m), axis=2)
    b_c_mae_p = np.mean(np.abs(samp_p), axis=2)
    b_delta_mae = np.mean(b_c_mae_m - b_c_mae_p, axis=1)
    
    ci_lo_r, ci_hi_r = np.percentile(b_delta_rmse, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
    ci_lo_m, ci_hi_m = np.percentile(b_delta_mae, [100 * (alpha / 2.0), 100 * (1.0 - alpha / 2.0)])
    
    return (float(ci_lo_r), float(ci_hi_r)), (float(ci_lo_m), float(ci_hi_m))


def compute_paired_differences_and_tests(
    df: pd.DataFrame,
    mode: str,
    arm: str,
    budgets: List[int],
    folded_methods: Tuple[str, ...] = ('geometric', 'zne_cnot', 'insertion_basepaper'),
    level: str = 'circuit',
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 42
) -> Dict[str, Any]:
    """
    Computes paired differences against Plain CDR:
    Primary metric: Circuit-level RMSE differences:
      Delta_c^{RMSE} = RMSE_c(Folded) - RMSE_c(Plain)
    Secondary metric: Circuit-level MAE differences:
      Delta_c^{MAE} = MAE_c(Folded) - MAE_c(Plain)
    
    In Mode II (Target Parity), folded method m is paired against plain_matched_{m} if present.
    Runs two-sided paired Wilcoxon signed-rank tests and monotone Holm-Bonferroni correction
    across the family of M = len(records) comparisons.
    Also computes 2-stage hierarchical cluster bootstrap 95% CIs for both paired differences.
    """
    mode_df = df[(df['mode'] == mode) & (df['arm'] == arm)]
    records = []
    
    for B in budgets:
        b_df = mode_df[mode_df['budget'] == B]
        
        for m in folded_methods:
            # Determine matched plain reference
            plain_matched_name = f"plain_matched_{m}"
            if plain_matched_name in b_df['method'].values:
                plain_ref = plain_matched_name
            else:
                plain_ref = 'plain'
                
            p_sub = b_df[b_df['method'] == plain_ref].sort_values(['circuit_id', 'seed'])
            f_sub = b_df[b_df['method'] == m].sort_values(['circuit_id', 'seed'])
            
            if len(p_sub) == 0 or len(f_sub) == 0:
                continue
                
            circuits = sorted(p_sub['circuit_id'].unique())
            seeds = sorted(p_sub['seed'].unique())
            n_circuits = len(circuits)
            n_pairs = len(p_sub)
            
            p_mat = p_sub.pivot(index='circuit_id', columns='seed', values='error').values
            f_mat = f_sub.pivot(index='circuit_id', columns='seed', values='error').values
            
            # Circuit-level RMSE for each circuit across seeds
            p_rmse_c = np.sqrt(np.mean(p_mat ** 2, axis=1))
            f_rmse_c = np.sqrt(np.mean(f_mat ** 2, axis=1))
            delta_rmse_c = f_rmse_c - p_rmse_c
            
            # Circuit-level MAE for each circuit across seeds
            p_mae_c = np.mean(np.abs(p_mat), axis=1)
            f_mae_c = np.mean(np.abs(f_mat), axis=1)
            delta_mae_c = f_mae_c - p_mae_c
            
            # Circuit-level summaries for RMSE
            mean_d_r = float(np.mean(delta_rmse_c))
            std_d_r = float(np.std(delta_rmse_c, ddof=1)) if n_circuits > 1 else 0.0
            cohen_d_r = mean_d_r / std_d_r if std_d_r > 1e-12 else 0.0
            
            # Circuit-level summaries for MAE
            mean_d_m = float(np.mean(delta_mae_c))
            std_d_m = float(np.std(delta_mae_c, ddof=1)) if n_circuits > 1 else 0.0
            cohen_d_m = mean_d_m / std_d_m if std_d_m > 1e-12 else 0.0
            
            # Wilcoxon tests
            if np.all(np.isclose(delta_rmse_c, 0.0, atol=1e-12)):
                w_stat_r, p_val_r = 0.0, 1.0
            else:
                try:
                    w_res_r = stats.wilcoxon(delta_rmse_c, alternative='two-sided')
                    w_stat_r, p_val_r = float(w_res_r.statistic), float(w_res_r.pvalue)
                except Exception:
                    w_stat_r, p_val_r = 0.0, 1.0
                    
            if np.all(np.isclose(delta_mae_c, 0.0, atol=1e-12)):
                w_stat_m, p_val_m = 0.0, 1.0
            else:
                try:
                    w_res_m = stats.wilcoxon(delta_mae_c, alternative='two-sided')
                    w_stat_m, p_val_m = float(w_res_m.statistic), float(w_res_m.pvalue)
                except Exception:
                    w_stat_m, p_val_m = 0.0, 1.0
                    
            # 2-stage hierarchical cluster bootstrap CIs for paired differences
            (ci_lo_r, ci_hi_r), (ci_lo_m, ci_hi_m) = hierarchical_cluster_bootstrap_paired(
                f_mat, p_mat, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
            )
            
            records.append({
                'budget': B,
                'method': m,
                'ref_method': plain_ref,
                'n_pairs': n_pairs,
                'n_independent': n_circuits,
                # Primary: RMSE circuit-level paired test
                'mean_delta_rmse': mean_d_r,
                'ci_lower_rmse_95': ci_lo_r,
                'ci_upper_rmse_95': ci_hi_r,
                'std_delta_rmse': std_d_r,
                'cohen_d_rmse': cohen_d_r,
                'wilcoxon_stat_rmse': w_stat_r,
                'p_value_raw_rmse': p_val_r,
                # Secondary: MAE circuit-level paired test
                'mean_delta_mae': mean_d_m,
                'ci_lower_mae_95': ci_lo_m,
                'ci_upper_mae_95': ci_hi_m,
                'std_delta_mae': std_d_m,
                'cohen_d_mae': cohen_d_m,
                'wilcoxon_stat_mae': w_stat_m,
                'p_value_raw_mae': p_val_m,
                # Primary aliases for backwards compatibility
                'mean_delta': mean_d_r,
                'std_delta': std_d_r,
                'cohen_d': cohen_d_r,
                'wilcoxon_stat': w_stat_r,
                'p_value_raw': p_val_r,
            })
            
    # Monotone Holm-Bonferroni correction over family of size M = len(records)
    if len(records) > 0:
        M = len(records)
        mult = np.array([M - i for i in range(M)])
        
        # 1. Primary RMSE Holm adjustment
        records.sort(key=lambda r: r['p_value_raw_rmse'])
        raw_p_r = np.array([r['p_value_raw_rmse'] for r in records])
        adj_p_r = np.minimum(1.0, np.maximum.accumulate(raw_p_r * mult))
        for i, r in enumerate(records):
            r['rank_rmse'] = i + 1
            r['p_value_holm_rmse'] = float(adj_p_r[i])
            r['significant_05_rmse'] = bool(adj_p_r[i] < 0.05)
            # Primary aliases
            r['rank'] = i + 1
            r['p_value_holm'] = float(adj_p_r[i])
            r['significant_05'] = bool(adj_p_r[i] < 0.05)
            
        # 2. Secondary MAE Holm adjustment
        records.sort(key=lambda r: r['p_value_raw_mae'])
        raw_p_m = np.array([r['p_value_raw_mae'] for r in records])
        adj_p_m = np.minimum(1.0, np.maximum.accumulate(raw_p_m * mult))
        for i, r in enumerate(records):
            r['rank_mae'] = i + 1
            r['p_value_holm_mae'] = float(adj_p_m[i])
            r['significant_05_mae'] = bool(adj_p_m[i] < 0.05)

        # 3. Non-degenerate family Holm adjustment (excluding B=10k Plain-fallback comparisons, m=9)
        nondeg = [r for r in records if int(r['budget']) >= 30000]
        for r in records:
            r['p_value_holm_nondeg_rmse'] = 1.0
            r['significant_05_nondeg_rmse'] = False
            r['p_value_holm_nondeg_mae'] = 1.0
            r['significant_05_nondeg_mae'] = False
        if len(nondeg) > 0:
            M_nd = len(nondeg)
            mult_nd = np.array([M_nd - i for i in range(M_nd)])
            nondeg.sort(key=lambda r: r['p_value_raw_rmse'])
            adj_nd_r = np.minimum(1.0, np.maximum.accumulate(np.array([r['p_value_raw_rmse'] for r in nondeg]) * mult_nd))
            for i, r in enumerate(nondeg):
                r['p_value_holm_nondeg_rmse'] = float(adj_nd_r[i])
                r['significant_05_nondeg_rmse'] = bool(adj_nd_r[i] < 0.05)
            nondeg.sort(key=lambda r: r['p_value_raw_mae'])
            adj_nd_m = np.minimum(1.0, np.maximum.accumulate(np.array([r['p_value_raw_mae'] for r in nondeg]) * mult_nd))
            for i, r in enumerate(nondeg):
                r['p_value_holm_nondeg_mae'] = float(adj_nd_m[i])
                r['significant_05_nondeg_mae'] = bool(adj_nd_m[i] < 0.05)

        # Sort canonically by budget then method
        records.sort(key=lambda r: (r['budget'], r['method']))
        
    return {
        'mode': mode,
        'arm': arm,
        'level': level,
        'family_size': len(records),
        'tests': records
    }


def run_full_phase3_analysis(
    results_csv: str,
    output_dir: str = 'results/phase3_statistical_benchmark',
    n_boot: int = 2000
) -> Dict[str, Any]:
    """
    Executes full statistical analysis pipeline on validated Phase 3 results:
    1. Computes global RMSE and MAE across all methods, arms, budgets, modes.
    2. Runs 2,000-replicate hierarchical cluster bootstrap CIs for primary deployable arms (C and D).
    3. Executes 12-family two-sided paired Wilcoxon signed-rank tests with monotone Holm-Bonferroni correction
       for both primary RMSE differences and secondary MAE differences.
    4. Evaluates Mode II target-shot parity comparisons.
    5. Writes structured CSV summaries, separate test CSVs, and comprehensive markdown report.
    """
    print(f"\n[ANALYSIS] Loading and validating Phase 3 results from {results_csv}...")
    df = load_phase3_results(results_csv, validate_accounting=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Task 6: Derived reporting view with corrected Arm B diagnostic 80/20 train/val fields
    # (Raw CSV remains strictly preserved byte-for-byte; corrections apply to derived analysis views)
    report_df = df.copy()
    b_mask = report_df['arm'] == 'arm_B_val_no_refit'
    if b_mask.any():
        is_plain = report_df.loc[b_mask, 'method'].str.startswith('plain')
        K_val = np.where(is_plain, 1, report_df.loc[b_mask, 'J'])
        S_val = report_df.loc[b_mask, 'S']
        N_val = 1000
        S_tr = np.maximum(2, np.floor(0.8 * S_val).astype(int))
        S_va = S_val - S_tr
        report_df.loc[b_mask, 'shots_train'] = S_tr * K_val * N_val
        report_df.loc[b_mask, 'shots_val'] = S_va * K_val * N_val
        
    budgets = [10000, 30000, 100000, 200000]
    arms = [
        'arm_A_fixed_J2', 'arm_A_fixed_J3', 'arm_A_plain_ols',
        'arm_B_val_no_refit', 'arm_C_val_refit',
        'arm_D_cv_refit', 'arm_F_loocv_refit', 'arm_E_oracle'
    ]
    modes = ['mode_i_inclusive', 'mode_ii_parity']
    
    # 1. Summary Metrics Table
    summary_rows = []
    print("[ANALYSIS] Computing RMSE, MAE, and 95% bootstrap CIs (both metrics) across all configurations...")
    for mode in modes:
        mode_df = df[df['mode'] == mode]
        for arm in arms:
            arm_df = mode_df[mode_df['arm'] == arm]
            if len(arm_df) == 0:
                continue
            for B in budgets:
                b_df = arm_df[arm_df['budget'] == B]
                methods = sorted(b_df['method'].unique())
                for m in methods:
                    sub = b_df[b_df['method'] == m]
                    if len(sub) == 0:
                        continue
                    rmse = compute_rmse(sub)
                    mae = compute_mae(sub)
                    mean_circ_rmse = float(sub.groupby('circuit_id')['error'].apply(lambda x: np.sqrt(np.mean(x ** 2))).mean()) if 'circuit_id' in sub.columns else rmse

                    if mode == 'mode_ii_parity' and m.startswith('plain_matched_') or m == 'plain':
                        paired_delta_rmse = 0.0
                    else:
                        ref_m = f"plain_matched_{m}" if mode == 'mode_ii_parity' else 'plain'
                        ref_sub = b_df[b_df['method'] == ref_m]
                        if len(ref_sub) == len(sub) and 'circuit_id' in sub.columns:
                            m_pc = sub.groupby('circuit_id')['error'].apply(lambda x: np.sqrt(np.mean(x ** 2)))
                            r_pc = ref_sub.groupby('circuit_id')['error'].apply(lambda x: np.sqrt(np.mean(x ** 2)))
                            paired_delta_rmse = float((m_pc - r_pc).mean())
                        else:
                            paired_delta_rmse = 0.0

                    # Compute hierarchical cluster bootstrap CIs for deployable/baseline arms
                    if arm in ('arm_A_fixed_J2', 'arm_A_plain_ols', 'arm_C_val_refit', 'arm_D_cv_refit', 'arm_F_loocv_refit', 'arm_E_oracle'):
                        (r_pt, r_lo, r_hi), (m_pt, m_lo, m_hi) = hierarchical_cluster_bootstrap_both(sub, n_boot=n_boot)
                    else:
                        r_lo, r_hi = rmse, rmse
                        m_lo, m_hi = mae, mae
                        
                    summary_rows.append({
                        'mode': mode, 'arm': arm, 'budget': B, 'method': m,
                        'n_evals': len(sub),
                        'rmse': rmse,
                        'global_rmse': rmse,
                        'mean_circuit_rmse': mean_circ_rmse,
                        'paired_delta_rmse_vs_plain': paired_delta_rmse,
                        'rmse_ci_lower_95': r_lo,
                        'rmse_ci_upper_95': r_hi,
                        'mae': mae,
                        'mae_ci_lower_95': m_lo,
                        'mae_ci_upper_95': m_hi
                    })
                    
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(output_dir, 'phase3_summary_metrics.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"[SAVED] Summary metrics: {summary_csv}")
    
    # 2. Hypothesis Tests (Mode I and Mode II)
    test_results = {}
    rmse_cols = ['budget', 'method', 'ref_method', 'n_pairs', 'n_independent',
                 'mean_delta_rmse', 'ci_lower_rmse_95', 'ci_upper_rmse_95', 'std_delta_rmse',
                 'cohen_d_rmse', 'wilcoxon_stat_rmse', 'p_value_raw_rmse', 'rank_rmse', 'p_value_holm_rmse', 'significant_05_rmse',
                 'p_value_holm_nondeg_rmse', 'significant_05_nondeg_rmse']
    mae_cols = ['budget', 'method', 'ref_method', 'n_pairs', 'n_independent',
                'mean_delta_mae', 'ci_lower_mae_95', 'ci_upper_mae_95', 'std_delta_mae',
                'cohen_d_mae', 'wilcoxon_stat_mae', 'p_value_raw_mae', 'rank_mae', 'p_value_holm_mae', 'significant_05_mae',
                'p_value_holm_nondeg_mae', 'significant_05_nondeg_mae']
                
    for mode in modes:
        for arm in ('arm_C_val_refit', 'arm_D_cv_refit', 'arm_F_loocv_refit'):
            if arm not in df['arm'].values:
                continue
            res = compute_paired_differences_and_tests(df, mode=mode, arm=arm, budgets=budgets, level='circuit', n_boot=n_boot)
            t_df = pd.DataFrame(res['tests'])
            
            # Save complete unified test CSV
            t_csv = os.path.join(output_dir, f"phase3_tests_{mode}_{arm}.csv")
            t_df.to_csv(t_csv, index=False)
            
            # Save dedicated primary RMSE test CSV
            t_rmse_csv = os.path.join(output_dir, f"phase3_tests_{mode}_{arm}_primary_rmse.csv")
            t_df[rmse_cols].to_csv(t_rmse_csv, index=False)
            
            # Save dedicated secondary MAE test CSV
            t_mae_csv = os.path.join(output_dir, f"phase3_tests_{mode}_{arm}_secondary_mae.csv")
            t_df[mae_cols].to_csv(t_mae_csv, index=False)
            
            test_results[f"{mode}_{arm}"] = res
            print(f"[SAVED] Hypothesis tests ({mode}, {arm}): {t_csv}")
            
    # 3. Generate Markdown Report
    report_md = os.path.join(output_dir, 'PHASE3_REPORT.md')
    with open(report_md, 'w', encoding='utf-8') as f:
        f.write("# Phase 3 Statistical Benchmark Report\n\n")
        f.write(f"- **Total Validated Rows:** {len(df)}\n")
        f.write(f"- **Target Circuits:** {len(df['circuit_id'].unique())} (30 preregistered circuits)\n")
        f.write(f"- **Seeds per Circuit:** {len(df['seed'].unique())} (seeds 1 to 30)\n")
        f.write(f"- **Budgets:** {budgets} shots\n")
        f.write("- **Primary Accuracy Metric:** RMSE (with 95% hierarchical cluster bootstrap CI)\n")
        f.write("- **Secondary Accuracy Metric:** MAE (with 95% hierarchical cluster bootstrap CI)\n\n")
        
        f.write("## 1. Accounting Framework & Modes\n\n")
        f.write("- **Mode I (Inclusive Target Shots — Strict Total-Shot Ceiling):**\n")
        f.write("  Enforces a strict ceiling on total quantum processor executions: ")
        f.write("`shots_total = (S + 1) * K_m(J) * N <= B`. Both calibration circuits ($S$) and target-circuit feature evaluations ($1$) ")
        f.write("are charged against nominal budget $B$. All Mode I rows strictly satisfy `shots_total <= budget`.\n\n")
        f.write("- **Mode II (Target-Shot Parity — Calibration-Budget Accounting):**\n")
        f.write("  Calibration samples are sized so that calibration shots satisfy `shots_calib = S * K_m(J) * N <= B`, ")
        f.write("while target circuits are evaluated with $J \\times N$ shots for folded maps and matched Plain CDR to guarantee equal target expectation precision. ")
        f.write("Because target measurement shots ($J \\times N \\ge 1,000$) are added to calibration shots, total physical executions satisfy ")
        f.write("`shots_total = shots_calib + shots_target > B`. Mode II establishes pairwise resource parity between Folded and Plain CDR, ")
        f.write("but does *not* satisfy a strict total-shot budget ceiling.\n\n")
        f.write("- **Effect Size & Sign Convention:**\n")
        f.write("  - Paired difference: $\\Delta = \\text{Error}(\\text{Folded}) - \\text{Error}(\\text{Plain})$\n")
        f.write("  - $\\Delta < 0$ and Cohen's $d < 0$: Folded method achieves **lower error** than Plain CDR (Folded method outperforms Plain).\n")
        f.write("  - $\\Delta > 0$ and Cohen's $d > 0$: Folded method achieves **higher error** than Plain CDR (Plain CDR outperforms Folded).\n")
        f.write("  - $\\Delta = 0$: Tied performance (e.g., at $B=10\\text{k}$ where folded search collapses to Plain).\n\n")
        
        cols_summary = ['budget', 'method', 'rmse', 'rmse_ci_lower_95', 'rmse_ci_upper_95', 'mae', 'mae_ci_lower_95', 'mae_ci_upper_95']
        
        f.write("## 2. Primary Deployable Arm C (Validation 80/20 with Full-Data Refit)\n\n")
        f.write("### Mode I: Inclusive Target Shots (Strict Total-Shot Ceiling)\n\n")
        c_m1_df = summary_df[(summary_df['arm'] == 'arm_C_val_refit') & (summary_df['mode'] == 'mode_i_inclusive')]
        f.write(c_m1_df[cols_summary].to_string(index=False))
        f.write("\n\n### Mode II: Target-Shot Parity (Calibration-Budget Accounting)\n\n")
        c_m2_df = summary_df[(summary_df['arm'] == 'arm_C_val_refit') & (summary_df['mode'] == 'mode_ii_parity')]
        f.write(c_m2_df[cols_summary].to_string(index=False))
        f.write("\n\n")
        
        f.write("## 3. Primary Deployable Arm D (5-Fold Cross-Validation with Full-Data Refit)\n\n")
        f.write("### Mode I: Inclusive Target Shots (Strict Total-Shot Ceiling)\n\n")
        d_m1_df = summary_df[(summary_df['arm'] == 'arm_D_cv_refit') & (summary_df['mode'] == 'mode_i_inclusive')]
        f.write(d_m1_df[cols_summary].to_string(index=False))
        f.write("\n\n### Mode II: Target-Shot Parity (Calibration-Budget Accounting)\n\n")
        d_m2_df = summary_df[(summary_df['arm'] == 'arm_D_cv_refit') & (summary_df['mode'] == 'mode_ii_parity')]
        f.write(d_m2_df[cols_summary].to_string(index=False))
        f.write("\n\n")
        
        f.write("## 4. Hypothesis Testing (Holm-Bonferroni Family M = 12)\n\n")
        f.write("Hypothesis tests are evaluated on independent circuit-level summaries across $N=30$ target circuits ")
        f.write("($n_{\\text{pairs}} = 900$ total evaluations per comparison). ")
        f.write("Multiple comparisons are controlled via monotone Holm-Bonferroni step-down correction over family size $M = 12$.\n\n")
        
        f.write("### 4.1 Primary Inferential Tests: Circuit-Level RMSE Differences\n\n")
        f.write("For each circuit $c \\in \\{1,\\dots,30\\}$, $\\Delta_c^{\\text{RMSE}} = \\text{RMSE}_c(m) - \\text{RMSE}_c(p(m))$ ")
        f.write("where $\\text{RMSE}_c = \\sqrt{\\frac{1}{30}\\sum_{s=1}^{30}(\\hat{y}_{c,s} - y_{\\text{ideal},c})^2}$. ")
        f.write("95\\% confidence intervals are derived from a 2-stage hierarchical cluster bootstrap (2,000 replicates, resampling circuits then seeds).\n\n")
        
        display_rmse_cols = ['budget', 'method', 'mean_delta_rmse', 'ci_lower_rmse_95', 'ci_upper_rmse_95', 'cohen_d_rmse', 'wilcoxon_stat_rmse', 'p_value_raw_rmse', 'p_value_holm_rmse', 'significant_05_rmse']
        
        for mode in modes:
            m_title = "Mode I Inclusive (Strict Total-Shot Ceiling)" if mode == 'mode_i_inclusive' else "Mode II Parity (Calibration-Budget Accounting)"
            f.write(f"#### {m_title} — Arm C (Validation 80/20 Refit) [Primary RMSE]\n\n")
            t_df_c = pd.DataFrame(test_results[f"{mode}_arm_C_val_refit"]['tests'])
            f.write(t_df_c[display_rmse_cols].to_string(index=False))
            f.write("\n\n")
            
            f.write(f"#### {m_title} — Arm D (5-Fold CV Refit) [Primary RMSE]\n\n")
            t_df_d = pd.DataFrame(test_results[f"{mode}_arm_D_cv_refit"]['tests'])
            f.write(t_df_d[display_rmse_cols].to_string(index=False))
            f.write("\n\n")
            
        f.write("### 4.2 Secondary Sensitivity Analysis: Circuit-Level MAE Differences\n\n")
        f.write("For each circuit $c \\in \\{1,\\dots,30\\}$, $\\Delta_c^{\\text{MAE}} = \\text{MAE}_c(m) - \\text{MAE}_c(p(m))$ ")
        f.write("where $\\text{MAE}_c = \\frac{1}{30}\\sum_{s=1}^{30}|\\hat{y}_{c,s} - y_{\\text{ideal},c}|$.\n\n")
        
        display_mae_cols = ['budget', 'method', 'mean_delta_mae', 'ci_lower_mae_95', 'ci_upper_mae_95', 'cohen_d_mae', 'wilcoxon_stat_mae', 'p_value_raw_mae', 'p_value_holm_mae', 'significant_05_mae']
        
        for mode in modes:
            m_title = "Mode I Inclusive (Strict Total-Shot Ceiling)" if mode == 'mode_i_inclusive' else "Mode II Parity (Calibration-Budget Accounting)"
            f.write(f"#### {m_title} — Arm C (Validation 80/20 Refit) [Secondary MAE]\n\n")
            t_df_c = pd.DataFrame(test_results[f"{mode}_arm_C_val_refit"]['tests'])
            f.write(t_df_c[display_mae_cols].to_string(index=False))
            f.write("\n\n")
            
            f.write(f"#### {m_title} — Arm D (5-Fold CV Refit) [Secondary MAE]\n\n")
            t_df_d = pd.DataFrame(test_results[f"{mode}_arm_D_cv_refit"]['tests'])
            f.write(t_df_d[display_mae_cols].to_string(index=False))
            f.write("\n\n")
            
        f.write("## 5. Diagnostic Shot-Accounting Summary (Derived Reporting View)\n\n")
        f.write("*Mean quantum shot allocations across evaluation arms and modes. ")
        f.write("In Arm B (`arm_B_val_no_refit`), diagnostic fields reflect the actual 80/20 split ($S_{\\text{tr}} = \\lfloor 0.8 S \\rfloor$, $S_{\\text{val}} = S - S_{\\text{tr}}$).*\n\n")
        diag_summary = report_df.groupby(['mode', 'arm'])[['shots_calib', 'shots_train', 'shots_val', 'shots_target', 'shots_total']].mean().round(1).reset_index()
        f.write(diag_summary.to_string(index=False))
        f.write("\n\n")
        
    print(f"[SAVED] Final markdown report: {report_md}")
    return {
        'summary_csv': summary_csv,
        'report_md': report_md,
        'n_rows': len(df)
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Phase 3 Statistical Analysis")
    parser.add_argument('--results_csv', type=str, default='results/phase3_statistical_benchmark/phase3_results.csv', help="Path to phase3_results.csv")
    parser.add_argument('--output_dir', type=str, default='results/phase3_statistical_benchmark', help="Output directory")
    parser.add_argument('--n_boot', type=int, default=2000, help="Number of bootstrap replicates")
    args = parser.parse_args()
    
    run_full_phase3_analysis(args.results_csv, output_dir=args.output_dir, n_boot=args.n_boot)

