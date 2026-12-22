"""
Task 3: Rigorous Statistical Analysis & Hypothesis Testing (Upgraded)
Performs formal statistical significance testing on CDR feature map data:
- Primary test: Paired Wilcoxon signed-rank test (non-parametric, robust for N=5 seeds)
- Secondary test: Paired Student's t-test (sensitivity check)
- Multiple Testing Correction: Holm-Bonferroni step-down method across budget comparisons
- 95% Confidence Intervals via Student's t-distribution
- Standardized Effect Sizes (Cohen's d)
- One-sample tests on the validation selector tax (Oracle - Val-selected loss)
- Terminology: Training/calibration quantum shot budget (B_m = S * K_m(J) * N; K_plain=1, K_folded=J; excludes target-circuit measurements) vs Circuit Configurations (C_train = S * K_m(J))
- Outputs stats_results.txt, stats_table.csv, and markdown formatted tables
"""

import sys
import os
import numpy as np
import scipy.stats as stats
import pandas as pd

try:
    from path_utils import resolve_path, get_statistics_dir
except ImportError:
    from experiments.path_utils import resolve_path, get_statistics_dir


def compute_ci(data, confidence=0.95):
    """Compute Student's t 95% confidence interval."""
    a = np.array(data, dtype=float)
    n = len(a)
    m = np.mean(a)
    se = stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n - 1)
    return m, m - h, m + h, h


def cohens_d(x, y):
    """Compute Cohen's d effect size for paired samples."""
    diff = np.array(x) - np.array(y)
    n = len(diff)
    s = np.std(diff, ddof=1)
    if s == 0:
        return 0.0
    return float(np.mean(diff) / s)


def holm_bonferroni(p_values):
    """
    Applies Holm-Bonferroni step-down correction to an array of p-values.
    Controls Family-Wise Error Rate (FWER) without parametric distribution assumptions.
    Returns array of adjusted p-values matching the original input order.
    """
    p_vals = np.array(p_values, dtype=float)
    m = len(p_vals)
    if m == 0:
        return np.array([])
    order = np.argsort(p_vals)
    sorted_p = p_vals[order]
    
    adj_sorted = np.zeros(m)
    current_max = 0.0
    for i in range(m):
        rank = i + 1
        adj_p = min(1.0, (m - rank + 1) * sorted_p[i])
        current_max = max(current_max, adj_p)
        adj_sorted[i] = current_max
        
    adj_p_values = np.zeros(m)
    adj_p_values[order] = adj_sorted
    return adj_p_values


def run_statistical_analysis():
    print("=" * 80)
    print("TASK 3: RIGOROUS STATISTICAL ANALYSIS & HYPOTHESIS TESTING (WITH HOLM CORRECTION)")
    print("=" * 80)
    
    noise_file = resolve_path('noise_results.npy')
    if not os.path.exists(noise_file):
        print(f"ERROR: {noise_file} not found!")
        return
        
    noise_data = np.load(noise_file, allow_pickle=True).item()
    selector_file = resolve_path('selector_results.npy')
    selector_data = np.load(selector_file, allow_pickle=True).item() if os.path.exists(selector_file) else None
    
    budgets = noise_data['budgets']
    seeds = noise_data['seeds']
    p_levels = noise_data['noise_levels']
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    N_shots_per_eval = 1000
    
    report_lines = []
    report_lines.append("=" * 85)
    report_lines.append("STATISTICAL ANALYSIS REPORT: BUDGET-AWARE CDR EVALUATION")
    report_lines.append("=" * 85)
    report_lines.append(f"Sample Size: N = {len(seeds)} independent random seeds per configuration")
    report_lines.append("Primary Test: Paired Wilcoxon Signed-Rank Test (Non-parametric)")
    report_lines.append("Secondary Test: Paired Student's t-test (Parametric sensitivity check)")
    report_lines.append("Multiple Testing Correction: Holm-Bonferroni Step-Down Method")
    report_lines.append("Budget Terminology: Method-Specific Quantum Shot Budget B_m(S, J, N) = S * K_m(J) * N (K_plain=1, K_folded=J)\n")
    report_lines.append("Note: For descriptive analysis, we define low-budget (B <= 30,000 shots) and")
    report_lines.append("high-budget (B >= 100,000 shots) regimes as observed empirically.\n")
    
    table_rows = []
    
    # -------------------------------------------------------------
    # 1. Hypothesis Testing: Geometric vs. Plain CDR (at p_CNOT = 0.1)
    # -------------------------------------------------------------
    report_lines.append("1. Hypothesis Testing: Geometric vs. Plain CDR (at p_CNOT = 0.1)")
    report_lines.append("-" * 95)
    report_lines.append(f"{'Shot Budget B':<15} {'Plain Mean':<12} {'Geom Mean':<12} {'Diff (G-P)':<12} {'p (Wilcoxon)':<14} {'p (Holm)':<12} {'Cohen d':<10} {'Sig'}")
    report_lines.append("-" * 95)
    
    p = 0.1 if 0.1 in noise_data['p_CNOT_results'] else list(noise_data['p_CNOT_results'].keys())[-1]
    raw_p = noise_data['p_CNOT_results'][p].get('raw_seeds', noise_data['p_CNOT_results'][p].get('raw'))
    
    # Collect raw p-values for Holm adjustment across the 8 budget points
    geom_diffs = []
    geom_p_wilcox = []
    geom_p_t = []
    geom_pl_means = []
    geom_gm_means = []
    geom_cohen_d = []
    
    for B in budgets:
        pl_vals = [raw_p[s][B]['plain']['loss'] for s in seeds]
        gm_vals = [raw_p[s][B]['geometric']['loss'] for s in seeds]
        
        diff = np.mean(gm_vals) - np.mean(pl_vals)
        t_stat, p_val_t = stats.ttest_rel(gm_vals, pl_vals)
        
        try:
            w_stat, p_val_w = stats.wilcoxon(gm_vals, pl_vals)
        except Exception:
            p_val_w = 1.0
            
        d = cohens_d(gm_vals, pl_vals)
        
        geom_diffs.append(diff)
        geom_p_wilcox.append(p_val_w)
        geom_p_t.append(p_val_t)
        geom_pl_means.append(np.mean(pl_vals))
        geom_gm_means.append(np.mean(gm_vals))
        geom_cohen_d.append(d)
        
    geom_p_holm = holm_bonferroni(geom_p_wilcox)
    
    for idx, B in enumerate(budgets):
        pw = geom_p_wilcox[idx]
        ph = geom_p_holm[idx]
        pt = geom_p_t[idx]
        d = geom_cohen_d[idx]
        sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "n.s."))
        report_lines.append(f"{B:<15} {geom_pl_means[idx]:<12.4f} {geom_gm_means[idx]:<12.4f} {geom_diffs[idx]:<12.4f} {pw:<14.4f} {ph:<12.4f} {d:<10.2f} {sig}")
        
        table_rows.append({
            'experiment': 'noise_p0.1',
            'comparison': 'Geometric vs Plain',
            'shot_budget_B': B,
            'map_1': 'geometric',
            'map_2': 'plain',
            'mean_1': geom_gm_means[idx],
            'mean_2': geom_pl_means[idx],
            'diff': geom_diffs[idx],
            'p_value_wilcoxon_raw': pw,
            'p_value_wilcoxon_holm': ph,
            'p_value_paired_t_raw': pt,
            'cohens_d': d,
            'significant_holm_p05': ph < 0.05
        })
        
    report_lines.append("-" * 95 + "\n")
    
    # -------------------------------------------------------------
    # 2. Hypothesis Testing: Insertion-ZNE vs. Plain CDR
    # -------------------------------------------------------------
    report_lines.append("2. Hypothesis Testing: Insertion-ZNE vs. Plain CDR (at p_CNOT = 0.1)")
    report_lines.append("-" * 95)
    report_lines.append(f"{'Shot Budget B':<15} {'Plain Mean':<12} {'Ins Mean':<12} {'Diff (I-P)':<12} {'p (Wilcoxon)':<14} {'p (Holm)':<12} {'Cohen d':<10} {'Sig'}")
    report_lines.append("-" * 95)
    
    ins_diffs = []
    ins_p_wilcox = []
    ins_p_t = []
    ins_pl_means = []
    ins_in_means = []
    ins_cohen_d = []
    
    for B in budgets:
        pl_vals = [raw_p[s][B]['plain']['loss'] for s in seeds]
        in_vals = [raw_p[s][B]['insertion_zne']['loss'] for s in seeds]
        
        diff = np.mean(in_vals) - np.mean(pl_vals)
        t_stat, p_val_t = stats.ttest_rel(in_vals, pl_vals)
        try:
            w_stat, p_val_w = stats.wilcoxon(in_vals, pl_vals)
        except Exception:
            p_val_w = 1.0
            
        d = cohens_d(in_vals, pl_vals)
        
        ins_diffs.append(diff)
        ins_p_wilcox.append(p_val_w)
        ins_p_t.append(p_val_t)
        ins_pl_means.append(np.mean(pl_vals))
        ins_in_means.append(np.mean(in_vals))
        ins_cohen_d.append(d)
        
    ins_p_holm = holm_bonferroni(ins_p_wilcox)
    
    for idx, B in enumerate(budgets):
        pw = ins_p_wilcox[idx]
        ph = ins_p_holm[idx]
        pt = ins_p_t[idx]
        d = ins_cohen_d[idx]
        sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "n.s."))
        report_lines.append(f"{B:<15} {ins_pl_means[idx]:<12.4f} {ins_in_means[idx]:<12.4f} {ins_diffs[idx]:<12.4f} {pw:<14.4f} {ph:<12.4f} {d:<10.2f} {sig}")
        
        table_rows.append({
            'experiment': 'noise_p0.1',
            'comparison': 'Insertion-ZNE vs Plain',
            'shot_budget_B': B,
            'map_1': 'insertion_zne',
            'map_2': 'plain',
            'mean_1': ins_in_means[idx],
            'mean_2': ins_pl_means[idx],
            'diff': ins_diffs[idx],
            'p_value_wilcoxon_raw': pw,
            'p_value_wilcoxon_holm': ph,
            'p_value_paired_t_raw': pt,
            'cohens_d': d,
            'significant_holm_p05': ph < 0.05
        })
        
    report_lines.append("-" * 95 + "\n")
    
    # -------------------------------------------------------------
    # 3. 95% Confidence Intervals for all Maps (at p_CNOT = 0.1)
    # -------------------------------------------------------------
    report_lines.append("3. 95% Confidence Intervals for Target Circuit Loss (p_CNOT = 0.1)")
    report_lines.append("-" * 95)
    report_lines.append(f"{'Shot Budget B':<15} {'Plain 95% CI':<24} {'Geometric 95% CI':<24} {'Insertion 95% CI':<24}")
    report_lines.append("-" * 95)
    
    for B in budgets:
        pl_m, pl_l, pl_h, pl_ci = compute_ci([raw_p[s][B]['plain']['loss'] for s in seeds])
        gm_m, gm_l, gm_h, gm_ci = compute_ci([raw_p[s][B]['geometric']['loss'] for s in seeds])
        in_m, in_l, in_h, in_ci = compute_ci([raw_p[s][B]['insertion_zne']['loss'] for s in seeds])
        
        pl_str = f"[{pl_l:.4f}, {pl_h:.4f}]"
        gm_str = f"[{gm_l:.4f}, {gm_h:.4f}]"
        in_str = f"[{in_l:.4f}, {in_h:.4f}]"
        report_lines.append(f"{B:<15} {pl_str:<24} {gm_str:<24} {in_str:<24}")
    report_lines.append("-" * 95 + "\n")
    
    # -------------------------------------------------------------
    # 4. Statistical Test on Validation Selector Gap (One-Sample Wilcoxon & t-test)
    # -------------------------------------------------------------
    if selector_data is not None:
        report_lines.append("4. Hypothesis Testing: Validation Selector Gap H1: Gap < 0 (Validation Tax)")
        report_lines.append("-" * 95)
        report_lines.append(f"{'Map':<15} {'Shot Budget B':<15} {'Mean Gap':<12} {'95% CI':<24} {'p (Wilcoxon)':<14} {'p (t-test)':<12} {'Sig'}")
        report_lines.append("-" * 95)
        
        raw_sel = selector_data['raw']
        for m in maps:
            for B in [10000, 50000, 100000, 200000]:
                gaps = [raw_sel[s][B][m]['selector_gap'] for s in seeds]
                m_g, l_g, h_g, ci_g = compute_ci(gaps)
                
                # Wilcoxon test against 0
                try:
                    w_stat, p_w = stats.wilcoxon(gaps)
                    p_w_one = p_w / 2.0 if np.mean(gaps) < 0 else (1.0 - p_w / 2.0)
                except Exception:
                    p_w_one = 1.0
                    
                t_stat, p_two = stats.ttest_1samp(gaps, 0.0)
                p_one = p_two / 2.0 if t_stat < 0 else (1.0 - p_two / 2.0)
                
                sig = "***" if p_w_one < 0.001 else ("**" if p_w_one < 0.01 else ("*" if p_w_one < 0.05 else "n.s."))
                ci_str = f"[{l_g:.4f}, {h_g:.4f}]"
                report_lines.append(f"{m:<15} {B:<15} {m_g:<12.4f} {ci_str:<24} {p_w_one:<14.4f} {p_one:<12.4f} {sig}")
                
                table_rows.append({
                    'experiment': 'validation_selector',
                    'comparison': f'{m} Selector Gap vs 0',
                    'shot_budget_B': B,
                    'map_1': m,
                    'map_2': 'zero_gap',
                    'mean_1': m_g,
                    'mean_2': 0.0,
                    'diff': m_g,
                    'p_value_wilcoxon_raw': p_w_one,
                    'p_value_wilcoxon_holm': p_w_one,
                    'p_value_paired_t_raw': p_one,
                    'cohens_d': m_g / np.std(gaps, ddof=1) if np.std(gaps, ddof=1) > 0 else 0,
                    'significant_holm_p05': p_w_one < 0.05
                })
        report_lines.append("-" * 95 + "\n")
        
    # -------------------------------------------------------------
    # 5. Multi-Circuit Generalization Hypothesis Testing (5 Target Circuits)
    # -------------------------------------------------------------
    multi_file = resolve_path('multi_circuit_results.npy')
    if os.path.exists(multi_file):
        multi_data = np.load(multi_file, allow_pickle=True).item()
        circuits = multi_data.get('circuits', {})
        if len(circuits) >= 5:
            report_lines.append("5. Multi-Circuit Generalization Hypothesis Testing (5 Target Circuits)")
            report_lines.append("-" * 95)
            report_lines.append(f"{'Shot Budget B':<15} {'Plain Macro':<12} {'Geom Macro':<12} {'Diff (G-P)':<12} {'p (Wilcoxon)':<14} {'p (Holm)':<12} {'Cohen d':<10} {'Sig'}")
            report_lines.append("-" * 95)
            
            # For each budget, compute macro average per circuit across seeds (5 circuit observations)
            mc_budgets = multi_data.get('budgets', budgets)
            mc_diffs = []
            mc_p_wilcox = []
            mc_p_t = []
            mc_pl_means = []
            mc_gm_means = []
            mc_cohen_d = []
            
            for B in mc_budgets:
                pl_circuit_means = []
                gm_circuit_means = []
                for c_id in sorted(circuits.keys()):
                    c_res = circuits[c_id]
                    c_raw = c_res.get('raw_seeds', c_res.get('raw', {}))
                    pl_s = [c_raw[s][B]['plain']['loss'] for s in seeds if s in c_raw and B in c_raw[s]]
                    gm_s = [c_raw[s][B]['geometric']['loss'] for s in seeds if s in c_raw and B in c_raw[s]]
                    pl_circuit_means.append(np.mean(pl_s) if pl_s else 0.0)
                    gm_circuit_means.append(np.mean(gm_s) if gm_s else 0.0)
                    
                diff = np.mean(gm_circuit_means) - np.mean(pl_circuit_means)
                t_stat, p_val_t = stats.ttest_rel(gm_circuit_means, pl_circuit_means)
                try:
                    w_stat, p_val_w = stats.wilcoxon(gm_circuit_means, pl_circuit_means)
                except Exception:
                    p_val_w = 1.0
                d = cohens_d(gm_circuit_means, pl_circuit_means)
                
                mc_diffs.append(diff)
                mc_p_wilcox.append(p_val_w)
                mc_p_t.append(p_val_t)
                mc_pl_means.append(np.mean(pl_circuit_means))
                mc_gm_means.append(np.mean(gm_circuit_means))
                mc_cohen_d.append(d)
                
            mc_p_holm = holm_bonferroni(mc_p_wilcox)
            
            for idx, B in enumerate(mc_budgets):
                pw = mc_p_wilcox[idx]
                ph = mc_p_holm[idx]
                pt = mc_p_t[idx]
                d = mc_cohen_d[idx]
                sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "n.s."))
                report_lines.append(f"{B:<15} {mc_pl_means[idx]:<12.4f} {mc_gm_means[idx]:<12.4f} {mc_diffs[idx]:<12.4f} {pw:<14.4f} {ph:<12.4f} {d:<10.2f} {sig}")
                
                table_rows.append({
                    'experiment': 'multi_circuit_generalization',
                    'comparison': 'Geometric vs Plain Across 5 Circuits',
                    'shot_budget_B': B,
                    'map_1': 'geometric',
                    'map_2': 'plain',
                    'mean_1': mc_gm_means[idx],
                    'mean_2': mc_pl_means[idx],
                    'diff': mc_diffs[idx],
                    'p_value_wilcoxon_raw': pw,
                    'p_value_wilcoxon_holm': ph,
                    'p_value_paired_t_raw': pt,
                    'cohens_d': d,
                    'significant_holm_p05': ph < 0.05
                })
            report_lines.append("-" * 95 + "\n")
            
    report_text = "\n".join(report_lines)
    stats_dir = get_statistics_dir()
    txt_path = os.path.join(stats_dir, "stats_results.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Saved {txt_path} with Wilcoxon + Holm-Bonferroni tests")
    
    csv_path = os.path.join(stats_dir, "stats_table.csv")
    df = pd.DataFrame(table_rows)
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")
    
    print("\nStatistical Analysis Complete!")
    return df


if __name__ == "__main__":
    run_statistical_analysis()
