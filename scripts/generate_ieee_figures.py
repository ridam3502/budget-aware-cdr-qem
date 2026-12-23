#!/usr/bin/env python3
"""
Phase 3: Publication-Quality IEEE TQE Figure Generator
Generates 300-DPI PNG and vector PDF figures (02_novel_contribution/figures, paper/images, presentation/images) formatted for IEEE
double-column width (3.5 in single-column or 7.16 in full-width), with:
- Zero hardcoded internal "Figure X:" titles (LaTeX captions handle numbering)
- Corrected Figure 1(b) labels (K_plain = 1, K_folded = J; removed Plain CDR (K=2))
- Regenerated Phase 3 Confirmatory Mode I / Mode II / Summary figures (>=8 pt fonts)
- NEW Figure 3: Physical QPU Validation on ibm_marrakesh (Mode I & Mode II,
  Arm C & Arm D, 95% cluster-bootstrap CIs, dashed Unmitigated Raw Hardware RMSE)
- Fixed Crossover Budget B* (median + IQR strictly bounded >= 0, never negative)
- Fixed Multi-Circuit plot (excluding degenerate Circuit 2 with ideal=0.0, err=1e-18)
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE_DIR, "02_novel_contribution", "figures")
PAPER_IMG_DIR = os.path.join(BASE_DIR, "paper", "images")
PRESENTATION_IMG_DIR = os.path.join(BASE_DIR, "presentation", "images")

PAPER_FIGURES = [
    "basepaper_baseline_comparison", "figure_phase3_summary",
    "figure_plain_arms_m1_m2", "figure_m11_m3_extensions",
    "figure_qpu_marrakesh", "figure_qpu_extended", "figure_qpu_targeted_checks",
    "figure_B", "figure_G_n_scaling", "figure_H_qft",
]
PRESENTATION_FIGURES = [
    "figure_phase3_mode_i", "figure_phase3_mode_ii",
    "figure_plain_arms_m1_m2", "figure_m11_m3_extensions",
    "figure_qpu_marrakesh", "figure_qpu_extended_qft_100k",
    "figure_qpu_extended_scaling", "figure_H_qft",
]
RESULTS_SIM = os.path.join(BASE_DIR, "02_novel_contribution", "results")
RESULTS_QPU = os.path.join(BASE_DIR, "02_novel_contribution", "qpu", "results")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(PAPER_IMG_DIR, exist_ok=True)
os.makedirs(PRESENTATION_IMG_DIR, exist_ok=True)

# IEEE Transactions typography & sizing
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

COLORS = {
    "plain": "#1f77b4",
    "Plain_matched": "#1f77b4",
    "plain_matched_zne_cnot": "#1f77b4",
    "geometric": "#2ca02c",
    "zne_cnot": "#ff7f0e",
    "insertion_1d": "#d62728",
    "insertion_zne": "#d62728",
    "insertion_basepaper": "#d62728",
    "insertion_standalone": "#9467bd",
    "unmitigated": "#555555",
}

LABELS = {
    "plain": "Plain CDR",
    "Plain_matched": "Plain CDR (Matched Target)",
    "plain_matched_zne_cnot": "Plain CDR (Matched Target)",
    "geometric": "Repetition (Geom.) CDR",
    "zne_cnot": "ZNE-CNOT CDR",
    "insertion_1d": "1D Insertion CDR",
    "insertion_zne": "1D Insertion CDR",
    "insertion_basepaper": "1D Insertion CDR",
    "insertion_standalone": "Standalone Insertion CDR",
    "unmitigated": "Unmitigated Raw Hardware",
}

MARKERS = {
    "plain": "o",
    "Plain_matched": "v",
    "plain_matched_zne_cnot": "v",
    "geometric": "s",
    "zne_cnot": "^",
    "insertion_1d": "D",
    "insertion_zne": "D",
    "insertion_basepaper": "D",
    "insertion_standalone": "P",
}


def save_both(fig, stem: str, extra_artists=None, pad_inches: float = 0.05):
    png_path = os.path.join(IMG_DIR, f"{stem}.png")
    pdf_path = os.path.join(IMG_DIR, f"{stem}.pdf")
    save_kwargs = {"bbox_inches": "tight", "pad_inches": pad_inches}
    if extra_artists is not None:
        save_kwargs["bbox_extra_artists"] = extra_artists
    fig.savefig(png_path, dpi=300, **save_kwargs)
    fig.savefig(pdf_path, **save_kwargs)
    plt.close(fig)
    print(f"[SAVED] {stem}.png / .pdf")


def format_budget_ticks(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x/1000)}k" if x >= 1000 else str(int(x))))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


# =====================================================================
# FIGURE 1: Base-Paper Fixed-S=120 vs Equal-Budget Framework (Fixed)
# =====================================================================
def generate_figure1_baseline():
    bp_path = os.path.join(RESULTS_SIM, "exp07_basepaper_baseline", "basepaper_baseline_results.npy")
    crn_path = os.path.join(RESULTS_SIM, "exp07_basepaper_baseline", "basepaper_equal_budget_crn.npy")
    noise_path = os.path.join(RESULTS_SIM, "exp02_noise_levels", "noise_results.npy")
    if not (os.path.exists(bp_path) and (os.path.exists(crn_path) or os.path.exists(noise_path))):
        print("[SKIP] Missing baseline .npy files")
        return

    bp = np.load(bp_path, allow_pickle=True).item()
    if os.path.exists(crn_path):
        eq_data = np.load(crn_path, allow_pickle=True).item()
        budgets = eq_data["budgets"]
    else:
        noise = np.load(noise_path, allow_pickle=True).item()
        eq_data = noise["p_CNOT_results"][0.1]
        budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    J_vals = bp["J_values"]
    agg = bp["aggregated"]
    maps = ["plain", "geometric", "zne_cnot", "insertion_zne"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.30))

    for m in maps:
        ax1.errorbar(
            J_vals, agg[m]["mean"], yerr=agg[m]["std"],
            fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
            capsize=2.5, elinewidth=1.0, alpha=0.9,
        )
    ax1.set_xlabel(r"Folding / Expansion Degree $J$")
    ax1.set_ylabel("Mean Absolute Error (MAE)")
    ax1.set_title(r"(a) Fixed-$S$ Protocol ($S=120$, $K_{\mathrm{plain}}=1$, $K_{\mathrm{folded}}=J$)", fontsize=8.3)
    ax1.grid(True, linestyle="--", alpha=0.3)

    for m in maps:
        eq_m = [eq_data["mean"][B][m] for B in budgets]
        eq_s = [eq_data["std"][B][m] for B in budgets]
        ax2.errorbar(
            budgets, eq_m, yerr=[np.minimum(eq_m, eq_s), eq_s],
            fmt=f"{MARKERS[m]}-", color=COLORS[m],
            label=LABELS[m], capsize=2.5, elinewidth=1.0, alpha=0.9,
        )
    format_budget_ticks(ax2, [10000, 30000, 100000, 200000])
    ax2.set_xlabel(r"Equal Calibration Budget $B_m = S \cdot K_m(J) \cdot N$")
    ax2.set_ylabel("Mean Absolute Error (MAE)")
    ax2.set_title(r"(b) Equal-Budget CRN Protocol ($B_m \leq B$, $N=1000$)", fontsize=8.3)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    handles, labels = ax1.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.0, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.84], w_pad=1.8)
    save_both(fig, "basepaper_baseline_comparison", extra_artists=(leg,), pad_inches=0.10)


# =====================================================================
# FIGURE 2: Phase 3 Confirmatory Mode I & Mode II (IEEE Format)
# =====================================================================
def load_phase3_records():
    csv_path = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "phase3_summary_metrics.csv")
    records = []
    with open(csv_path, "r", newline="") as f:
        for r in csv.DictReader(f):
            records.append({
                "mode": r["mode"],
                "arm": r["arm"],
                "budget": int(r["budget"]),
                "method": r["method"],
                "rmse": float(r["rmse"]),
                "lo": float(r["rmse_ci_lower_95"]),
                "hi": float(r["rmse_ci_upper_95"]),
            })
    return records


def _get_p3_series(records, mode, arm, method):
    sub = sorted([r for r in records if r["mode"] == mode and r["arm"] == arm and r["method"] == method], key=lambda x: x["budget"])
    b = [r["budget"] for r in sub]
    y = [r["rmse"] for r in sub]
    yerr = [[r["rmse"] - r["lo"] for r in sub], [r["hi"] - r["rmse"] for r in sub]]
    return b, y, yerr


def _merge_legend_items(axes_list):
    seen = {}
    for ax in axes_list:
        hs, ls = ax.get_legend_handles_labels()
        for h, l in zip(hs, ls):
            if l not in seen:
                seen[l] = h
    return list(seen.values()), list(seen.keys())


def generate_figure2_phase3():
    records = load_phase3_records()
    ticks = [10000, 30000, 100000, 200000]

    # 1. Mode I (Arm C vs Arm D)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    for ax, arm, title in [
        (ax1, "arm_C_val_refit", "(a) Arm C: Val 80/20 with Full-Data Refit"),
        (ax2, "arm_D_cv_refit", "(b) Arm D: 5-Fold CV with Full-Data Refit"),
    ]:
        for m in ["plain", "geometric", "zne_cnot", "insertion_basepaper"]:
            b, y, yerr = _get_p3_series(records, "mode_i_inclusive", arm, m)
            ax.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.5, elinewidth=1.0)
        format_budget_ticks(ax, ticks)
        ax.set_xlabel(r"Total Shot Budget $B$ ($B_{\mathrm{total}} \leq B$)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.set_ylabel("Target RMSE (95% CI)")
    handles, labels = _merge_legend_items([ax1, ax2])
    fig.legend(handles, labels, loc="upper center", ncol=4, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.87], w_pad=1.5)
    save_both(fig, "figure_phase3_mode_i")

    # 2. Mode II (Arm C vs Arm D)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    for ax, arm, title in [
        (ax1, "arm_C_val_refit", "(a) Arm C: Val 80/20 Refit (Target Parity)"),
        (ax2, "arm_D_cv_refit", "(b) Arm D: 5-Fold CV Refit (Target Parity)"),
    ]:
        for m in ["geometric", "zne_cnot", "insertion_basepaper"]:
            b, y, yerr = _get_p3_series(records, "mode_ii_parity", arm, m)
            ax.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.5, elinewidth=1.0)
        b_pm, y_pm, yerr_pm = _get_p3_series(records, "mode_ii_parity", arm, "plain_matched_zne_cnot")
        ax.errorbar(b_pm, y_pm, yerr=yerr_pm, fmt="v--", color=COLORS["plain"], label="Plain CDR (Matched Target)", capsize=2.5, elinewidth=1.1)
        format_budget_ticks(ax, ticks)
        ax.set_xlabel(r"Calibration Budget $B$ ($B_{\mathrm{calib}} \leq B$)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.set_ylabel("Target RMSE (95% CI)")
    handles, labels = _merge_legend_items([ax1, ax2])
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.0, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.87], w_pad=1.5)
    save_both(fig, "figure_phase3_mode_ii")

    # 3. Summary (Arm C: Mode I vs Mode II)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.15), sharey=True)
    for m in ["plain", "geometric", "zne_cnot", "insertion_basepaper"]:
        b, y, yerr = _get_p3_series(records, "mode_i_inclusive", "arm_C_val_refit", m)
        ax1.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.5, elinewidth=1.0)
    format_budget_ticks(ax1, ticks)
    ax1.set_xlabel(r"Total Shot Budget $B$ ($B_{\mathrm{total}} \leq B$)")
    ax1.set_ylabel("Target RMSE (95% CI)")
    ax1.set_title("(a) Mode I: Strict Total-Shot Ceiling (Arm C)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)

    b_pm, y_pm, yerr_pm = _get_p3_series(records, "mode_ii_parity", "arm_C_val_refit", "plain_matched_zne_cnot")
    ax2.errorbar(b_pm, y_pm, yerr=yerr_pm, fmt="v--", color=COLORS["plain"], label="Plain CDR (Matched Target)", capsize=2.5, elinewidth=1.1)
    for m in ["geometric", "zne_cnot", "insertion_basepaper"]:
        b, y, yerr = _get_p3_series(records, "mode_ii_parity", "arm_C_val_refit", m)
        ax2.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.5, elinewidth=1.0)
    format_budget_ticks(ax2, ticks)
    ax2.set_xlabel(r"Calibration Budget $B$ ($B_{\mathrm{calib}} \leq B$)")
    ax2.set_title("(b) Mode II: Target-Shot Parity (Arm C)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    handles, labels = _merge_legend_items([ax1, ax2])
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.5, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.82], w_pad=1.5)
    save_both(fig, "figure_phase3_summary")


# =====================================================================
# FIGURE 3 (NEW): Physical QPU Validation on ibm_marrakesh
# =====================================================================
def generate_plain_arms_and_m3_extension_figures():
    records = load_phase3_records()
    ticks = [10000, 30000, 100000, 200000]

    # Figure: Plain CDR across Arms & ZNE Validation Tax (M1/M2/M8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95), sharey=True)
    arm_specs = [
        ("arm_A_fixed_J2", "Arm A (Fixed J=1)", "^:", "#7f8c8d"),
        ("arm_B_val_no_refit", "Arm B (No-Refit)", "s--", "#9b59b6"),
        ("arm_C_val_refit", "Arm C (80/20 Refit)", "o-", "#1f77b4"),
        ("arm_D_cv_refit", "Arm D (5-Fold CV)", "D-", "#2ca02c"),
        ("arm_F_loocv_refit", "Arm F (LOOCV)", "P-", "#e67e22"),
        ("arm_E_oracle", "Arm E (Oracle)", "*--", "#34495e"),
    ]
    for arm, lbl, fmt, col in arm_specs:
        b, y, yerr = _get_p3_series(records, "mode_i_inclusive", arm, "plain")
        ax1.errorbar(b, y, yerr=yerr, fmt=fmt, color=col, label=lbl, capsize=2.2, elinewidth=0.95)
    format_budget_ticks(ax1, ticks)
    ax1.set_xlabel(r"Total Shot Budget $B$ (Mode I)")
    ax1.set_ylabel("Target RMSE (95% CI)")
    ax1.set_title("(a) Monotone Plain CDR Across Selection Arms")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=6.4, framealpha=0.92, ncol=2)

    # Panel (b): ZNE-CNOT selection tax vs Plain (Arm C)
    b, y, yerr = _get_p3_series(records, "mode_i_inclusive", "arm_C_val_refit", "plain")
    ax2.errorbar(b, y, yerr=yerr, fmt="o-", color=COLORS["plain"], label="Plain CDR (Arm C)", capsize=2.2, elinewidth=1.1)
    zne_specs = [
        ("arm_A_fixed_J2", "ZNE Arm A (Fixed J=2)", "^--", "#16a085"),
        ("arm_C_val_refit", "ZNE Arm C (80/20 Refit)", "s-", "#e74c3c"),
        ("arm_F_loocv_refit", "ZNE Arm F (LOOCV)", "P-", "#d35400"),
        ("arm_E_oracle", "ZNE Arm E (Oracle)", "*:", "#2c3e50"),
    ]
    for arm, lbl, fmt, col in zne_specs:
        b, y, yerr = _get_p3_series(records, "mode_i_inclusive", arm, "zne_cnot")
        ax2.errorbar(b, y, yerr=yerr, fmt=fmt, color=col, label=lbl, capsize=2.2, elinewidth=0.95)
    format_budget_ticks(ax2, ticks)
    ax2.set_xlabel(r"Total Shot Budget $B$ (Mode I)")
    ax2.set_title("(b) ZNE-CNOT Validation Tax Delays Crossover")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=6.4, framealpha=0.92)

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "figure_plain_arms_m1_m2")

    # Figure: M11 & M3 Robustness Extensions (p=0.02, N-sweep, n=5, M3 B* Fit)
    p02_p = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "sim_p02_summary.csv")
    ns_p = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "sim_nsweep_summary.csv")
    n5_p = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "sim_n5_confirmatory.csv")
    m3_p = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "sim_m3_crossover_fit.json")
    if all(os.path.exists(p) for p in (p02_p, ns_p, n5_p, m3_p)):
        import json
        df_p02 = pd.read_csv(p02_p)
        df_ns = pd.read_csv(ns_p)
        df_n5 = pd.read_csv(n5_p)
        m3 = json.load(open(m3_p))

        fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.45))
        ax_p02, ax_ns, ax_n5, ax_m3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        for m, fmt, col, lbl in [
            ("plain", "o-", COLORS["plain"], "Plain (Mode I, Arm C)"),
            ("zne_cnot", "s-", COLORS["zne_cnot"], "ZNE-CNOT (Mode I, Arm C)"),
            ("insertion_basepaper", "^-", COLORS["insertion_basepaper"], "1D Insertion (Mode I, Arm C)"),
            ("geometric", "D-", COLORS["geometric"], "Geometric (Mode I, Arm C)"),
            ("plain_matched_zne_cnot", "v--", "#34495e", "Plain Matched (Mode II)"),
        ]:
            sub = df_p02[(df_p02["mode"] == ("mode_ii_parity" if m.startswith("plain_matched") else "mode_i_inclusive"))
                         & (df_p02["arm"] == "arm_C_val_refit") & (df_p02["method"] == m)].sort_values("budget")
            ax_p02.plot(sub["budget"], sub["rmse"], fmt, color=col, label=lbl, linewidth=1.2)
        format_budget_ticks(ax_p02, ticks)
        ax_p02.set_ylabel("Target RMSE")
        ax_p02.set_xlabel(r"Budget $B$")
        ax_p02.set_title(r"(a) Intermediate Noise ($p_{\mathrm{base}}=0.02, 1-F_e=0.030, n=3$)", fontsize=7.9)
        ax_p02.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_p02.legend(loc="upper right", fontsize=5.8, framealpha=0.92)

        for m, fmt, col, lbl in [
            ("plain", "o-", COLORS["plain"], "Plain (Arm C)"),
            ("zne_cnot", "s-", COLORS["zne_cnot"], "ZNE-CNOT (Arm C)"),
            ("insertion_basepaper", "^-", COLORS["insertion_basepaper"], "1D Insertion (Arm C)"),
        ]:
            sub = df_ns[(df_ns["budget"] == 100000) & (df_ns["arm"] == "arm_C_val_refit") & (df_ns["method"] == m)].sort_values("N")
            ax_ns.plot(sub["N"], sub["rmse"], fmt, color=col, label=lbl, linewidth=1.2)
        ax_ns.set_xscale("log")
        ax_ns.set_xticks([250, 500, 1000, 2000])
        ax_ns.set_xticklabels(["250", "500", "1000", "2000"])
        ax_ns.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax_ns.set_xlabel(r"Shots per Circuit $N$ ($B=100\mathrm{k}$)")
        ax_ns.set_ylabel("Target RMSE")
        ax_ns.set_title(r"(b) $N$ vs. $S$ Trade-Off ($B=100\mathrm{k}, J_{\max}=3$ Suite)", fontsize=8.1)
        ax_ns.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_ns.legend(loc="upper right", fontsize=6.0, framealpha=0.92)

        for p_pl, ls_suffix, p_lbl in [(0.075, "-", r"$p=0.10$"), (0.015, "--", r"$p=0.02$")]:
            for m, mk, col, m_lbl in [("plain", "o", COLORS["plain"], "Plain"), ("zne_cnot", "s", COLORS["zne_cnot"], "ZNE")]:
                sub = df_n5[(np.isclose(df_n5["p_pl"], p_pl)) & (df_n5["mode"] == "mode_i_inclusive")
                            & (df_n5["arm"] == "arm_C_val_refit") & (df_n5["method"] == m)].sort_values("budget")
                ax_n5.plot(sub["budget"], sub["rmse"], marker=mk, linestyle=ls_suffix, color=col, label=f"{m_lbl} ({p_lbl})", linewidth=1.15)
        format_budget_ticks(ax_n5, ticks)
        ax_n5.set_xlabel(r"Budget $B$ ($n=5$ Qubits)")
        ax_n5.set_ylabel("Target RMSE")
        ax_n5.set_title(r"(c) $n=5$ Primary Protocol ($20\times 20$, Mode I Arm C)", fontsize=8.1)
        ax_n5.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_n5.legend(loc="upper right", fontsize=5.8, framealpha=0.92, ncol=2)

        for m, col, lbl in [("plain", COLORS["plain"], "Plain ($J=1$)"), ("zne_cnot", COLORS["zne_cnot"], "ZNE ($J=2$)"), ("insertion_basepaper", COLORS["insertion_basepaper"], "Ins ($J=2$)")]:
            c_pts = m3["models"][m]["curve_N1000"]
            bs = [p["budget"] for p in c_pts]
            obs = [p["obs_rmse"] for p in c_pts]
            pred = [p["pred_rmse"] for p in c_pts]
            ax_m3.plot(bs, obs, "o", color=col, markersize=4.5, label=f"{lbl} Obs")
            ax_m3.plot(bs, pred, "-", color=col, linewidth=1.1, alpha=0.85)
        b_pred = m3["crossovers"]["zne_cnot"].get("B_star_predicted_2p", m3["crossovers"]["zne_cnot"].get("B_star_predicted_3p"))
        b_emp = m3["crossovers"]["zne_cnot"].get("B_star_empirical")
        b_lo = m3["crossovers"]["zne_cnot"].get("B_star_emp_ci_lo")
        b_hi = m3["crossovers"]["zne_cnot"].get("B_star_emp_ci_hi")
        if b_lo and b_hi:
            ax_m3.axvspan(b_lo, b_hi, color="#95a5a6", alpha=0.18, label=f"Emp 95% CI [{b_lo/1000:.1f}k, {b_hi/1000:.1f}k]")
        if b_pred and b_emp:
            ax_m3.axvline(b_pred, color="#2c3e50", linestyle=":", linewidth=1.1, label=f"Pred $B^*={b_pred/1000:.1f}$k (Emp {b_emp/1000:.1f}k)")
        format_budget_ticks(ax_m3, [20000, 50000, 100000, 200000, 400000])
        ax_m3.set_xlabel(r"Budget $B$ ($N=1000$, Fixed $J=2$)")
        ax_m3.set_ylabel("RMSE (Obs Points vs Fit)")
        ax_m3.set_title(r"(d) Eq. (9) Fit & $B^*$ ($S_{\mathrm{pool}}=400$ Suite)", fontsize=8.1)
        ax_m3.set_ylim(0.080, 0.222)
        ax_m3.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_m3.legend(loc="upper right", fontsize=5.2, framealpha=0.92)
        cx_p = os.path.join(RESULTS_SIM, "phase3_statistical_benchmark", "sim_crossover_extensions.json")
        if os.path.exists(cx_p):
            cx = json.load(open(cx_p))
            b_n3_02 = cx["n3_p015"]["zne_cnot"]["B_star_empirical"] / 1000.0
            b_n5_10 = cx["n5_p075"]["zne_cnot"]["B_star_empirical"] / 1000.0
            b_n5_02 = cx["n5_p015"]["zne_cnot"]["B_star_empirical"] / 1000.0
            ax_m3.text(
                0.03, 0.06,
                f"ZNE $B^*_{{\\mathrm{{emp}}}}$ ext.: $n=3$ ($p=0.02$): {b_n3_02:.1f}k\n$n=5$ ($p=0.10/0.02$): {b_n5_10:.1f}k / {b_n5_02:.1f}k",
                transform=ax_m3.transAxes, fontsize=5.4,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
            )

        fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.10, hspace=0.42, wspace=0.25)
        save_both(fig, "figure_m11_m3_extensions")


def generate_figure3_qpu_marrakesh():
    m1_path = os.path.join(RESULTS_QPU, "qpu_mode1_confirmatory_full.csv")
    m2_path = os.path.join(RESULTS_QPU, "qpu_mode2_confirmatory_full.csv")
    df1 = pd.read_csv(m1_path)
    df1 = df1[df1["Min_S_Rule"] == "S>=5"].copy()
    df2 = pd.read_csv(m2_path)
    if "Min_S_Rule" in df2.columns:
        df2 = df2[df2["Min_S_Rule"] == "S>=5"].copy()

    ticks = [10000, 20000, 30000]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.35), sharex=True, sharey=True)

    panels = [
        (axes[0, 0], df1, "Arm_C", ["plain", "zne_cnot", "geometric", "insertion_1d"], "(a) Mode I — Arm C (Val 80/20 Refit)"),
        (axes[0, 1], df1, "Arm_D", ["plain", "zne_cnot", "geometric", "insertion_1d"], "(b) Mode I — Arm D (5-Fold CV Refit)"),
        (axes[1, 0], df2, "Arm_C", ["Plain_matched", "zne_cnot", "geometric", "insertion_1d"], "(c) Mode II — Arm C (Target Parity)"),
        (axes[1, 1], df2, "Arm_D", ["Plain_matched", "zne_cnot", "geometric", "insertion_1d"], "(d) Mode II — Arm D (Target Parity)"),
    ]

    for ax, df_sub, arm_prefix, m_list, title in panels:
        # Unmitigated raw hardware RMSE baseline
        u_df = df_sub[df_sub["Feature_Map"] == "unmitigated"].sort_values("Budget_B")
        ax.plot(
            u_df["Budget_B"], u_df[f"{arm_prefix}_RMSE_val"],
            linestyle="--", color=COLORS["unmitigated"], linewidth=1.4,
            label="Unmitigated Raw Hardware",
        )

        for m in m_list:
            sub = df_sub[df_sub["Feature_Map"] == m].sort_values("Budget_B")
            b = sub["Budget_B"].values
            y = sub[f"{arm_prefix}_RMSE_val"].values
            lo = sub[f"{arm_prefix}_RMSE_lo"].values
            hi = sub[f"{arm_prefix}_RMSE_hi"].values
            yerr = [y - lo, hi - y]
            fmt = "v--" if m == "Plain_matched" else f"{MARKERS[m]}-"
            ax.errorbar(
                b, y, yerr=yerr, fmt=fmt, color=COLORS[m], label=LABELS[m],
                capsize=2.5, elinewidth=1.0, alpha=0.92,
            )

        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_ylim(0.02, 0.315)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x/1000)}k"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)

    axes[0, 0].set_ylabel("Hardware RMSE (95% CI)")
    axes[1, 0].set_ylabel("Hardware RMSE (95% CI)")
    axes[1, 0].set_xlabel(r"Nominal Shot Budget $B$")
    axes[1, 1].set_xlabel(r"Nominal Shot Budget $B$")

    handles, labels = _merge_legend_items([axes[0, 0], axes[1, 0]])
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.5, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.87], h_pad=1.0, w_pad=1.0)
    save_both(fig, "figure_qpu_marrakesh")


# =====================================================================
# FIGURE 4 (NEW): Extended Physical QPU Suites on ibm_marrakesh
# (Corrected 21-Gate QFT, n=4..8 Register Scaling, and B=100k High Budget)
# =====================================================================
def _plot_qpu_qft_panel(ax_qft, df_qft):
    qft_m1 = df_qft[df_qft["Mode"] == "Mode_I"].copy()
    qft_m2 = df_qft[df_qft["Mode"] == "Mode_II"].copy()
    u_qft = qft_m1[qft_m1["Feature_Map"] == "plain"].sort_values("Budget_B")
    ax_qft.plot(
        u_qft["Budget_B"], u_qft["Unmitigated_RMSE"],
        linestyle="--", color=COLORS["unmitigated"], linewidth=1.3,
        label="Unmitigated",
    )
    for m in ["plain", "zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]:
        sub = qft_m1[qft_m1["Feature_Map"] == m].sort_values("Budget_B")
        lbl_q = "Standalone Ins. CDR" if m == "insertion_standalone" else ("Repetition (Geom.)" if m == "geometric" else LABELS[m])
        ax_qft.plot(
            sub["Budget_B"], sub["Arm_C_RMSE"],
            marker=MARKERS[m], linestyle="-", color=COLORS[m],
            label=lbl_q, alpha=0.92,
        )
    sub_pm = qft_m2[qft_m2["Feature_Map"] == "Plain_matched"].sort_values("Budget_B")
    ax_qft.plot(
        sub_pm["Budget_B"], sub_pm["Arm_C_RMSE"],
        marker="v", linestyle=":", color=COLORS["Plain_matched"], linewidth=1.4,
        label="Plain Matched (Clipped)",
    )
    if "Arm_C_Unclipped_RMSE" in sub_pm.columns:
        ax_qft.plot(
            sub_pm["Budget_B"], sub_pm["Arm_C_Unclipped_RMSE"],
            marker="^", linestyle="--", color="#8e44ad", linewidth=1.2,
            label="Plain Matched (Unclipped)",
        )
    ax_qft.set_xscale("log")
    ax_qft.set_xticks([10000, 20000, 30000])
    ax_qft.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f"{int(x/1000)}k"))
    ax_qft.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_qft.set_title(r"(a) 21-Gate QFT (Arm C, $S\geq 5$ Stress)", fontsize=8.3)
    ax_qft.set_xlabel(r"Nominal Shot Budget $B$")
    ax_qft.set_ylabel("Hardware RMSE")
    ax_qft.set_ylim(-0.02, 0.92)
    ax_qft.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_qft.grid(True, which="both", linestyle="--", alpha=0.3)


def _plot_qpu_scaling_panel(ax_s, df_sc, mode_key, plain_key, p_title):
    nq_vals = [4, 5, 6, 8]
    sc_sub = df_sc[(df_sc["Mode"] == mode_key) & (df_sc["Budget_B"] == 30000)].copy()
    u_sc = sc_sub[sc_sub["Feature_Map"] == plain_key].sort_values("n_qubits")
    ax_s.plot(
        u_sc["n_qubits"], u_sc["Unmitigated_RMSE"],
        linestyle="--", color=COLORS["unmitigated"], linewidth=1.3,
        label="Unmitigated Hardware",
    )
    for m in [plain_key, "zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]:
        sub = sc_sub[sc_sub["Feature_Map"] == m].sort_values("n_qubits")
        fmt_ls = "--" if m == "Plain_matched" else "-"
        ax_s.plot(
            sub["n_qubits"], sub["Arm_C_RMSE"],
            marker=MARKERS[m], linestyle=fmt_ls, color=COLORS[m],
            label=LABELS[m], alpha=0.92,
        )
    ax_s.set_xticks(nq_vals)
    ax_s.set_xticklabels([str(n) for n in nq_vals])
    ax_s.set_title(p_title)
    ax_s.set_xlabel(r"Qubit Register Width $n$")
    ax_s.set_ylabel("Hardware RMSE")
    ax_s.set_ylim(0.01, 0.37)
    ax_s.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax_s.grid(True, linestyle="--", alpha=0.3)


def _plot_qpu_hb_panel(ax_hb, df_hb, title):
    hb_m1 = df_hb[df_hb["Mode"] == "Mode_I"].copy()
    hb_m2 = df_hb[df_hb["Mode"] == "Mode_II"].copy()
    m_order = ["plain", "zne_cnot", "geometric", "insertion_1d", "insertion_standalone"]
    short_names = ["Plain", "ZNE", "Geom", "Ins-1D", "Ins-SA"]
    x_pos = np.arange(len(m_order))
    has_eq4 = "Arm_E_Eq4_Oracle_RMSE" in hb_m1.columns
    w = 0.19 if has_eq4 else 0.24

    c_vals = [float(hb_m1[hb_m1["Feature_Map"] == m]["Arm_C_RMSE"].iloc[0]) for m in m_order]
    c_lo = [c_vals[i] - float(hb_m1[hb_m1["Feature_Map"] == m_order[i]]["Arm_C_RMSE_CI_Lo"].iloc[0]) for i in range(len(m_order))]
    c_hi = [float(hb_m1[hb_m1["Feature_Map"] == m_order[i]]["Arm_C_RMSE_CI_Hi"].iloc[0]) - c_vals[i] for i in range(len(m_order))]

    d_vals = [float(hb_m1[hb_m1["Feature_Map"] == m]["Arm_D_RMSE"].iloc[0]) for m in m_order]
    d_lo = [d_vals[i] - float(hb_m1[hb_m1["Feature_Map"] == m_order[i]]["Arm_D_RMSE_CI_Lo"].iloc[0]) for i in range(len(m_order))]
    d_hi = [float(hb_m1[hb_m1["Feature_Map"] == m_order[i]]["Arm_D_RMSE_CI_Hi"].iloc[0]) - d_vals[i] for i in range(len(m_order))]

    e_vals = [float(hb_m1[hb_m1["Feature_Map"] == m]["Arm_E_Oracle_RMSE"].iloc[0]) for m in m_order]
    unmit_hb = float(hb_m1["Unmitigated_RMSE"].iloc[0])
    pm_hb_c = float(hb_m2[hb_m2["Feature_Map"] == "Plain_matched"]["Arm_C_RMSE"].iloc[0])

    if has_eq4:
        eq4_vals = [float(hb_m1[hb_m1["Feature_Map"] == m]["Arm_E_Eq4_Oracle_RMSE"].iloc[0]) for m in m_order]
        ax_hb.bar(x_pos - 1.5 * w, c_vals, width=w, yerr=[c_lo, c_hi], capsize=1.8, color="#1f77b4", alpha=0.85, label="Arm C (80/20)")
        ax_hb.bar(x_pos - 0.5 * w, d_vals, width=w, yerr=[d_lo, d_hi], capsize=1.8, color="#ff7f0e", alpha=0.85, label="Arm D (5-Fold CV)")
        ax_hb.bar(x_pos + 0.5 * w, eq4_vals, width=w, color="#17becf", alpha=0.85, label="Arm E (Equal-Grid)")
        ax_hb.bar(x_pos + 1.5 * w, e_vals, width=w, color="#2ca02c", alpha=0.85, label="Arm E (Full Grid)")
    else:
        ax_hb.bar(x_pos - w, c_vals, width=w, yerr=[c_lo, c_hi], capsize=2.0, color="#1f77b4", alpha=0.85, label="Arm C (80/20 Refit)")
        ax_hb.bar(x_pos, d_vals, width=w, yerr=[d_lo, d_hi], capsize=2.0, color="#ff7f0e", alpha=0.85, label="Arm D (5-Fold CV)")
        ax_hb.bar(x_pos + w, e_vals, width=w, color="#2ca02c", alpha=0.85, label="Arm E (Oracle)")
    ax_hb.axhline(unmit_hb, linestyle="--", color=COLORS["unmitigated"], linewidth=1.2, label=f"Unmitigated ({unmit_hb:.4f})")
    ax_hb.axhline(pm_hb_c, linestyle=":", color="#1f77b4", linewidth=1.3, label=f"Plain Mode II ({pm_hb_c:.4f})")

    ax_hb.set_xticks(x_pos)
    ax_hb.set_xticklabels(short_names)
    ax_hb.set_ylim(0.0, 0.295)
    ax_hb.set_title(title, fontsize=8.2)
    ax_hb.set_xlabel("Feature Map")
    ax_hb.set_ylabel("Hardware RMSE (95% CI)")
    ax_hb.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_hb.legend(loc="upper right", ncol=2, fontsize=5.3, framealpha=0.92)


def generate_figure4_qpu_extended():
    qft_p = os.path.join(RESULTS_QPU, "qpu_qft_benchmark_verified.csv")
    sc_p = os.path.join(RESULTS_QPU, "qpu_scaling_n4_to_8.csv")
    hb_p = os.path.join(RESULTS_QPU, "qpu_high_budget_100k.csv")
    if not (os.path.exists(qft_p) and os.path.exists(sc_p) and os.path.exists(hb_p)):
        print("[SKIP] Extended QPU CSVs not all present")
        return

    df_qft = pd.read_csv(qft_p)
    if "Min_S_Rule" in df_qft.columns:
        df_qft = df_qft[df_qft["Min_S_Rule"] == "S>=5"].copy()
    df_sc = pd.read_csv(sc_p)
    if "Min_S_Rule" in df_sc.columns:
        df_sc = df_sc[df_sc["Min_S_Rule"] == "S>=5"].copy()
    df_hb = pd.read_csv(hb_p)

    # 1. Combined 2x2 IEEE paper figure
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.45))
    ax_qft, ax_sc1, ax_sc2, ax_hb = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    _plot_qpu_qft_panel(ax_qft, df_qft)
    ax_qft.legend(loc="upper right", ncol=2, fontsize=5.8, framealpha=0.92)
    _plot_qpu_scaling_panel(ax_sc1, df_sc, "Mode_I", "plain", r"(b) Scaling $n\in\{4,5,6,8\}$ (Mode I, $B=30\mathrm{k}$)")
    ax_sc1.legend(loc="upper left", ncol=2, fontsize=5.8, framealpha=0.92)
    _plot_qpu_scaling_panel(ax_sc2, df_sc, "Mode_II", "Plain_matched", r"(c) Scaling $n\in\{4,5,6,8\}$ (Mode II, $B=30\mathrm{k}$)")
    ax_sc2.legend(loc="upper left", ncol=2, fontsize=5.8, framealpha=0.92)
    _plot_qpu_hb_panel(ax_hb, df_hb, r"(d) High Budget ($B=100\mathrm{k}$, Mode I Oracles)")

    fig.subplots_adjust(left=0.08, right=0.975, top=0.92, bottom=0.10, hspace=0.44, wspace=0.26)
    save_both(fig, "figure_qpu_extended", pad_inches=0.06)

    # 2. Dedicated 1x2 Slide Figure (a): QFT + High Budget B=100k
    fig_q, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0))
    _plot_qpu_qft_panel(ax1, df_qft)
    ax1.legend(loc="upper right", ncol=2, fontsize=5.8, framealpha=0.92)
    _plot_qpu_hb_panel(ax2, df_hb, r"(b) High Budget ($B=100\mathrm{k}$, Mode I Tax vs. Oracle)")
    fig_q.tight_layout(w_pad=1.5)
    save_both(fig_q, "figure_qpu_extended_qft_100k")

    # 3. Dedicated 1x2 Slide Figure (b): Scaling Mode I + Mode II (shared top legend)
    fig_s, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    _plot_qpu_scaling_panel(ax1, df_sc, "Mode_I", "plain", r"(a) Scaling $n\in\{4,5,6,8\}$ (Mode I, $B=30\mathrm{k}$)")
    _plot_qpu_scaling_panel(ax2, df_sc, "Mode_II", "Plain_matched", r"(b) Scaling $n\in\{4,5,6,8\}$ (Mode II, $B=30\mathrm{k}$)")
    ax2.set_ylabel("")
    ax1.set_ylim(0.01, 0.29)
    ax1.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25])
    handles, labels = _merge_legend_items([ax1, ax2])
    fig_s.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.0, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
    fig_s.tight_layout(rect=[0, 0, 1, 0.82], w_pad=1.3)
    save_both(fig_s, "figure_qpu_extended_scaling")


def generate_figure_qpu_targeted_checks():
    qi_p = os.path.join(RESULTS_QPU, "qpu_qft_interior_verified.csv")
    sm_p = os.path.join(RESULTS_QPU, "qpu_solo_vs_mux.csv")
    n15_p = os.path.join(RESULTS_QPU, "qpu_confirmatory_n15_summary.csv")
    qb_p = os.path.join(RESULTS_QPU, "qpu_qft_benchmark_verified.csv")
    if not all(os.path.exists(p) for p in (qi_p, sm_p, n15_p, qb_p)):
        return

    qi = pd.read_csv(qi_p)
    qb = pd.read_csv(qb_p)
    sm = pd.read_csv(sm_p)
    n15 = pd.read_csv(n15_p)
    for df_tmp in (qi, qb, sm, n15):
        pass
    if "Min_S_Rule" in qi.columns:
        qi = qi[qi["Min_S_Rule"] == "DoF_Strict"].copy()
    if "Min_S_Rule" in qb.columns:
        qb = qb[qb["Min_S_Rule"] == "DoF_Strict"].copy()
    if "Min_S_Rule" in sm.columns:
        sm = sm[sm["Min_S_Rule"] == "DoF_Strict"].copy()
    if "Min_S_Rule" in n15.columns:
        n15 = n15[n15["Min_S_Rule"] == "DoF_Strict"].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.55))

    # (a) Boundary QFT (+1.0) vs Interior QFT+RY(0.95) at B=30k
    cats = ["Plain\n(Mode I)", "Ins-1D\n(Mode I)", "Ins-SA\n(Mode I)", "Plain\n(Mode II)"]
    qb_m1 = qb[(qb["Mode"] == "Mode_I") & (qb["Budget_B"] == 30000)]
    qb_m2 = qb[(qb["Mode"] == "Mode_II") & (qb["Budget_B"] == 30000)]
    qi_m1 = qi[(qi["Mode"] == "Mode_I") & (qi["Budget_B"] == 30000)]
    qi_m2 = qi[(qi["Mode"] == "Mode_II") & (qi["Budget_B"] == 30000)]

    b_unclip = [
        float(qb_m1[qb_m1["Feature_Map"] == "plain"]["Arm_C_Unclipped_RMSE"].iloc[0]),
        float(qb_m1[qb_m1["Feature_Map"] == "insertion_1d"]["Arm_C_Unclipped_RMSE"].iloc[0]),
        float(qb_m1[qb_m1["Feature_Map"] == "insertion_standalone"]["Arm_C_Unclipped_RMSE"].iloc[0]),
        float(qb_m2[qb_m2["Feature_Map"] == "Plain_matched"]["Arm_C_Unclipped_RMSE"].iloc[0]),
    ]
    i_vals = [
        float(qi_m1[qi_m1["Feature_Map"] == "plain"]["Arm_C_RMSE"].iloc[0]),
        float(qi_m1[qi_m1["Feature_Map"] == "insertion_1d"]["Arm_C_RMSE"].iloc[0]),
        float(qi_m1[qi_m1["Feature_Map"] == "insertion_standalone"]["Arm_C_RMSE"].iloc[0]),
        float(qi_m2[qi_m2["Feature_Map"] == "Plain_matched"]["Arm_C_RMSE"].iloc[0]),
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, b_unclip, w, color="#95a5a6", label="Boundary QFT (Unclip)")
    ax1.bar(x + w / 2, i_vals, w, color="#1f77b4", label="Interior QFT (0% Clip)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.0)
    ax1.set_ylim(0.0, 0.235)
    ax1.set_ylabel("Hardware RMSE (30k)")
    ax1.set_title("(a) Interior vs. Boundary QFT")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=5.4, framealpha=0.92)

    # (b) Solo vs Mux12 on depth-30 seed=500 (B=30k Mode I)
    sm_m1 = sm[(sm["Mode"] == "Mode_I") & (sm["Budget_B"] == 30000)]
    sm_cats = ["Unmit.", "Plain", "ZNE", "Geom", "Ins-1D"]
    keys = ["unmitigated", "plain", "zne_cnot", "geometric", "insertion_1d"]
    solo_v = [float(sm_m1[sm_m1["Placement"] == "solo"]["Unmitigated_RMSE"].iloc[0])] + [
        float(sm_m1[(sm_m1["Placement"] == "solo") & (sm_m1["Feature_Map"] == k)]["Arm_C_RMSE"].iloc[0]) for k in keys[1:]
    ]
    mux_v = [float(sm_m1[sm_m1["Placement"] == "mux12"]["Unmitigated_RMSE"].iloc[0])] + [
        float(sm_m1[(sm_m1["Placement"] == "mux12") & (sm_m1["Feature_Map"] == k)]["Arm_C_RMSE"].iloc[0]) for k in keys[1:]
    ]
    x2 = np.arange(len(sm_cats))
    ax2.bar(x2 - w / 2, solo_v, w, color="#2ca02c", label="Solo (3 Qubits)")
    ax2.bar(x2 + w / 2, mux_v, w, color="#e67e22", label="12-Way Mux (36 Qubits)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sm_cats, fontsize=6.0)
    ax2.set_ylim(0.0, 0.165)
    ax2.set_ylabel("Hardware RMSE (30k)")
    ax2.set_title("(b) Solo vs. 12-Way Mux (Seed 500)", fontsize=8.2)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=5.4, framealpha=0.92)

    # (c) Combined N=15 Mode I Confirmatory (Arm C, circuit-level 95% CIs)
    n15_m1 = n15[n15["Mode"] == "Mode_I"]
    u_sub = n15_m1[n15_m1["Feature_Map"] == "unmitigated"].sort_values("Budget_B")
    ax3.plot(u_sub["Budget_B"], u_sub["Arm_C_RMSE"], "--", color=COLORS["unmitigated"], linewidth=1.2, label="Unmitigated")
    for m, lbl in [("plain", "Plain"), ("zne_cnot", "ZNE"), ("geometric", "Geom"), ("insertion_1d", "Ins-1D")]:
        sub = n15_m1[n15_m1["Feature_Map"] == m].sort_values("Budget_B")
        y = sub["Arm_C_RMSE"].values
        yerr = [y - sub["Arm_C_RMSE_lo"].values, sub["Arm_C_RMSE_hi"].values - y]
        ax3.errorbar(sub["Budget_B"], y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=lbl, capsize=2.0, elinewidth=0.9, markersize=3.5)
    ax3.set_xscale("log")
    ax3.set_xticks([10000, 20000, 30000])
    ax3.xaxis.set_major_formatter(ticker.FuncFormatter(lambda xv, pos: f"{int(xv/1000)}k"))
    ax3.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax3.set_xlabel(r"Budget $B$ ($N=15$ Circuits)")
    ax3.set_ylabel("Circuit RMSE (95% CI)")
    ax3.set_title(r"(c) $N=15$ Mode I (8/12-Way Mux)", fontsize=7.8)
    ax3.grid(True, which="both", linestyle="--", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=5.4, framealpha=0.92, ncol=2)

    fig.tight_layout(rect=[0.01, 0, 0.975, 1], w_pad=1.25)
    save_both(fig, "figure_qpu_targeted_checks", pad_inches=0.10)


# =====================================================================
# EXPLORATORY / APPENDIX FIGURES (Clean IEEE Styling, No Broken Plots)
# =====================================================================
def generate_exploratory_figures():
    noise_path = os.path.join(RESULTS_SIM, "exp02_noise_levels", "noise_results.npy")
    type_path = os.path.join(RESULTS_SIM, "exp03_noise_types", "type_results.npy")
    cross_path = os.path.join(RESULTS_SIM, "exp06_crossover_analysis", "crossover_results.npy")
    sel_path = os.path.join(RESULTS_SIM, "exp04_validation_selector", "selector_results.npy")
    split_path = os.path.join(RESULTS_SIM, "exp05_split_sensitivity", "validation_split_sensitivity.npy")
    scale_path = os.path.join(RESULTS_SIM, "exp09_system_scaling", "n_scaling_results.npy")
    qft_path = os.path.join(RESULTS_SIM, "exp10_qft_benchmark", "qft_results.npy")
    multi_path = os.path.join(RESULTS_SIM, "exp08_multi_circuit", "multi_circuit_results.npy")

    maps = ["plain", "geometric", "zne_cnot", "insertion_zne"]
    ticks = [10000, 30000, 100000, 200000]

    # Figure B: Noise Levels & Amplitude Damping (no "Figure B:" title)
    if os.path.exists(noise_path):
        noise = np.load(noise_path, allow_pickle=True).item()
        type_data = np.load(type_path, allow_pickle=True).item() if os.path.exists(type_path) else None
        budgets = noise["budgets"]
        p_lvls = noise["noise_levels"]

        fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.65), sharex=True)
        panels = [
            (axes[0, 0], noise["p_CNOT_results"][p_lvls[0]], f"(a) Low Noise ($p_{{\\mathrm{{base}}}}={p_lvls[0]}$)"),
            (axes[0, 1], noise["p_CNOT_results"][p_lvls[1]], f"(b) Moderate Noise ($p_{{\\mathrm{{base}}}}={p_lvls[1]}$)"),
            (axes[1, 0], noise["p_CNOT_results"][p_lvls[2] if len(p_lvls) > 2 else p_lvls[-1]], f"(c) Standard Noise ($p_{{\\mathrm{{base}}}}={p_lvls[2] if len(p_lvls) > 2 else p_lvls[-1]}$)"),
        ]
        for ax, res, title in panels:
            for m in maps:
                means = np.array([res["mean"][B][m] for B in budgets])
                stds = np.array([res["std"][B][m] for B in budgets])
                ax.errorbar(budgets, means, yerr=[np.minimum(means, stds), stds],
                            fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.2, elinewidth=0.9)
            format_budget_ticks(ax, ticks)
            ax.set_xlim(7500, 265000)
            ax.set_title(title)
            ax.grid(True, which="both", linestyle="--", alpha=0.3)

        ax3 = axes[1, 1]
        if type_data and 2 in type_data.get("type_results", {}):
            res_t2 = type_data["type_results"][2]
            for m in maps:
                means = np.array([res_t2["mean"][B][m] for B in budgets])
                stds = np.array([res_t2["std"][B][m] for B in budgets])
                ax3.errorbar(budgets, means, yerr=[np.minimum(means, stds), stds],
                             fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.2, elinewidth=0.9)
            ax3.set_title(r"(d) Amplitude Damping ($p_{\mathrm{base}}=0.1$)")
            format_budget_ticks(ax3, ticks)
            ax3.set_xlim(7500, 265000)
            ax3.grid(True, which="both", linestyle="--", alpha=0.3)

        axes[0, 0].set_ylabel("Target Error (MAE)")
        axes[1, 0].set_ylabel("Target Error (MAE)")
        axes[1, 0].set_xlabel(r"Calibration Shot Budget $B$")
        axes[1, 1].set_xlabel(r"Calibration Shot Budget $B$")
        handles, labels = _merge_legend_items([axes[0, 0]])
        leg = fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
        fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.9, w_pad=1.3)
        save_both(fig, "figure_B", extra_artists=(leg,), pad_inches=0.06)

    # Figure C: Crossover Budget B* — MEDIAN + IQR STRICTLY BOUNDED >= 0
    if os.path.exists(cross_path):
        cdata = np.load(cross_path, allow_pickle=True).item()
        nl = cdata.get("noise_levels", {})
        nt = cdata.get("noise_types", {})
        p_vals = sorted(nl.keys())
        medians = [float(np.median(nl[p]["seeds"])) for p in p_vals]
        q25 = [max(0.0, float(np.percentile(nl[p]["seeds"], 25))) for p in p_vals]
        q75 = [float(np.percentile(nl[p]["seeds"], 75)) for p in p_vals]
        yerr = [[m - lo for m, lo in zip(medians, q25)], [hi - m for m, hi in zip(medians, q75)]]

        fig, axes = plt.subplots(1, 2 if nt else 1, figsize=(7.16 if nt else 3.5, 2.7))
        ax1 = axes[0] if nt else axes
        ax1.errorbar(p_vals, medians, yerr=yerr, fmt="o-", color="#1f77b4", capsize=3, elinewidth=1.1)
        ax1.set_xscale("log")
        ax1.set_ylim(bottom=0)
        ax1.set_xlabel(r"Noise Rate Parameter $p_{\mathrm{base}}$")
        ax1.set_ylabel(r"Crossover Budget $B^*$ (Shots, Median & IQR)")
        ax1.set_title(r"(a) Crossover $B^*$ vs. Gate Error Rate")
        ax1.grid(True, linestyle="--", alpha=0.3)

        if nt:
            ax2 = axes[1]
            t_keys = sorted(nt.keys())
            lbls = [
                nt[k]["label"]
                .replace("1-qubit ", "")
                .replace("n-qubit ", "n-qubit\n")
                .replace("Amplitude Damping", "Amplitude\nDamping")
                .replace("Phase Damping", "Phase\nDamping")
                for k in t_keys
            ]
            t_med = [float(np.median(nt[k]["seeds"])) for k in t_keys]
            t_q25 = [max(0.0, float(np.percentile(nt[k]["seeds"], 25))) for k in t_keys]
            t_q75 = [float(np.percentile(nt[k]["seeds"], 75)) for k in t_keys]
            t_yerr = [[m - lo for m, lo in zip(t_med, t_q25)], [hi - m for m, hi in zip(t_med, t_q75)]]
            ax2.bar(lbls, t_med, yerr=t_yerr, color="#2ca02c", alpha=0.82, edgecolor="black", linewidth=0.6, capsize=3, width=0.52)
            ax2.set_ylim(bottom=0)
            ax2.set_xlabel("Decoherence Channel")
            ax2.set_ylabel(r"Crossover Budget $B^*$ (Shots)")
            ax2.set_title(r"(b) Crossover $B^*$ by Noise Channel")
            ax2.grid(True, axis="y", linestyle="--", alpha=0.3)

        fig.tight_layout(w_pad=1.5)
        save_both(fig, "figure_C")

    # Figure D: Selector Gap (no "Figure D:" title)
    if os.path.exists(sel_path):
        sdata = np.load(sel_path, allow_pickle=True).item()
        agg = sdata["aggregated"]
        budgets = agg["budgets"]
        fig, ax = plt.subplots(figsize=(3.5, 2.65))
        for m in agg["map_names"]:
            ax.errorbar(budgets, agg["metrics"][m]["gap_mean"], yerr=agg["metrics"][m]["gap_std"],
                        fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.2, elinewidth=0.9)
        ax.axhline(0, color="black", linestyle=":", linewidth=1.1, label="Zero Gap (Oracle)")
        format_budget_ticks(ax, ticks)
        ax.set_xlabel(r"Calibration Budget $B$ (Shots)")
        ax.set_ylabel(r"Validation Disparity $\Delta_{\mathrm{val}}$")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.0, framealpha=0.92)
        fig.tight_layout()
        save_both(fig, "figure_D")

    # Figure F: Split Sensitivity (no "Figure F:" title)
    if os.path.exists(split_path):
        sp = np.load(split_path, allow_pickle=True).item()
        agg = sp["aggregated"]
        ratios = sp["ratios"]
        split_labels = {0.70: "70/30 Split", 0.80: "80/20 Split", 0.90: "90/10 Split"}
        r_colors = {0.70: "#9b59b6", 0.80: "#1f77b4", 0.90: "#e67e22"}
        r_markers = {0.70: "^", 0.80: "o", 0.90: "s"}
        budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
        for idx, (m, panel_t) in enumerate([("plain", "(a) Plain CDR"), ("geometric", "(b) Geometric CDR")]):
            ax = axes[idx]
            for r in ratios:
                ax.errorbar(budgets, agg[r][m]["gap_mean"], yerr=agg[r][m]["gap_std"],
                            fmt=f"{r_markers[r]}-", color=r_colors[r], label=split_labels[r], capsize=2.2, elinewidth=0.9)
            ax.axhline(0, color="black", linestyle=":", linewidth=1.0)
            format_budget_ticks(ax, ticks)
            ax.set_xlabel(r"Calibration Budget $B$ (Shots)")
            ax.set_title(panel_t)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="lower right", fontsize=7.2)
        axes[0].set_ylabel(r"Validation Disparity $\Delta_{\mathrm{val}}$")
        fig.tight_layout(w_pad=1.4)
        save_both(fig, "figure_F_split_sensitivity")

    # Figure G: System Size Scaling n=3,4,5 (no "Figure G:" title)
    if os.path.exists(scale_path):
        sc = np.load(scale_path, allow_pickle=True).item()
        results = sc["results"]
        budgets = sc["budgets"]
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.05), sharey=True)
        for idx, n_q in enumerate([3, 4, 5]):
            ax = axes[idx]
            res = results[n_q]
            for m in maps:
                means = np.array([res["mean"][B][m] for B in budgets])
                stds = np.array([res["std"][B][m] for B in budgets])
                ax.errorbar(budgets, means, yerr=[np.minimum(means, stds), stds],
                            fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.2, elinewidth=0.9)
            format_budget_ticks(ax, [10000, 50000, 100000])
            ax.set_xlim(7500, 130000)
            ax.set_xlabel(r"Budget $B$")
            ax.set_title(f"({chr(97+idx)}) $n={n_q}$ Qubits")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            if idx == 0:
                ax.set_ylabel("Mean Absolute Error")
        handles, labels = _merge_legend_items([axes[0]])
        leg = fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5, framealpha=0.92, bbox_to_anchor=(0.5, 0.995))
        fig.tight_layout(rect=[0, 0, 1, 0.83], w_pad=1.0)
        save_both(fig, "figure_G_n_scaling", extra_artists=(leg,), pad_inches=0.06)

    # Figure H: QFT Benchmark (no "Figure H:" title)
    if os.path.exists(qft_path):
        qft = np.load(qft_path, allow_pickle=True).item()
        budgets = qft["budgets"]
        fig, ax = plt.subplots(figsize=(3.5, 2.55))
        for m in maps:
            means = np.array([qft["mean"][B][m] for B in budgets])
            stds = np.array([qft["std"][B][m] for B in budgets])
            ax.errorbar(budgets, means, yerr=[np.minimum(means, stds), stds],
                        fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.2, elinewidth=0.9)
        if qft.get("unmitigated_error") is not None:
            ax.axhline(qft["unmitigated_error"], color="#555555", linestyle="--", linewidth=1.2,
                       label=f"Unmitigated ({qft['unmitigated_error']:.3f})")
        format_budget_ticks(ax, ticks)
        ax.set_xlim(7500, 265000)
        ax.set_ylim(-0.02, None)
        ax.set_xlabel(r"Calibration Budget $B$ (Shots)")
        ax.set_ylabel("Target Error (MAE)")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=6.8, framealpha=0.92)
        fig.tight_layout()
        save_both(fig, "figure_H_qft")

    # Figure E: Multi-Circuit excluding degenerate Circuit 2 (ideal=0.0, err~1e-18)
    if os.path.exists(multi_path):
        mc = np.load(multi_path, allow_pickle=True).item()
        budgets = mc["budgets"]
        valid_ids = [cid for cid in sorted(mc["circuits"].keys()) if abs(mc["circuits"][cid]["ideal_value"]) > 1e-4]
        fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.3), sharex=True)
        axes_flat = axes.flatten()
        for idx, cid in enumerate(valid_ids[:4]):
            ax = axes_flat[idx]
            cres = mc["circuits"][cid]
            for m in maps:
                ax.errorbar(budgets, [cres["mean"][B][m] for B in budgets], yerr=[cres["std"][B][m] for B in budgets],
                            fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.0, elinewidth=0.9)
            format_budget_ticks(ax, ticks)
            ax.set_title(f"({chr(97+idx)}) {cres['name']}")
            ax.grid(True, linestyle="--", alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=6.5, loc="upper right")
        # Macro average over valid non-trivial circuits
        ax_m = axes_flat[4]
        for m in maps:
            m_vals = [float(np.mean([mc["circuits"][c]["mean"][B][m] for c in valid_ids])) for B in budgets]
            m_stds = [float(np.std([mc["circuits"][c]["mean"][B][m] for c in valid_ids])) for B in budgets]
            ax_m.errorbar(budgets, m_vals, yerr=m_stds, fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m], capsize=2.0, elinewidth=0.9)
        format_budget_ticks(ax_m, ticks)
        ax_m.set_title("(e) Macro-Average (Non-Trivial Circuits)")
        ax_m.grid(True, linestyle="--", alpha=0.3)
        axes_flat[5].axis("off")
        axes_flat[0].set_ylabel("Mean Absolute Error")
        axes_flat[3].set_ylabel("Mean Absolute Error")
        axes_flat[3].set_xlabel(r"Budget $B$")
        axes_flat[4].set_xlabel(r"Budget $B$")
        fig.tight_layout(h_pad=1.1, w_pad=1.0)
        save_both(fig, "figure_E_multi_circuit")


def main():
    generate_figure1_baseline()
    generate_figure2_phase3()
    generate_plain_arms_and_m3_extension_figures()
    generate_figure3_qpu_marrakesh()
    generate_figure4_qpu_extended()
    generate_figure_qpu_targeted_checks()
    generate_exploratory_figures()
    import shutil
    for stem in PAPER_FIGURES:
        for ext in ("pdf", "png"):
            src = os.path.join(IMG_DIR, f"{stem}.{ext}")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(PAPER_IMG_DIR, f"{stem}.{ext}"))
    for stem in PRESENTATION_FIGURES:
        for ext in ("pdf", "png"):
            src = os.path.join(IMG_DIR, f"{stem}.{ext}")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(PRESENTATION_IMG_DIR, f"{stem}.{ext}"))
    print("[DONE] All IEEE TQE figures regenerated in 02_novel_contribution/figures, paper/images, presentation/images")


if __name__ == "__main__":
    main()
