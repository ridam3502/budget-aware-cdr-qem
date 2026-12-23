#!/usr/bin/env python3
"""
Fast 8x8-Matrix M3 Supplement (Offline / Classical Simulator Only — Zero QPU Calls):
Combined Partial ZNE-CNOT + Midpoint R_X(pi/8) Insertion Feature Map Ablation
(30 depth-30 n=3 circuits x 30 seeds, p_PL = 0.075, uniform sampler, CRN with
 sim_standalone_insertion_ablation.csv).

Uses direct 8x8 matrix multiplication from run_standalone_insertion_ablation.py
(verified < 1e-13 vs. PennyLane default.mixed) for ~5x speedup on n=3 qubits.

Output:
  02_novel_contribution/results/sim_combined_insertion_zne_ablation.csv
"""

import multiprocessing as mp
import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath("01_base_paper/scripts"))
sys.path.append(os.path.abspath("02_novel_contribution/experiments"))

from library_QEM import generate_clifford, circuit_3_CNOT_individual  # noqa: E402
from phase3_circuit_generator import get_preregistered_circuits  # noqa: E402
from run_standalone_insertion_ablation import (  # noqa: E402
    exact_noisy_expval,
    sample_expval,
    verify_against_pennylane,
)
from selection_protocols import (  # noqa: E402
    evaluate_all_arms_at_budget,
    evaluate_matched_plain_parity,
    get_candidate_configs,
)

RESULTS_DIR = os.path.join("02_novel_contribution", "results")


def monotone_holm(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    run_max = 0.0
    for rank, idx in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * float(p_vals[idx])))
        adj[idx] = run_max
    return adj.tolist()


def cluster_boot_ci_matrix(err_mat: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    n_c, n_s = err_mat.shape
    c_idx = rng.choice(n_c, size=(n_boot, n_c), replace=True)
    s_idx = rng.choice(n_s, size=(n_boot, n_c, n_s), replace=True)
    sampled = err_mat[c_idx[:, :, None], s_idx]
    boot_rmse = np.sqrt(np.mean(sampled ** 2, axis=(1, 2)))
    boot_mae = np.mean(np.abs(sampled), axis=(1, 2))
    return {
        "rmse": float(np.sqrt(np.mean(err_mat ** 2))),
        "rmse_ci_lo": float(np.percentile(boot_rmse, 2.5)),
        "rmse_ci_hi": float(np.percentile(boot_rmse, 97.5)),
        "mae": float(np.mean(np.abs(err_mat))),
        "mae_ci_lo": float(np.percentile(boot_mae, 2.5)),
        "mae_ci_hi": float(np.percentile(boot_mae, 97.5)),
        "mean_circuit_rmse": float(np.mean(np.sqrt(np.mean(err_mat ** 2, axis=1)))),
    }


def _pair_stats(mat_a: np.ndarray, mat_b: np.ndarray):
    ac = np.sqrt(np.mean(mat_a ** 2, axis=1))
    bc = np.sqrt(np.mean(mat_b ** 2, axis=1))
    diff = ac - bc
    p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    return float(np.mean(diff)), p_raw


def _insert_mid_rx_and_partial_fold(g, w, a, level: int):
    t_rep = level - 1
    l = len(g)
    mid = int(round(l / 2))
    ng = np.concatenate([g[:mid], np.array([1], dtype=g.dtype), g[mid:]])
    nw0 = list(w[0][:mid]) + [0] + list(w[0][mid:])
    nw1 = list(w[1][:mid]) + [1] + list(w[1][mid:])
    na = np.concatenate([a[:mid], np.array([t_rep * (np.pi / 8.0)]), a[mid:]])
    return circuit_3_CNOT_individual(ng, [nw0, nw1], na, rep=t_rep)


def _worker(task_args):
    c_i, c_info, num_seeds, budgets, p_cnot = task_args
    g, w, a = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]

    N = 1000
    J_max = 7
    S_max = 200
    S_max_folded = 100
    B_max = max(budgets)

    res_rows = []
    for seed in range(1, num_seeds + 1):
        rng_seed = seed + c_i * 1000
        np.random.seed(rng_seed)
        shot_rng = np.random.default_rng(rng_seed)

        tr_set = [generate_clifford(g, t=3) for _ in range(S_max)]
        y_tr = np.array([exact_noisy_expval(c, w, a, p_cnot=0.0) for c in tr_set])

        u_tr = np.array([sample_expval(exact_noisy_expval(c, w, a, p_cnot), N, shot_rng) for c in tr_set])
        u_tgt_exact = exact_noisy_expval(g, w, a, p_cnot)
        u_tgt = sample_expval(u_tgt_exact, N, shot_rng)

        parity_blocks = np.zeros(J_max)
        parity_blocks[0] = u_tgt
        for k in range(1, J_max):
            parity_blocks[k] = sample_expval(u_tgt_exact, N, shot_rng)

        tr_p = np.column_stack([np.ones(S_max), u_tr])
        tgt_p = np.array([1.0, u_tgt])

        tr_zne = np.zeros((S_max, J_max + 1))
        tr_zne[:, 0] = 1.0
        tr_zne[:, 1] = u_tr
        tgt_zne = np.zeros(J_max + 1)
        tgt_zne[0] = 1.0
        tgt_zne[1] = u_tgt

        for level in range(2, J_max + 1):
            s_cap_j = min(S_max_folded, B_max // (level * N))
            for idx in range(s_cap_j):
                cg = tr_set[idx]
                fg, fw, fa = circuit_3_CNOT_individual(cg, w, a, rep=level - 1)
                tr_zne[idx, level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, shot_rng)
            fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=level - 1)
            tgt_zne[level] = sample_expval(exact_noisy_expval(fg_t, fw_t, fa_t, p_cnot), N, shot_rng)

        # Separate shot RNG for combined map so plain & partial ZNE preserve exact CRN alignment
        tr_comb = np.zeros((S_max, J_max + 1))
        tr_comb[:, 0] = 1.0
        tr_comb[:, 1] = u_tr
        tgt_comb = np.zeros(J_max + 1)
        tgt_comb[0] = 1.0
        tgt_comb[1] = u_tgt
        comb_rng = np.random.default_rng(rng_seed + 555000)
        for level in range(2, J_max + 1):
            s_cap_j = min(S_max_folded, B_max // (level * N))
            for idx in range(s_cap_j):
                cg = tr_set[idx]
                fg, fw, fa = _insert_mid_rx_and_partial_fold(cg, w, a, level)
                tr_comb[idx, level] = sample_expval(exact_noisy_expval(fg, fw, fa, p_cnot), N, comb_rng)
            fg_t, fw_t, fa_t = _insert_mid_rx_and_partial_fold(g, w, a, level)
            tgt_comb[level] = sample_expval(exact_noisy_expval(fg_t, fw_t, fa_t, p_cnot), N, comb_rng)

        for mode in ("mode_i_inclusive", "mode_ii_parity"):
            inc_tgt = mode == "mode_i_inclusive"
            for B in budgets:
                res_p = evaluate_all_arms_at_budget(
                    tr_p, tgt_p, y_tr, y_ideal, B=B, N=N, map_name="plain",
                    J_max=1, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True,
                )
                res_z = evaluate_all_arms_at_budget(
                    tr_zne, tgt_zne, y_tr, y_ideal, B=B, N=N, map_name="zne_cnot",
                    J_max=J_max, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True,
                )
                res_c = evaluate_all_arms_at_budget(
                    tr_comb, tgt_comb, y_tr, y_ideal, B=B, N=N, map_name="zne_cnot",
                    J_max=J_max, S_cap=S_max, include_target_in_budget=inc_tgt, enforce_dof=True,
                )
                plain_cands = get_candidate_configs(
                    B, N, "plain", J_max=1, S_cap=S_max,
                    include_target_in_budget=inc_tgt, min_S=5,
                )
                for arm in ("arm_C_val_refit", "arm_A_fixed_J2"):
                    res_rows.append((mode, arm, B, "plain", c_i, seed, res_p[arm]["loss"]))
                    res_rows.append((mode, arm, B, "zne_cnot_partial", c_i, seed, res_z[arm]["loss"]))
                    res_rows.append((mode, arm, B, "combined_ins_zne", c_i, seed, res_c[arm]["loss"]))
                    if mode == "mode_ii_parity":
                        j_c = int(res_c[arm].get("J") or 1)
                        pm_c = evaluate_matched_plain_parity(
                            res_p[arm], parity_blocks, j_c, y_ideal,
                            cached_train_plain=tr_p, y_train=y_tr,
                            plain_candidates=plain_cands, arm_name=arm,
                        )
                        res_rows.append((mode, arm, B, "plain_matched_combined", c_i, seed, pm_c["loss"]))

    return res_rows


def main():
    t0 = time.time()
    p_cnot = 0.075
    verify_against_pennylane(p_cnot=p_cnot)
    print("[VERIFIED] Direct 8x8 engine matches PennyLane default.mixed < 1e-13", flush=True)

    budgets = (10000, 30000, 100000, 200000)
    circuits, _ = get_preregistered_circuits(n_circuits=30, base_seed=1000)
    tasks = [(i, c_info, 30, budgets, p_cnot) for i, c_info in enumerate(circuits)]

    all_rows = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as pool:
        for i, r in enumerate(pool.map(_worker, tasks), 1):
            all_rows.extend(r)
            print(f"[M3] Circuit {i}/30 done ({time.time() - t0:.1f}s)", flush=True)

    df_raw = pd.DataFrame(all_rows, columns=["mode", "arm", "budget", "method", "circuit_id", "seed", "error"])

    # Verify exact CRN alignment of Plain & Partial ZNE against sim_standalone_insertion_ablation.csv
    ab_ref = pd.read_csv(os.path.join(RESULTS_DIR, "sim_standalone_insertion_ablation.csv"))
    for B in (30000, 100000, 200000):
        for m in ("plain", "zne_cnot_partial"):
            sub = df_raw[(df_raw["mode"] == "mode_i_inclusive") & (df_raw["arm"] == "arm_C_val_refit") & (df_raw["budget"] == B) & (df_raw["method"] == m)]
            rmse_new = float(np.sqrt(np.mean(sub["error"].values ** 2)))
            ref = ab_ref[
                (ab_ref["sampler"] == "uniform")
                & (ab_ref["mode"] == "mode_i_inclusive")
                & (ab_ref["arm"] == "arm_C_val_refit")
                & (ab_ref["budget"] == B)
                & (ab_ref["method"] == m)
            ]["rmse"].iloc[0]
            print(f"[CRN CHECK] B={B} {m}: new={rmse_new:.6f} vs ref={float(ref):.6f} (diff={rmse_new - float(ref):+.6f})", flush=True)

    rows = []
    for (mode, arm, B), grp in df_raw.groupby(["mode", "arm", "budget"]):
        ref_pl_name = "plain" if mode == "mode_i_inclusive" else "plain_matched_combined"
        pl_mat = grp[grp["method"] == ref_pl_name].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
        zne_mat = grp[grp["method"] == "zne_cnot_partial"].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
        comb_mat = grp[grp["method"] == "combined_ins_zne"].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values

        for m, mat in [("plain_ref", pl_mat), ("zne_cnot_partial", zne_mat), ("combined_ins_zne", comb_mat)]:
            st = cluster_boot_ci_matrix(mat, n_boot=2000, seed=42)
            d_pl, p_pl = _pair_stats(mat, pl_mat)
            d_z, p_z = _pair_stats(mat, zne_mat)
            rows.append({
                "mode": mode, "arm": arm, "budget": int(B), "method": m,
                **st,
                "delta_vs_plain": d_pl, "p_raw_vs_plain": p_pl,
                "delta_vs_zne_partial": d_z, "p_raw_vs_zne_partial": p_z,
            })

    out_df = pd.DataFrame(rows)
    out_df["p_holm_vs_plain_m3"] = np.nan
    for mode in ("mode_i_inclusive", "mode_ii_parity"):
        for arm in ("arm_C_val_refit", "arm_A_fixed_J2"):
            mask = (out_df["mode"] == mode) & (out_df["arm"] == arm) & (out_df["method"] == "combined_ins_zne") & (out_df["budget"] >= 30000)
            out_df.loc[mask, "p_holm_vs_plain_m3"] = monotone_holm(out_df.loc[mask, "p_raw_vs_plain"].values)

    out_csv = os.path.join(RESULTS_DIR, "sim_combined_insertion_zne_ablation.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"[WROTE] {out_csv} ({len(out_df)} rows) in {time.time() - t0:.1f}s", flush=True)
    print(out_df[(out_df["method"].isin(["plain_ref", "zne_cnot_partial", "combined_ins_zne"])) & (out_df["budget"] >= 30000)][
        ["mode", "arm", "budget", "method", "rmse", "rmse_ci_lo", "rmse_ci_hi", "delta_vs_plain", "p_raw_vs_plain", "p_holm_vs_plain_m3", "p_raw_vs_zne_partial"]
    ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
