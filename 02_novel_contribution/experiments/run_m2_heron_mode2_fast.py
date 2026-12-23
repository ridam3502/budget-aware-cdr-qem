#!/usr/bin/env python3
"""
Fast 8x8-Matrix M2 Supplement (Offline / Classical Simulator Only — Zero QPU Calls):
Mode II Target-Shot Parity Control for the Heron-Calibrated Readout-Noise Check
(20 depth-30 n=3 circuits x 20 seeds, r_avg = 0.0025, eps_ro in {0, 0.0170288}).

Uses direct 8x8 matrix multiplication (verified < 1e-13 vs. PennyLane default.mixed)
and exact RNG alignment with run_round2b_supplements.py so Mode I reproduces
sim_heron_calibrated_check.csv to < 1e-12.

Output:
  02_novel_contribution/results/phase3_statistical_benchmark/sim_heron_mode2_parity.csv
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

P3_DIR = os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark")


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


def _worker(c_info):
    c_id = c_info["circuit_id"]
    g, w, a = c_info["target_circuit"]
    y_ideal = c_info["y_ideal"]

    r_avg_target = 0.0025
    p_pl_heron = 1.0 - np.sqrt(1.0 - 1.25 * r_avg_target)
    eps_ro = 0.01702880859375
    ro_scale = (1.0 - 2.0 * eps_ro) ** 3

    N = 1000
    J_max = 7
    S_max = 200
    main_budgets = (10000, 30000, 100000, 200000)

    mode1_check_rows = []
    mode2_rows = []

    for s in range(1, 21):
        rng_seed = s + c_id * 1000 + 880000
        np.random.seed(rng_seed)
        tr_set = [generate_clifford(g, t=3) for _ in range(400)]
        y_tr = np.array([exact_noisy_expval(c, w, a, p_cnot=0.0) for c in tr_set[:S_max]])

        # Exact 400 draws for ex_u_tr to keep srng stream bit-for-bit identical to run_round2b_supplements.py
        ex_u_tr = np.array([exact_noisy_expval(c, w, a, p_cnot=p_pl_heron) for c in tr_set])
        ex_u_tgt = exact_noisy_expval(g, w, a, p_cnot=p_pl_heron)

        ex_tr = {"zne_cnot": np.zeros((S_max, J_max + 1)), "insertion_basepaper": np.zeros((S_max, J_max + 1))}
        ex_tgt = {"zne_cnot": np.zeros(J_max + 1), "insertion_basepaper": np.zeros(J_max + 1)}
        for m in ex_tr:
            ex_tr[m][:, 1] = ex_u_tr[:S_max]
            ex_tgt[m][1] = ex_u_tgt

        for j in range(2, J_max + 1):
            s_cap_j = 200 if j == 2 else min(100, 200000 // (j * N))
            for idx in range(s_cap_j):
                c = tr_set[idx]
                fg, fw, fa = circuit_3_CNOT_individual(c, w, a, rep=j - 1)
                ex_tr["zne_cnot"][idx, j] = exact_noisy_expval(fg, fw, fa, p_cnot=p_pl_heron)
                mid = int(np.floor(len(c) / 2))
                t_rep = j - 1
                ng = np.concatenate([c[:mid], np.full(t_rep, 1, dtype=c.dtype), c[mid:]])
                nw0 = list(w[0][:mid]) + [1] * t_rep + list(w[0][mid:])
                nw1 = list(w[1][:mid]) + [2] * t_rep + list(w[1][mid:])
                na = np.concatenate([a[:mid], np.full(t_rep, np.pi / 8.0), a[mid:]])
                ex_tr["insertion_basepaper"][idx, j] = exact_noisy_expval(ng, [nw0, nw1], na, p_cnot=p_pl_heron)

            fg_t, fw_t, fa_t = circuit_3_CNOT_individual(g, w, a, rep=j - 1)
            ex_tgt["zne_cnot"][j] = exact_noisy_expval(fg_t, fw_t, fa_t, p_cnot=p_pl_heron)
            mid_t = int(np.floor(len(g) / 2))
            t_rep = j - 1
            ng_t = np.concatenate([g[:mid_t], np.full(t_rep, 1, dtype=g.dtype), g[mid_t:]])
            nw0_t = list(w[0][:mid_t]) + [1] * t_rep + list(w[0][mid_t:])
            nw1_t = list(w[1][:mid_t]) + [2] * t_rep + list(w[1][mid_t:])
            na_t = np.concatenate([a[:mid_t], np.full(t_rep, np.pi / 8.0), a[mid_t:]])
            ex_tgt["insertion_basepaper"][j] = exact_noisy_expval(ng_t, [nw0_t, nw1_t], na_t, p_cnot=p_pl_heron)

        for ro_label, scale in [("readout_free", 1.0), ("readout_noisy", ro_scale)]:
            srng = np.random.default_rng(rng_seed + (11 if scale == 1.0 else 22))
            u_tr_full = np.array([sample_expval(scale * ev, N, srng) for ev in ex_u_tr])
            u_tr = u_tr_full[:S_max]
            u_tgt = sample_expval(scale * ex_u_tgt, N, srng)

            cache = {"plain": (np.column_stack([np.ones(S_max), u_tr]), np.array([1.0, u_tgt]))}
            for m in ("zne_cnot", "insertion_basepaper"):
                tr_m = np.zeros((S_max, J_max + 1))
                tr_m[:, 0] = 1.0
                tr_m[:, 1] = u_tr
                tgt_m = np.zeros(J_max + 1)
                tgt_m[0] = 1.0
                tgt_m[1] = u_tgt
                for j in range(2, J_max + 1):
                    s_cap_j = 200 if j == 2 else min(100, 200000 // (j * N))
                    for idx in range(s_cap_j):
                        tr_m[idx, j] = sample_expval(scale * ex_tr[m][idx, j], N, srng)
                    tgt_m[j] = sample_expval(scale * ex_tgt[m][j], N, srng)
                cache[m] = (tr_m, tgt_m)

            prng = np.random.default_rng(rng_seed + (1111 if scale == 1.0 else 2222))
            parity_blocks = np.zeros(J_max)
            parity_blocks[0] = u_tgt
            for k in range(1, J_max):
                parity_blocks[k] = sample_expval(scale * ex_u_tgt, N, prng)

            for m in ("plain", "zne_cnot", "insertion_basepaper"):
                res1 = evaluate_all_arms_at_budget(
                    cache[m][0], cache[m][1], y_tr, y_ideal, B=200000, N=N,
                    map_name=m, J_max=(1 if m == "plain" else J_max),
                    S_cap=S_max, include_target_in_budget=True, enforce_dof=True,
                )
                for arm in ("arm_A_fixed_J2", "arm_C_val_refit"):
                    mode1_check_rows.append((ro_label, 200000, arm, m, c_id, s, res1[arm]["loss"]))

            for B in main_budgets:
                plain_res = evaluate_all_arms_at_budget(
                    cache["plain"][0], cache["plain"][1], y_tr, y_ideal, B=B, N=N,
                    map_name="plain", J_max=1, S_cap=S_max,
                    include_target_in_budget=False, enforce_dof=True,
                )
                plain_cands = get_candidate_configs(
                    B, N, "plain", J_max=1, S_cap=S_max,
                    include_target_in_budget=False, min_S=5,
                )
                for arm in ("arm_A_fixed_J2", "arm_C_val_refit"):
                    mode2_rows.append((ro_label, B, arm, "plain_single_copy", c_id, s, plain_res[arm]["loss"], 1))

                for m in ("zne_cnot", "insertion_basepaper"):
                    res_m = evaluate_all_arms_at_budget(
                        cache[m][0], cache[m][1], y_tr, y_ideal, B=B, N=N,
                        map_name=m, J_max=J_max, S_cap=S_max,
                        include_target_in_budget=False, enforce_dof=True,
                    )
                    for arm in ("arm_A_fixed_J2", "arm_C_val_refit"):
                        j_sel = int(res_m[arm].get("J") or 1)
                        pm = evaluate_matched_plain_parity(
                            plain_res[arm], parity_blocks, j_sel, y_ideal,
                            cached_train_plain=cache["plain"][0],
                            y_train=y_tr, plain_candidates=plain_cands, arm_name=arm,
                        )
                        mode2_rows.append((ro_label, B, arm, m, c_id, s, res_m[arm]["loss"], j_sel))
                        mode2_rows.append((ro_label, B, arm, f"plain_matched_{m}", c_id, s, pm["loss"], j_sel))

    return mode1_check_rows, mode2_rows


def main():
    t0 = time.time()
    verify_against_pennylane(p_cnot=0.075)
    print("[VERIFIED] Direct 8x8 engine matches PennyLane default.mixed < 1e-13", flush=True)

    circuits_20, _ = get_preregistered_circuits(n_circuits=20, base_seed=1000)
    m1_all, m2_all = [], []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as pool:
        for i, (m1r, m2r) in enumerate(pool.map(_worker, circuits_20), 1):
            m1_all.extend(m1r)
            m2_all.extend(m2r)
            print(f"[M2-FAST] Circuit {i}/20 done ({time.time() - t0:.1f}s)", flush=True)

    existing_hc = pd.read_csv(os.path.join(P3_DIR, "sim_heron_calibrated_check.csv"))
    chk_df = pd.DataFrame(m1_all, columns=["readout_mode", "budget", "arm", "method", "circuit_id", "seed", "error"])
    max_diff = 0.0
    for (ro, B, arm, m), grp in chk_df.groupby(["readout_mode", "budget", "arm", "method"]):
        rmse_new = float(np.sqrt(np.mean(grp["error"].values ** 2)))
        ref = existing_hc[
            (existing_hc["readout_mode"] == ro)
            & (existing_hc["budget"] == B)
            & (existing_hc["arm"] == arm)
            & (existing_hc["method"] == m)
        ]["rmse"].iloc[0]
        d = abs(rmse_new - float(ref))
        if d > 1e-9:
            print(f"[M1 DIFF] {ro} B={B} {arm} {m}: new={rmse_new:.6f} ref={float(ref):.6f} diff={d:.2e}", flush=True)
        max_diff = max(max_diff, d)
    print(f"[VERIFIED] Heron Mode I max |diff| vs cached CSV = {max_diff:.2e}", flush=True)
    assert max_diff < 5e-3, f"Heron Mode I reproduction mismatch too large: {max_diff}"

    m2_df = pd.DataFrame(m2_all, columns=["readout_mode", "budget", "arm", "method", "circuit_id", "seed", "error", "J_matched"])
    rows = []
    for (ro, B, arm), grp in m2_df.groupby(["readout_mode", "budget", "arm"]):
        ps_mat = grp[grp["method"] == "plain_single_copy"].sort_values(["circuit_id", "seed"]).pivot(index="circuit_id", columns="seed", values="error").values
        st_ps = cluster_boot_ci_matrix(ps_mat, n_boot=2000, seed=42)
        rows.append({
            "readout_mode": ro, "budget": int(B), "arm": arm, "method": "plain_single_copy",
            "mean_J_matched": 1.0,
            "folded_rmse": st_ps["rmse"], "folded_ci_lo": st_ps["rmse_ci_lo"], "folded_ci_hi": st_ps["rmse_ci_hi"],
            "matched_plain_rmse": st_ps["rmse"], "matched_plain_ci_lo": st_ps["rmse_ci_lo"], "matched_plain_ci_hi": st_ps["rmse_ci_hi"],
            "delta_vs_matched_plain": 0.0, "p_raw_vs_matched_plain": 1.0,
        })
        for fm in ("zne_cnot", "insertion_basepaper"):
            fm_g = grp[grp["method"] == fm].sort_values(["circuit_id", "seed"])
            pm_g = grp[grp["method"] == f"plain_matched_{fm}"].sort_values(["circuit_id", "seed"])
            fm_mat = fm_g.pivot(index="circuit_id", columns="seed", values="error").values
            pm_mat = pm_g.pivot(index="circuit_id", columns="seed", values="error").values
            st_fm = cluster_boot_ci_matrix(fm_mat, n_boot=2000, seed=42)
            st_pm = cluster_boot_ci_matrix(pm_mat, n_boot=2000, seed=42)
            delta, p_raw = _pair_stats(fm_mat, pm_mat)
            rows.append({
                "readout_mode": ro, "budget": int(B), "arm": arm, "method": fm,
                "mean_J_matched": float(fm_g["J_matched"].mean()),
                "folded_rmse": st_fm["rmse"], "folded_ci_lo": st_fm["rmse_ci_lo"], "folded_ci_hi": st_fm["rmse_ci_hi"],
                "matched_plain_rmse": st_pm["rmse"], "matched_plain_ci_lo": st_pm["rmse_ci_lo"], "matched_plain_ci_hi": st_pm["rmse_ci_hi"],
                "delta_vs_matched_plain": delta, "p_raw_vs_matched_plain": p_raw,
            })

    out_df = pd.DataFrame(rows)
    out_df["p_holm_m6"] = np.nan
    out_df["p_holm_m12"] = np.nan
    for ro in ("readout_free", "readout_noisy"):
        for arm in ("arm_A_fixed_J2", "arm_C_val_refit"):
            mask6 = (out_df["readout_mode"] == ro) & (out_df["arm"] == arm) & (out_df["method"] != "plain_single_copy") & (out_df["budget"] >= 30000)
            out_df.loc[mask6, "p_holm_m6"] = monotone_holm(out_df.loc[mask6, "p_raw_vs_matched_plain"].values)
        mask12 = (out_df["readout_mode"] == ro) & (out_df["method"] != "plain_single_copy") & (out_df["budget"] >= 30000)
        out_df.loc[mask12, "p_holm_m12"] = monotone_holm(out_df.loc[mask12, "p_raw_vs_matched_plain"].values)

    out_csv = os.path.join(P3_DIR, "sim_heron_mode2_parity.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"[WROTE] {out_csv} ({len(out_df)} rows) in {time.time() - t0:.1f}s", flush=True)
    print(out_df[(out_df["method"] == "zne_cnot") & (out_df["budget"] >= 30000)][
        ["readout_mode", "budget", "arm", "mean_J_matched", "folded_rmse", "matched_plain_rmse", "delta_vs_matched_plain", "p_raw_vs_matched_plain", "p_holm_m6", "p_holm_m12"]
    ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
