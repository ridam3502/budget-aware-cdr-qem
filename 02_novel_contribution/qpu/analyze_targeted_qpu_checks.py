#!/usr/bin/env python3
"""
Circuit-Level Offline Analysis of Targeted IBM ibm_marrakesh Jobs (M6, M9, m6)
================================================================================
Reads ONLY cached local JSONs:
  1. qpu_raw_qft_interior_and_ext_dcdakp2hqbjc73adnj50.json  (22-gate QFT+RY(0.95) + 5 new depth-30 circuits 600..604)
  2. qpu_raw_solo_vs_mux_dcdals4o4aoc73fhb58g.json           (seed=500 solo vs 12-way mux + physical qubit layouts)
  3. qpu_raw_dbt835fasvbs73b9e0dg.json                       (original N=10 confirmatory circuits for combined N=15 analysis)

Outputs:
  - 02_novel_contribution/qpu/results/qpu_qft_interior_verified.csv
  - 02_novel_contribution/qpu/results/qpu_solo_vs_mux.csv
  - 02_novel_contribution/qpu/results/qpu_confirmatory_n15_summary.csv
  - 02_novel_contribution/qpu/results/qpu_confirmatory_n15_holm.csv
  - 02_novel_contribution/qpu/results/qpu_targeted_audit_diagnostics.json
"""

import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import reanalyze_remaining_qpu_cached as rem  # noqa: E402
import run_remaining_qpu_benchmarks as rrq  # noqa: E402
import run_targeted_qpu_checks as rtq  # noqa: E402
import analyze_existing_qpu_job as aeq  # noqa: E402

RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def load_records_to_bank(raw_path: str):
    with open(raw_path, "r") as f:
        payload = json.load(f)
    bank = {}
    for rec in payload["records"]:
        tag = tuple(rec["tag"])
        key = (tag, rec["role"], int(rec["s_idx"]), rec["map_name"], int(rec["j_level"]))
        bank[key] = rrq.counts_to_expectation_outcomes(
            rec["counts"], n_qubits=int(rec["n_qubits"]), observable=rec["obs"]
        )
    return payload, bank


def evaluate_4map_circuit(
    bank: dict, y_tr: list, y_tar: float, tag: tuple, map_name: str,
    budget: int, shots: int, J_max: int, mode: str, rng: np.random.Generator,
    min_S: int = 5,
    enforce_dof: bool = False,
):
    J_candidates = [1] if map_name == "plain" else list(range(1, J_max + 1))
    delta_target = 1 if mode == "Mode_I" else 0
    S_pool_total = len(y_tr)
    S_folded_pool = 15

    perm_plain = rng.permutation(S_pool_total)
    perm_folded = rng.permutation(S_folded_pool)
    shot_idx = rng.integers(0, shots, size=shots)

    raw_val = float(np.mean(bank[(tag, "target", 0, "base", 1)][shot_idx]))
    err_unmit = abs(raw_val - y_tar)

    def get_feat(S: int, J: int, cur_map: str):
        perm = perm_plain[:S] if J == 1 else perm_folded[:S]
        X = np.ones((S, J + 1), dtype=float)
        for r_i, s_idx in enumerate(perm):
            for j in range(1, J + 1):
                k_map = "base" if j == 1 else cur_map
                X[r_i, j] = float(np.mean(bank[(tag, "train", int(s_idx), k_map, j)][shot_idx]))
        y_sub = np.array([y_tr[int(idx)] for idx in perm], dtype=float)
        max_adm_J = 1
        for j_chk in range(2, J_max + 1):
            s_chk = min(S_folded_pool, (budget // (j_chk * shots)) - delta_target)
            req_chk = max(10, 2 * (j_chk + 1)) if enforce_dof else max(min_S, j_chk + 1)
            if s_chk >= req_chk:
                max_adm_J = j_chk
        if cur_map == "plain":
            n_rep = max_adm_J if (mode == "Mode_II" and map_name == "plain") else 1
            tvals = [float(np.mean(bank[(tag, "target", r, "base", 1)][shot_idx])) for r in range(n_rep)]
            f_tar = np.array([1.0, float(np.mean(tvals))], dtype=float)
        else:
            f_tar = np.ones(J + 1, dtype=float)
            for j in range(1, J + 1):
                k_map = "base" if j == 1 else cur_map
                f_tar[j] = float(np.mean(bank[(tag, "target", 0, k_map, j)][shot_idx]))
        return X, y_sub, f_tar

    cands = []
    for J in J_candidates:
        K_m = 1 if map_name == "plain" else J
        max_av = S_pool_total if J == 1 else S_folded_pool
        S = min(max_av, (budget // (K_m * shots)) - delta_target)
        req_S = max(10, 2 * (J + 1)) if (enforce_dof and J >= 2) else max(min_S, J + 1)
        if S >= req_S:
            for lam in rem.LAM_GRID:
                cands.append((S, J, lam))
    if not cands:
        S_fb = min(S_pool_total, (budget // shots) - delta_target)
        for lam in rem.LAM_GRID:
            cands.append((S_fb, 1, lam))

    S_j2 = min(S_folded_pool, (budget // (2 * shots)) - delta_target)
    req_S_a = max(10, 6) if enforce_dof else max(min_S, 3)
    if map_name != "plain" and S_j2 >= req_S_a:
        Xa, ya, fta = get_feat(S_j2, 2, map_name)
    else:
        S_j1 = min(S_pool_total, (budget // shots) - delta_target)
        Xa, ya, fta = get_feat(S_j1, 1, "plain")
    wa = rem.fit_ridge(Xa, ya, 1e-3)
    pred_a = float(np.clip(float(fta @ wa), -1.0, 1.0))

    bc, bd, bf, be = float("inf"), float("inf"), float("inf"), float("inf")
    pc = pd_v = pf = pe = 0.0
    pc_raw = pd_raw = pf_raw = 0.0
    sel_c_meta = (0, 0, 0.0, np.zeros(2))
    for (S, J, lam) in cands:
        cmap = "plain" if J == 1 else map_name
        X, ys, ftar = get_feat(S, J, cmap)
        dim = X.shape[1]
        reg = lam * np.eye(dim)
        reg[0, 0] = 1e-9
        A_inv = np.linalg.inv(X.T @ X + reg)
        w_full = A_inv @ (X.T @ ys)
        yhat_raw = float(ftar @ w_full)
        yhat = float(np.clip(yhat_raw, -1.0, 1.0))

        s_tr = max(2, int(np.floor(0.8 * S)))
        if S - s_tr < 1:
            s_tr = S - 1
        w80 = rem.fit_ridge(X[:s_tr], ys[:s_tr], lam)
        vc = float(np.mean(np.abs(X[s_tr:] @ w80 - ys[s_tr:])))
        if vc < bc:
            bc, pc, pc_raw = vc, yhat, yhat_raw
            sel_c_meta = (S, J, lam, w_full.copy())

        n_folds = min(5, S)
        idxs = np.arange(S)
        folds = np.array_split(idxs, n_folds)
        cv_l = []
        for fi in range(n_folds):
            vi = folds[fi]
            ti = np.setdiff1d(idxs, vi)
            wcv = rem.fit_ridge(X[ti], ys[ti], lam)
            cv_l.append(np.mean(np.abs(X[vi] @ wcv - ys[vi])))
        vd = float(np.mean(cv_l))
        if vd < bd:
            bd, pd_v, pd_raw = vd, yhat, yhat_raw

        h_diag = np.sum((X @ A_inv) * X, axis=1)
        denom = 1.0 - h_diag
        if not np.any(denom <= 1e-8):
            vf = float(np.mean(np.abs((ys - X @ w_full) / denom)))
            if np.isfinite(vf) and vf < bf:
                bf, pf, pf_raw = vf, yhat, yhat_raw

        ee = abs(yhat - y_tar)
        if ee < be:
            be, pe = ee, yhat

    return {
        "err_unmit": err_unmit,
        "err_a": abs(pred_a - y_tar),
        "err_c": abs(pc - y_tar),
        "err_c_unclipped": abs(pc_raw - y_tar),
        "clip_c_any": 1.0 if abs(pc_raw) > 1.0 else 0.0,
        "clip_c_pos": 1.0 if pc_raw > 1.0 else 0.0,
        "err_d": abs(pd_v - y_tar),
        "err_d_unclipped": abs(pd_raw - y_tar),
        "clip_d_any": 1.0 if abs(pd_raw) > 1.0 else 0.0,
        "err_f": abs(pf - y_tar),
        "err_f_unclipped": abs(pf_raw - y_tar),
        "clip_f_any": 1.0 if abs(pf_raw) > 1.0 else 0.0,
        "err_e": abs(pe - y_tar),
        "sel_c_S": int(sel_c_meta[0]),
        "sel_c_J": int(sel_c_meta[1]),
        "sel_c_lam": float(sel_c_meta[2]),
        "sel_c_w": sel_c_meta[3],
        "pred_c_raw": float(pc_raw),
    }


def main():
    diag = {}
    b1_json = os.path.join(RESULTS_DIR, "qpu_raw_qft_interior_and_ext_dcdakp2hqbjc73adnj50.json")
    b2_json = os.path.join(RESULTS_DIR, "qpu_raw_solo_vs_mux_dcdals4o4aoc73fhb58g.json")
    orig_json = os.path.join(RESULTS_DIR, "qpu_raw_dbt835fasvbs73b9e0dg.json")

    b1_pay, b1_bank = load_records_to_bank(b1_json)
    b2_pay, b2_bank = load_records_to_bank(b2_json)
    with open(orig_json, "r") as f:
        orig_pay = json.load(f)

    # ------------------------------------------------------------------
    # 1. Structured Interior QFT + RY(0.95) (y_ideal = 0.5817 in (-0.8, 0.8))
    # ------------------------------------------------------------------
    qft_ops = rtq.build_qft_interior_ops()
    tmp = []
    qft_tar, qft_tr = rrq.enqueue_target_pool(
        tmp, qft_ops, 3, ("qft_interior", 0), "zzz",
        S_pool=30, S_folded_pool=15, J_max=3, rng_seed=3200
    )
    qft_rows = []
    shots = int(b1_pay["shots"])
    seeds = 30
    for rule_lbl, enf_dof in [("S>=5", False), ("DoF_Strict", True)]:
        for mode in ["Mode_I", "Mode_II"]:
            for b_idx, budget in enumerate([10000, 20000, 30000]):
                for m in rrq.ALL_METHODS:
                    res_list = []
                    for s_idx in range(seeds):
                        rng = np.random.default_rng(72000 + b_idx * 100 + s_idx)
                        res_list.append(
                            rem.evaluate_seed_extended(
                                b1_bank, qft_tr, qft_tar, ("qft_interior", 0), m,
                                budget, shots, 3, mode, rng, S_folded_pool=15, min_S=5, enforce_dof=enf_dof
                            )
                        )
                    label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    def rms(k): return float(np.sqrt(np.mean([r[k] ** 2 for r in res_list])))
                    def mae(k): return float(np.mean([r[k] for r in res_list]))
                    def frac(k): return float(np.mean([r[k] for r in res_list]))
                    qft_rows.append({
                        "Job_ID": b1_pay["job_id"], "Backend": b1_pay["backend"],
                        "Min_S_Rule": rule_lbl,
                        "Mode": mode, "Budget_B": budget, "Feature_Map": label, "Ideal_ZZZ": qft_tar,
                        "Unmitigated_RMSE": rms("err_unmit"), "Unmitigated_MAE": mae("err_unmit"),
                        "Arm_A_J2_RMSE": rms("err_a"),
                        "Arm_C_RMSE": rms("err_c"), "Arm_C_MAE": mae("err_c"),
                        "Arm_C_Unclipped_RMSE": rms("err_c_unclipped"), "Arm_C_Clip_Hit_Frac": frac("clip_c_any"),
                        "Arm_D_RMSE": rms("err_d"), "Arm_D_MAE": mae("err_d"),
                        "Arm_D_Unclipped_RMSE": rms("err_d_unclipped"), "Arm_D_Clip_Hit_Frac": frac("clip_d_any"),
                        "Arm_F_RMSE": rms("err_f"), "Arm_F_Unclipped_RMSE": rms("err_f_unclipped"),
                        "Arm_E_Oracle_RMSE": rms("err_e"),
                    })
    df_qft_int = pd.DataFrame(qft_rows)
    df_qft_int.to_csv(os.path.join(RESULTS_DIR, "qpu_qft_interior_verified.csv"), index=False)
    print(f"[SAVED] qpu_qft_interior_verified.csv ({len(df_qft_int)} rows)")

    # ------------------------------------------------------------------
    # 2. Solo vs. 12-way Multiplexed (seed=500, physical qubit layouts logged)
    # ------------------------------------------------------------------
    ops_c0 = rrq.generate_random_target_ops(3, 30, 500)
    solo_tar, solo_tr = rtq.enqueue_4map_depth30([], ops_c0, ("solo", 500), S_pool=30, S_folded=15, J_max=3, rng_seed=2000)
    sm_rows = []
    for rule_lbl, enf_dof in [("S>=5", False), ("DoF_Strict", True)]:
        for kind in ["solo", "mux12"]:
            tag = (kind, 500)
            for mode in ["Mode_I", "Mode_II"]:
                for b_idx, budget in enumerate([10000, 20000, 30000]):
                    for m in ["plain", "zne_cnot", "geometric", "insertion_1d"]:
                        res_list = []
                        for s_idx in range(seeds):
                            rng = np.random.default_rng(100000 + b_idx * 1000 + 0 * 100 + s_idx)
                            res_list.append(evaluate_4map_circuit(b2_bank, solo_tr, solo_tar, tag, m, budget, shots, 3, mode, rng, min_S=5, enforce_dof=enf_dof))
                        label = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                        sm_rows.append({
                            "Job_ID": b2_pay["job_id"], "Min_S_Rule": rule_lbl, "Placement": kind, "Mode": mode, "Budget_B": budget, "Feature_Map": label,
                            "Unmitigated_RMSE": float(np.sqrt(np.mean([r["err_unmit"] ** 2 for r in res_list]))),
                            "Arm_A_J2_RMSE": float(np.sqrt(np.mean([r["err_a"] ** 2 for r in res_list]))),
                            "Arm_C_RMSE": float(np.sqrt(np.mean([r["err_c"] ** 2 for r in res_list]))),
                            "Arm_C_Unclipped_RMSE": float(np.sqrt(np.mean([r["err_c_unclipped"] ** 2 for r in res_list]))),
                            "Arm_C_Clip_Hit_Frac": float(np.mean([r["clip_c_any"] for r in res_list])),
                            "Arm_D_RMSE": float(np.sqrt(np.mean([r["err_d"] ** 2 for r in res_list]))),
                            "Arm_F_RMSE": float(np.sqrt(np.mean([r["err_f"] ** 2 for r in res_list]))),
                            "Arm_E_Oracle_RMSE": float(np.sqrt(np.mean([r["err_e"] ** 2 for r in res_list]))),
                        })
    df_sm = pd.DataFrame(sm_rows)
    df_sm.to_csv(os.path.join(RESULTS_DIR, "qpu_solo_vs_mux.csv"), index=False)
    print(f"[SAVED] qpu_solo_vs_mux.csv ({len(df_sm)} rows)")

    # Physical qubit layout summary (m6)
    solo_pub0 = b2_pay["pub_layouts"][0]["physical_qubits_all"]
    mux_pub0 = b2_pay["pub_layouts"][b2_pay["extra_meta"]["n_solo_pubs"]]["physical_qubits_all"]
    solo_unique = sorted({tuple(p["physical_qubits_all"]) for p in b2_pay["pub_layouts"][:b2_pay["extra_meta"]["n_solo_pubs"]]})
    diag["solo_vs_mux_layouts"] = {
        "job_id": b2_pay["job_id"],
        "quota_delta_s": b2_pay["quota_delta_s"],
        "quota_remaining_s": b2_pay["quota_after_s"],
        "solo_pub0_qubits": solo_pub0,
        "solo_unique_triples": [list(x) for x in solo_unique],
        "mux12_pub0_36qubits": mux_pub0,
    }

    # ------------------------------------------------------------------
    # 3. Combined N = 15 Depth-30 Confirmatory Analysis (10 original + 5 new 600..604)
    # ------------------------------------------------------------------
    # Load original 10 circuits shot bank (exactly as in analyze_existing_qpu_job.py)
    orig_bank = {}
    for rec in orig_pay["records"]:
        orig_bank[(int(rec["c_idx"]), rec["role"], int(rec["sample_idx"]), rec["map_name"], int(rec["j_level"]))] = (
            rrq.counts_to_expectation_outcomes(rec["counts"], n_qubits=3, observable="zzz")
        )
    _, _, orig_specs = aeq.reconstruct_keys_and_ideals()

    ext_specs = {}
    for idx, c_seed in enumerate(range(600, 605)):
        ops = rrq.generate_random_target_ops(3, 30, c_seed)
        y_tar, y_tr = rtq.enqueue_4map_depth30([], ops, ("depth30_ext", c_seed), S_pool=30, S_folded=15, J_max=3, rng_seed=2100 + idx)
        ext_specs[c_seed] = (y_tar, y_tr)

    methods_4 = ["plain", "zne_cnot", "geometric", "insertion_1d"]
    n15_sum_rows = []
    n15_stat_rows = []
    n5_holdout_rows = []
    strat_rows = []

    for rule_lbl, enf_dof in [("S>=5", False), ("DoF_Strict", True)]:
        for mode in ["Mode_I", "Mode_II"]:
            for b_idx, budget in enumerate([10000, 20000, 30000]):
                store = {
                    m: {k: np.zeros((15, seeds)) for k in ["u", "a", "c", "c_unclip", "clip_c", "d", "f", "e"]}
                    for m in methods_4
                }
                ext_601_meta = {m: [] for m in methods_4}
                for c_pos in range(15):
                    for s_idx in range(seeds):
                        seed_val = aeq.qpu_seed_for_circuit(c_pos, s_idx)
                        if c_pos < 10:
                            y_tar, y_tr = orig_specs[c_pos]
                            for m in methods_4:
                                rng = np.random.default_rng(seed_val)
                                r = aeq.evaluate_seed_all_arms(
                                    orig_bank, y_tr, y_tar, c_pos, m, budget, 1000, 3, mode, rng,
                                    min_S=5, enforce_dof=enf_dof,
                                )
                                store[m]["u"][c_pos, s_idx] = r["unmitigated"]
                                store[m]["a"][c_pos, s_idx] = r["arm_a"]
                                store[m]["c"][c_pos, s_idx] = r["arm_c"]
                                store[m]["c_unclip"][c_pos, s_idx] = r["arm_c_unclipped"]
                                store[m]["clip_c"][c_pos, s_idx] = r["arm_c_clip_hit"]
                                store[m]["d"][c_pos, s_idx] = r["arm_d"]
                                store[m]["f"][c_pos, s_idx] = r["arm_f"]
                                store[m]["e"][c_pos, s_idx] = r["arm_e"]
                        else:
                            c_seed = 600 + (c_pos - 10)
                            y_tar, y_tr = ext_specs[c_seed]
                            for m in methods_4:
                                rng = np.random.default_rng(seed_val)
                                r = evaluate_4map_circuit(
                                    b1_bank, y_tr, y_tar, ("depth30_ext", c_seed), m, budget, 1000, 3, mode, rng,
                                    min_S=5, enforce_dof=enf_dof,
                                )
                                store[m]["u"][c_pos, s_idx] = r["err_unmit"]
                                store[m]["a"][c_pos, s_idx] = r["err_a"]
                                store[m]["c"][c_pos, s_idx] = r["err_c"]
                                store[m]["c_unclip"][c_pos, s_idx] = r["err_c_unclipped"]
                                store[m]["clip_c"][c_pos, s_idx] = r["clip_c_any"]
                                store[m]["d"][c_pos, s_idx] = r["err_d"]
                                store[m]["f"][c_pos, s_idx] = r["err_f"]
                                store[m]["e"][c_pos, s_idx] = r["err_e"]
                                if c_seed == 601:
                                    w_sel = r["sel_c_w"]
                                    ext_601_meta[m].append((
                                        r["sel_c_S"], r["sel_c_J"], r["sel_c_lam"],
                                        float(w_sel[0]) if len(w_sel) > 0 else 0.0,
                                        float(w_sel[1]) if len(w_sel) > 1 else 0.0,
                                        float(r["pred_c_raw"]),
                                        float(r["clip_c_any"]),
                                    ))

                # Summarize unmitigated + 4 maps across N=15 circuits
                u_pt, u_lo, u_hi = rem.circuit_level_bootstrap_ci(store["plain"]["u"], "rmse")
                n15_sum_rows.append({
                    "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Feature_Map": "unmitigated", "N_circuits": 15,
                    "Arm_C_RMSE": u_pt, "Arm_C_RMSE_lo": u_lo, "Arm_C_RMSE_hi": u_hi,
                    "Arm_C_Unclipped_RMSE": u_pt, "Arm_C_Clip_Hit_Frac": 0.0,
                    "Arm_D_RMSE": u_pt, "Arm_D_RMSE_lo": u_lo, "Arm_D_RMSE_hi": u_hi,
                    "Arm_F_RMSE": u_pt, "Arm_F_RMSE_lo": u_lo, "Arm_F_RMSE_hi": u_hi,
                    "Arm_A_J2_RMSE": u_pt, "Arm_E_Oracle_RMSE": u_pt,
                })
                for m in methods_4:
                    lbl = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    c_pt, c_lo, c_hi = rem.circuit_level_bootstrap_ci(store[m]["c"], "rmse")
                    cu_pt, _, _ = rem.circuit_level_bootstrap_ci(store[m]["c_unclip"], "rmse")
                    d_pt, d_lo, d_hi = rem.circuit_level_bootstrap_ci(store[m]["d"], "rmse")
                    f_pt, f_lo, f_hi = rem.circuit_level_bootstrap_ci(store[m]["f"], "rmse")
                    a_pt, _, _ = rem.circuit_level_bootstrap_ci(store[m]["a"], "rmse")
                    e_pt, _, _ = rem.circuit_level_bootstrap_ci(store[m]["e"], "rmse")
                    n15_sum_rows.append({
                        "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Feature_Map": lbl, "N_circuits": 15,
                        "Arm_C_RMSE": c_pt, "Arm_C_RMSE_lo": c_lo, "Arm_C_RMSE_hi": c_hi,
                        "Arm_C_Unclipped_RMSE": cu_pt, "Arm_C_Clip_Hit_Frac": float(np.mean(store[m]["clip_c"])),
                        "Arm_D_RMSE": d_pt, "Arm_D_RMSE_lo": d_lo, "Arm_D_RMSE_hi": d_hi,
                        "Arm_F_RMSE": f_pt, "Arm_F_RMSE_lo": f_lo, "Arm_F_RMSE_hi": f_hi,
                        "Arm_A_J2_RMSE": a_pt, "Arm_E_Oracle_RMSE": e_pt,
                    })

                # Separate N=5 hold-out (seeds 600..604, indices 10..14): sign counts & effect sizes, NO p-values (R5)
                u_h = float(np.sqrt(np.mean(store["plain"]["u"][10:] ** 2)))
                n5_holdout_rows.append({
                    "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Feature_Map": "unmitigated",
                    "Arm_C_RMSE_N5": u_h, "Arm_F_RMSE_N5": u_h, "Plain_Wins_of_5_C": 0, "Mean_Delta_C": 0.0, "Cohens_d_C": 0.0,
                })
                p5_c = np.sqrt(np.mean(store["plain"]["c"][10:] ** 2, axis=1))
                for m in methods_4:
                    lbl = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                    f5_c = np.sqrt(np.mean(store[m]["c"][10:] ** 2, axis=1))
                    d5 = f5_c - p5_c
                    sd5 = float(np.std(d5, ddof=1))
                    n5_holdout_rows.append({
                        "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Feature_Map": lbl,
                        "Arm_C_RMSE_N5": float(np.sqrt(np.mean(f5_c ** 2))),
                        "Arm_F_RMSE_N5": float(np.sqrt(np.mean(store[m]["f"][10:] ** 2))),
                        "Plain_Wins_of_5_C": int(np.sum(p5_c < f5_c - 1e-12)),
                        "Mean_Delta_C": float(np.mean(d5)),
                        "Cohens_d_C": float(np.mean(d5) / sd5) if sd5 > 1e-12 else 0.0,
                    })

                for arm_lbl, k_arm in [("Arm_C", "c"), ("Arm_D", "d"), ("Arm_F", "f")]:
                    p_circ = np.sqrt(np.mean(store["plain"][k_arm] ** 2, axis=1))
                    for m in ["geometric", "zne_cnot", "insertion_1d"]:
                        f_circ = np.sqrt(np.mean(store[m][k_arm] ** 2, axis=1))
                        diff = f_circ - p_circ
                        w_stat, p_raw = (0.0, 1.0) if np.allclose(diff, 0.0) else wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                        n15_stat_rows.append({
                            "Min_S_Rule": rule_lbl, "Mode": mode, "Arm": arm_lbl, "Budget_B": budget, "Comparison": f"{m} vs Plain",
                            "N_circuits": 15, "Mean_Delta_RMSE": float(np.mean(diff)),
                            "Cohens_d_RMSE": float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 1e-12 else 0.0,
                            "W_Stat": float(w_stat), "p_raw": float(p_raw),
                        })

                # M3c Stratified summary (N=10 8-way mux, N=5 12-way mux, ext_601 alone, N=4 excl ext_601, N=15 pooled)
                strata = [
                    ("N10_orig_mux8", slice(0, 10), 10),
                    ("N5_ext_mux12", slice(10, 15), 5),
                    ("ext_601_only", slice(11, 12), 1),
                    ("N4_ext_excl_601", [10, 12, 13, 14], 4),
                    ("N15_pooled", slice(0, 15), 15),
                ]
                for s_name, s_idx_sel, n_c_str in strata:
                    u_str = float(np.sqrt(np.mean(store["plain"]["u"][s_idx_sel] ** 2)))
                    strat_rows.append({
                        "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Stratum": s_name,
                        "N_circuits": n_c_str, "Feature_Map": "unmitigated",
                        "Arm_C_RMSE": u_str, "Arm_F_RMSE": u_str, "Clip_Hit_Frac": 0.0,
                    })
                    for m in methods_4:
                        lbl = "Plain_matched" if (mode == "Mode_II" and m == "plain") else m
                        strat_rows.append({
                            "Min_S_Rule": rule_lbl, "Mode": mode, "Budget_B": budget, "Stratum": s_name,
                            "N_circuits": n_c_str, "Feature_Map": lbl,
                            "Arm_C_RMSE": float(np.sqrt(np.mean(store[m]["c"][s_idx_sel] ** 2))),
                            "Arm_F_RMSE": float(np.sqrt(np.mean(store[m]["f"][s_idx_sel] ** 2))),
                            "Clip_Hit_Frac": float(np.mean(store[m]["clip_c"][s_idx_sel])),
                        })
                if rule_lbl == "DoF_Strict" and mode == "Mode_I" and budget == 30000:
                    y_tar_601, _ = ext_specs[601]
                    raw_tr_601 = [float(np.mean(b1_bank[(("depth30_ext", 601), "train", i, "base", 1)])) for i in range(30)]
                    raw_tgt_601 = float(np.mean(b1_bank[(("depth30_ext", 601), "target", 0, "base", 1)]))
                    pl_meta = ext_601_meta["plain"]
                    zne_meta = ext_601_meta["zne_cnot"]
                    from collections import Counter
                    diag["ext_601_audit"] = {
                        "y_ideal": float(y_tar_601),
                        "raw_target": raw_tgt_601,
                        "train_noisy_min": float(min(raw_tr_601)),
                        "train_noisy_max": float(max(raw_tr_601)),
                        "outside_train_range": bool(raw_tgt_601 > max(raw_tr_601) or raw_tgt_601 < min(raw_tr_601)),
                        "plain_armC_30k_selected_lam_counts": {str(k): int(v) for k, v in Counter(x[2] for x in pl_meta).items()},
                        "plain_armC_30k_mean_w0": float(np.mean([x[3] for x in pl_meta])),
                        "plain_armC_30k_mean_w1": float(np.mean([x[4] for x in pl_meta])),
                        "plain_armC_30k_mean_pred_raw": float(np.mean([x[5] for x in pl_meta])),
                        "plain_armC_30k_clip_frac": float(np.mean([x[6] for x in pl_meta])),
                        "zne_armC_30k_selected_lam_counts": {str(k): int(v) for k, v in Counter(x[2] for x in zne_meta).items()},
                        "zne_armC_30k_clip_frac": float(np.mean([x[6] for x in zne_meta])),
                    }

    df_n15 = pd.DataFrame(n15_sum_rows)
    df_n15.to_csv(os.path.join(RESULTS_DIR, "qpu_confirmatory_n15_summary.csv"), index=False)
    df_n5_ho = pd.DataFrame(n5_holdout_rows)
    df_n5_ho.to_csv(os.path.join(RESULTS_DIR, "qpu_confirmatory_n5_holdout.csv"), index=False)
    df_n15_st = pd.DataFrame(n15_stat_rows)
    df_n15_st["p_Holm"] = np.nan
    for (rule_lbl, mode, arm), grp in df_n15_st.groupby(["Min_S_Rule", "Mode", "Arm"]):
        df_n15_st.loc[grp.index, "p_Holm"] = aeq.monotone_holm_bonferroni(grp["p_raw"].tolist())
    df_n15_st.to_csv(os.path.join(RESULTS_DIR, "qpu_confirmatory_n15_holm.csv"), index=False)
    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(os.path.join(RESULTS_DIR, "qpu_confirmatory_stratified_audit.csv"), index=False)
    print(f"[SAVED] qpu_confirmatory_n15_summary.csv, qpu_confirmatory_n5_holdout.csv, qpu_confirmatory_n15_holm.csv & qpu_confirmatory_stratified_audit.csv")

    diag["batch1_quota_delta_s"] = b1_pay["quota_delta_s"]
    diag["batch2_quota_delta_s"] = b2_pay["quota_delta_s"]
    diag["remaining_quota_after_all_s"] = b2_pay["quota_after_s"]
    diag_path = os.path.join(RESULTS_DIR, "qpu_targeted_audit_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diag, f, indent=2)
    print(f"[SAVED] {diag_path}")


if __name__ == "__main__":
    main()
