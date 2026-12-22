#!/usr/bin/env python3
"""
Bounded Hardware Checks on IBM ibm_marrakesh (Addressing M6, M9, m5, m6)
========================================================================
Batch 1 (qft_interior_and_ext, 12-way mux):
  - Structured interior circuit: 21-gate QFT + RY(0.95) on q0, ideal <ZZZ> = 0.5817 in (-0.8, 0.8) (M9)
  - 5 new independent depth-30 circuits (seeds 600..604, N=10 -> N=15 confirmatory) (M6)
Batch 2 (solo_vs_mux, solo vs 12-way mux):
  - Depth-30 circuit seed=500 executed both SOLO (max_multiplex=1) and 12-way MUX (max_multiplex=12)
  - Logs exact physical qubit placements from transpiled ISA layouts (m6)

NEVER runs on real hardware without --real_qpu and strict quota safety buffer (>50% of 292s retained).
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import List, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_remaining_qpu_benchmarks as rrq  # noqa: E402


def get_remaining_seconds(service: QiskitRuntimeService) -> float:
    usage = service.usage()
    if isinstance(usage, dict):
        if "usage_remaining_seconds" in usage:
            return float(usage["usage_remaining_seconds"])
        if "usage_limit_seconds" in usage and "usage_consumed_seconds" in usage:
            return float(usage["usage_limit_seconds"]) - float(usage["usage_consumed_seconds"])
    return -1.0


def build_qft_interior_ops() -> List[Tuple[str, List[int], float]]:
    # Verified 21-gate QFT (ideal <ZZZ>=+1) followed by RY(0.95) on q0 -> ideal <ZZZ> = cos(0.95) = 0.581683
    return rrq.generate_qft_21gate_ops() + [("ry", [0], 0.95)]


def enqueue_4map_depth30(sub_items: list, ops: list, tag: tuple, S_pool: int = 30, S_folded: int = 15, J_max: int = 3, rng_seed: int = 2000):
    rng = np.random.default_rng(rng_seed)
    y_tar = rrq.compute_ideal_zzz(ops, 3)
    tr_ops = [rrq.sample_clifford_circuit_ops(ops, rng, keep_fraction=0.20) for _ in range(S_pool)]
    y_tr = [rrq.compute_ideal_zzz(c, 3) for c in tr_ops]

    for s in range(S_pool):
        sub_items.append((rrq.build_folded_circuit(tr_ops[s], "base", 1, 3), (tag, "train", s, "base", 1, 3, "zzz")))
    for s in range(S_folded):
        for m in ("zne_cnot", "geometric", "insertion_1d"):
            for j in range(2, J_max + 1):
                sub_items.append((rrq.build_folded_circuit(tr_ops[s], m, j, 3), (tag, "train", s, m, j, 3, "zzz")))
    for r in range(J_max):
        sub_items.append((rrq.build_folded_circuit(ops, "base", 1, 3), (tag, "target", r, "base", 1, 3, "zzz")))
    for m in ("zne_cnot", "geometric", "insertion_1d"):
        for j in range(2, J_max + 1):
            sub_items.append((rrq.build_folded_circuit(ops, m, j, 3), (tag, "target", 0, m, j, 3, "zzz")))
    return y_tar, y_tr


def execute_and_archive(
    batch_name: str,
    packed_circuits: list,
    chunk_metadata: list,
    extra_meta: dict,
    use_real_qpu: bool,
    shots: int = 1000,
    min_remaining_guard: float = 175.0,
):
    results_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    service = None
    rem_before = None
    if use_real_qpu:
        service = QiskitRuntimeService()
        rem_before = get_remaining_seconds(service)
        print(f"[QUOTA CHECK BEFORE {batch_name}] remaining_seconds = {rem_before:.1f}s (guard >= {min_remaining_guard:.1f}s)")
        if rem_before >= 0 and rem_before < min_remaining_guard:
            raise SystemExit(f"ABORTED {batch_name}: remaining_seconds {rem_before:.1f}s < guard {min_remaining_guard:.1f}s")
        backend = service.backend("ibm_marrakesh")
        backend_label = "ibm_marrakesh"
    else:
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
        backend = FakeSherbrooke()
        sim_backend = AerSimulator(method="matrix_product_state")
        backend_label = "AerSimulator_MPS_dry_run"

    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_circuits = [pm.run(qc) for qc in packed_circuits]

    # Log physical qubit layouts for every transpiled composite PUB (m6)
    pub_layouts = []
    for p_idx, isa_qc in enumerate(isa_circuits):
        try:
            phys = [int(q) for q in isa_qc.layout.final_index_layout(filter_ancillas=True)] if isa_qc.layout else []
        except Exception:
            phys = []
        slots = []
        offset = 0
        for key, nq, creg in chunk_metadata[p_idx]:
            slots.append({
                "tag": list(key[0]),
                "role": key[1],
                "s_idx": int(key[2]),
                "map_name": key[3],
                "j_level": int(key[4]),
                "physical_qubits": phys[offset : offset + nq] if len(phys) >= offset + nq else [],
            })
            offset += nq
        pub_layouts.append({"pub_idx": p_idx, "num_slots": len(slots), "physical_qubits_all": phys, "slots_sample": slots[:3]})

    t0 = time.time()
    if use_real_qpu:
        sampler = Sampler(mode=backend)
        sampler.options.default_shots = shots
        job = sampler.run(isa_circuits)
        job_id = job.job_id()
        print(f"[SUBMITTED] {batch_name} -> Job ID: {job_id} ({len(isa_circuits)} PUBs, {shots} shots)")
        result = job.result()
        rem_after = get_remaining_seconds(service)
        delta_s = (rem_before - rem_after) if (rem_before is not None and rem_after is not None) else None
        print(f"[DONE] {job_id} in {time.time() - t0:.1f}s wall; QPU quota delta = {delta_s}s, remaining = {rem_after:.1f}s")
    else:
        job_id = f"dryrun_{batch_name}"
        sim_res = sim_backend.run([qc for qc in packed_circuits], shots=shots).result()
        rem_after = None
        delta_s = 0.0
        print(f"[DRY RUN COMPLETE] {batch_name}: {len(isa_circuits)} PUBs in {time.time() - t0:.1f}s")

    raw_records = []
    for pub_idx, meta_list in enumerate(chunk_metadata):
        if use_real_qpu:
            pub_data = result[pub_idx].data
        else:
            all_counts = sim_res.get_counts(pub_idx)
        for slot_i, (key, nq, reg_name) in enumerate(meta_list):
            if use_real_qpu:
                counts = getattr(pub_data, reg_name).get_counts()
            else:
                # extract bit slice for c{slot_i} (most-significant/leftmost register is last creg in Qiskit counts string)
                # wait: Aer get_counts() separates classical registers with spaces in reverse order!
                sub_counts = {}
                rev_slot = len(meta_list) - 1 - slot_i
                for bstr, cnt in all_counts.items():
                    parts = bstr.split(" ")
                    bits = parts[rev_slot] if len(parts) == len(meta_list) else bstr.replace(" ", "")
                    sub_counts[bits] = sub_counts.get(bits, 0) + cnt
                counts = sub_counts

            raw_records.append({
                "tag": list(key[0]),
                "role": key[1],
                "s_idx": int(key[2]),
                "map_name": key[3],
                "j_level": int(key[4]),
                "n_qubits": int(key[5]),
                "obs": key[6],
                "counts": counts,
            })

    suffix = f"{batch_name}_{job_id}" if use_real_qpu else f"dryrun_{batch_name}"
    out_path = os.path.join(results_dir, f"qpu_raw_{suffix}.json")
    payload = {
        "job_id": job_id,
        "batch": batch_name,
        "backend": backend_label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sampler_options": {
            "default_shots": shots,
            "optimization_level": 1,
            "dynamical_decoupling_enabled": False,
            "twirling_enabled": False,
            "readout_mitigation_enabled": False,
        },
        "quota_before_s": rem_before,
        "quota_after_s": rem_after,
        "quota_delta_s": delta_s,
        "num_pubs": len(isa_circuits),
        "total_subcircuits": len(raw_records),
        "shots": shots,
        "extra_meta": extra_meta,
        "pub_layouts": pub_layouts,
        "records": raw_records,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"[SAVED] {out_path} ({len(isa_circuits)} PUBs, {len(raw_records)} subcircuits)")
    return out_path, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["qft_interior_and_ext", "solo_vs_mux", "all"], default="all")
    parser.add_argument("--real_qpu", action="store_true")
    parser.add_argument("--shots", type=int, default=1000)
    args = parser.parse_args()

    if args.batch in ("qft_interior_and_ext", "all"):
        sub_items = []
        meta = {"suites": {}}
        # Suite 1: Structured Interior QFT + RY(0.95), ideal <ZZZ> = 0.5817 in (-0.8, 0.8)
        qft_int_ops = build_qft_interior_ops()
        y_qft, y_qft_tr = rrq.enqueue_target_pool(
            sub_items, qft_int_ops, 3, ("qft_interior", 0), "zzz",
            S_pool=30, S_folded_pool=15, J_max=3, rng_seed=3200,
        )
        assert -0.8 < y_qft < 0.8, f"Interior ideal check failed: {y_qft}"
        meta["suites"]["qft_interior"] = {"y_tar": y_qft, "rng_seed": 3200, "S_pool": 30, "S_folded": 15}

        # Suite 2: 5 new independent depth-30 circuits (seeds 600..604) to expand N=10 -> N=15
        ext_specs = {}
        for idx, c_seed in enumerate(range(600, 605)):
            ops = rrq.generate_random_target_ops(3, 30, c_seed)
            y_tar, _ = enqueue_4map_depth30(
                sub_items, ops, ("depth30_ext", c_seed),
                S_pool=30, S_folded=15, J_max=3, rng_seed=2100 + idx,
            )
            ext_specs[str(c_seed)] = {"y_tar": y_tar, "rng_seed": 2100 + idx}
        meta["suites"]["depth30_ext"] = ext_specs

        packed, chunk_meta = rrq.pack_multiplexed_circuits_variable_width(
            sub_items, max_packed_qubits=36, max_multiplex=12
        )
        print(f"[BATCH 1] qft_interior_and_ext: {len(sub_items)} sub-circuits -> {len(packed)} PUBs (12-way mux)")
        execute_and_archive("qft_interior_and_ext", packed, chunk_meta, meta, args.real_qpu, args.shots, min_remaining_guard=180.0)

    if args.batch in ("solo_vs_mux", "all"):
        ops_c0 = rrq.generate_random_target_ops(3, 30, 500)
        solo_items = []
        y_tar, _ = enqueue_4map_depth30(solo_items, ops_c0, ("solo", 500), S_pool=30, S_folded=15, J_max=3, rng_seed=2000)
        mux_items = []
        enqueue_4map_depth30(mux_items, ops_c0, ("mux12", 500), S_pool=30, S_folded=15, J_max=3, rng_seed=2000)

        p_solo, m_solo = rrq.pack_multiplexed_circuits_variable_width(solo_items, max_packed_qubits=3, max_multiplex=1)
        p_mux, m_mux = rrq.pack_multiplexed_circuits_variable_width(mux_items, max_packed_qubits=36, max_multiplex=12)
        packed = p_solo + p_mux
        chunk_meta = m_solo + m_mux
        meta = {"circuit_seed": 500, "rng_seed": 2000, "y_tar": y_tar, "n_solo_pubs": len(p_solo), "n_mux12_pubs": len(p_mux)}
        print(f"[BATCH 2] solo_vs_mux: {len(p_solo)} solo PUBs + {len(p_mux)} mux12 PUBs = {len(packed)} total PUBs")
        execute_and_archive("solo_vs_mux", packed, chunk_meta, meta, args.real_qpu, args.shots, min_remaining_guard=175.0)


if __name__ == "__main__":
    main()
