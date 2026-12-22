#!/usr/bin/env python3
"""
Phase 1 Pre-flight Check for IBM Quantum Runtime:
- Loads saved QiskitRuntimeService() credentials without printing tokens
- Queries service.usage() for remaining Open Plan QPU runtime
- Checks ibm_marrakesh availability (fallback to least_busy >=100 qubits if offline)
- Extracts live calibration snapshot (2Q gate error, readout error, T1, T2)
- Saves snapshot to 02_novel_contribution/qpu/results/qpu_calibration_snapshot.json
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService


def safe_median(vals):
    clean = [float(v) for v in vals if v is not None and np.isfinite(v) and v > 0]
    return float(np.median(clean)) if clean else None


def main():
    service = QiskitRuntimeService()
    usage = service.usage()
    print("[USAGE]", json.dumps(usage, default=str))

    # Determine remaining seconds
    rem_sec = None
    if isinstance(usage, dict):
        if "usage_remaining_seconds" in usage:
            rem_sec = float(usage["usage_remaining_seconds"])
        elif "usage_limit_seconds" in usage and "usage_consumed_seconds" in usage:
            rem_sec = float(usage["usage_limit_seconds"]) - float(usage["usage_consumed_seconds"])
        elif "byInstance" in usage and isinstance(usage["byInstance"], list) and usage["byInstance"]:
            inst = usage["byInstance"][0]
            if "quota_seconds" in inst and "usage_seconds" in inst:
                rem_sec = float(inst["quota_seconds"]) - float(inst["usage_seconds"])

    # Backend check
    try:
        backend = service.backend("ibm_marrakesh")
        status = backend.status()
        if not status.operational:
            raise RuntimeError(f"ibm_marrakesh not operational: {status.status_msg}")
    except Exception as e:
        print(f"[FALLBACK] ibm_marrakesh unavailable ({e}); querying least_busy >=100 qubits...")
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=100)
        status = backend.status()

    cfg = backend.configuration()
    proc_family = None
    if hasattr(cfg, "processor_type") and isinstance(cfg.processor_type, dict):
        proc_family = f"{cfg.processor_type.get('family', '')} r{cfg.processor_type.get('revision', '')}".strip()

    props = backend.properties()
    t1_us = []
    t2_us = []
    ro_errs = []
    for q in range(backend.num_qubits):
        try:
            t1_val = props.t1(q)
            if t1_val is not None:
                t1_us.append(t1_val * 1e6)
        except Exception:
            pass
        try:
            t2_val = props.t2(q)
            if t2_val is not None:
                t2_us.append(t2_val * 1e6)
        except Exception:
            pass
        try:
            ro_val = props.readout_error(q)
            if ro_val is not None:
                ro_errs.append(ro_val)
        except Exception:
            pass

    two_q_errs = []
    two_q_gate_name = None
    if props is not None:
        for gate in props.gates:
            if len(gate.qubits) == 2:
                if two_q_gate_name is None:
                    two_q_gate_name = gate.gate
                for param in gate.parameters:
                    if param.name == "gate_error":
                        two_q_errs.append(param.value)

    snapshot = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend_name": backend.name,
        "processor_family": proc_family or "Unknown",
        "num_qubits": int(backend.num_qubits),
        "operational": bool(status.operational),
        "pending_jobs": int(status.pending_jobs),
        "two_qubit_gate_name": two_q_gate_name or "cz/ecr",
        "median_2q_error": safe_median(two_q_errs),
        "median_readout_error": safe_median(ro_errs),
        "median_t1_us": safe_median(t1_us),
        "median_t2_us": safe_median(t2_us),
        "usage_summary": usage,
        "remaining_seconds": rem_sec,
    }

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "qpu_calibration_snapshot.json")
    with open(out_path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)

    print(f"[SNAPSHOT SAVED] {out_path}")
    print(json.dumps(snapshot, indent=2, default=str))

    if rem_sec is not None and rem_sec < 60.0:
        raise SystemExit(f"INSUFFICIENT QUOTA: {rem_sec:.1f}s < 60s required.")


if __name__ == "__main__":
    main()
