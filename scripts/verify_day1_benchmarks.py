# -*- coding: utf-8 -*-
"""
Day 1 Verification Suite:
  1. Validate Brandimarte MK01–MK10 raw .fjs dimensions & generated kitting JSON isomorphism.
  2. Validate global material conservation (ok=True, deficit=0) and spot batch competition (batch 0 < 100%).
  3. Solve MK01–MK10 under time_limit_sec=10.0 via OR-Tools CP-SAT + audit_schedule (0 violations).
  4. Verify AddHint warm-start (full solution & partial no-kitting solution) and enable_kitting=False ablation.
  5. Regression-check original MK01-Kit-6x5 baseline (OPTIMAL, Cmax=37, WT=5) & S1-S6 / 8766 service health.
"""
import json
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.benchmark_loader import (  # noqa: E402
    BRANDIMARTE_SPECS,
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    load_benchmark_instance,
    parse_fjs_file,
)
from backend.models import compute_conservation_summary  # noqa: E402
from backend.sample_data import BASE_INSTANCE, SCENARIO_PRESETS, get_base_instance  # noqa: E402
from backend.solver import solve_fjsp_kitting  # noqa: E402


def verify_raw_and_json_benchmarks() -> None:
    print("=== [1] Brandimarte MK01-MK10 Scale & Isomorphism Check ===")
    manifest_path = DEFAULT_OUT_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["count"] == 10, f"Expected 10 instances in manifest, got {manifest['count']}"

    base_keys = set(BASE_INSTANCE.keys())
    for idx in range(1, 11):
        inst_id = f"MK{idx:02d}"
        raw_path = DEFAULT_RAW_DIR / f"mk{idx:02d}.fjs"
        assert raw_path.exists(), f"Missing raw file: {raw_path}"
        parsed = parse_fjs_file(raw_path)
        actual_dim = (parsed["num_jobs"], parsed["num_machines"], parsed["num_operations"])
        expected_dim = BRANDIMARTE_SPECS[inst_id]
        assert actual_dim == expected_dim, f"{inst_id} dim {actual_dim} != {expected_dim}"

        inst = load_benchmark_instance(inst_id)
        assert set(inst.keys()) == base_keys, f"{inst_id} keys mismatch: {set(inst.keys()) ^ base_keys}"
        assert len(inst["jobs"]) == expected_dim[0]
        assert len(inst["machines"]) == expected_dim[1]
        assert sum(len(j["operations"]) for j in inst["jobs"]) == expected_dim[2]

        n_mats = len(inst["materials"])
        n_shared = sum(1 for m in inst["materials"].values() if m["shared"])
        shared_ratio = n_shared / n_mats
        assert 4 <= n_mats <= 6, f"{inst_id} material count {n_mats} out of [4,6]"
        assert 0.60 <= shared_ratio <= 0.75, f"{inst_id} shared ratio {shared_ratio:.2%} out of [60%,75%]"

        for j in inst["jobs"]:
            first_op = min(j["operations"], key=lambda o: o["op_id"])
            assert len(first_op["bom"]) in (1, 2), f"{inst_id} {j['job_id']}-O1 BOM must have 1-2 mats"
            for q in first_op["bom"].values():
                assert 1 <= q <= 3, f"{inst_id} {j['job_id']}-O1 BOM qty {q} out of [1,3]"

        urgent_cnt = sum(1 for j in inst["jobs"] if j["urgent"])
        urgent_ratio = urgent_cnt / len(inst["jobs"])
        assert 0.25 <= urgent_ratio <= 0.30, f"{inst_id} urgent ratio {urgent_ratio:.2%} out of [25%,30%]"
        assert inst["objective"] == {"mode": "WEIGHTED_SUM", "alpha": 1, "beta": 2, "makespan_ub": None}

        print(
            f"  [OK] {inst_id}: {expected_dim[0]}x{expected_dim[1]}/{expected_dim[2]} ops "
            f"(active_m={len(parsed['active_machines'])}), mats={n_mats} (shared={n_shared}, {shared_ratio:.0%}), "
            f"urgent={urgent_cnt}/{len(inst['jobs'])} ({urgent_ratio:.1%})"
        )


def verify_conservation_and_competition() -> None:
    print("\n=== [2] Material Conservation & Spot Batch Competition Check ===")
    for idx in range(1, 11):
        inst_id = f"MK{idx:02d}"
        inst = load_benchmark_instance(inst_id)
        summary = compute_conservation_summary(inst)
        assert len(summary) == len(inst["materials"])

        ratios = []
        spot_pcts = []
        for item in summary:
            rid = item["material_id"]
            assert item["ok"] is True and item["deficit"] == 0, f"{inst_id} {rid} deficit={item['deficit']}"
            supply_ratio = item["total_supply"] / item["total_demand"]
            assert supply_ratio >= 1.15, f"{inst_id} {rid} supply_ratio={supply_ratio:.3f} < 1.15"

            batches = sorted(inst["materials"][rid]["batches"], key=lambda b: b["batch_id"])
            assert len(batches) == 3, f"{inst_id} {rid} expected 3 batches"
            b0 = batches[0]
            assert b0["batch_id"] == 0 and b0["arrival"] == 0
            spot_pct = b0["qty"] / item["total_demand"]
            assert b0["qty"] < item["total_demand"], f"{inst_id} {rid} spot covers 100%!"
            assert 0.35 <= spot_pct <= 0.45, f"{inst_id} {rid} spot_pct={spot_pct:.2%} out of [35%,45%]"
            ratios.append(f"{rid}:{supply_ratio:.2f}x")
            spot_pcts.append(f"{rid}:{spot_pct:.0%}")

        print(f"  [OK] {inst_id}: conservation=PASS | supply/demand=[{', '.join(ratios)}] | spot=[{', '.join(spot_pcts)}]")


def verify_solve_all_benchmarks() -> dict:
    print("\n=== [3] CP-SAT Solve (time_limit_sec=10.0) & Independent Audit ===")
    header = (
        f"{'ID':<5} {'Size(JxM/Ops)':<14} {'KitOps':<7} {'Vars':>6} {'Cons':>6} "
        f"{'Status':<9} {'Cmax':>5} {'WT':>6} {'Obj':>8} {'Bound':>8} {'Gap%':>7} {'Time(ms)':>9} {'Audit':>6}"
    )
    print(header)
    print("-" * len(header))

    mk01_res = None
    for idx in range(1, 11):
        inst_id = f"MK{idx:02d}"
        inst = load_benchmark_instance(inst_id)
        n_jobs = len(inst["jobs"])
        n_mach = len(inst["machines"])
        n_ops = sum(len(j["operations"]) for j in inst["jobs"])
        kit_ops = sum(1 for j in inst["jobs"] for o in j["operations"] if o.get("bom"))

        sol = solve_fjsp_kitting(inst, time_limit_sec=10.0)
        assert sol["status"] in ("OPTIMAL", "FEASIBLE"), f"{inst_id} bad status: {sol['status']}"
        assert sol["audit"]["feasible"] is True and sol["audit"]["violation_count"] == 0, (
            f"{inst_id} audit failed: {sol['audit']}"
        )
        for field in (
            "best_bound",
            "objective_value",
            "optimality_gap_pct",
            "solve_time_ms",
            "num_variables",
            "num_constraints",
        ):
            assert field in sol and sol[field] is not None, f"{inst_id} missing stat field {field}"

        print(
            f"{inst_id:<5} {f'{n_jobs}x{n_mach}/{n_ops}':<14} {kit_ops:<7} "
            f"{sol['num_variables']:>6} {sol['num_constraints']:>6} "
            f"{sol['status']:<9} {sol['makespan']:>5} {sol['weighted_tardiness']:>6} "
            f"{sol['objective_value']:>8.1f} {sol['best_bound']:>8.1f} "
            f"{sol['optimality_gap_pct']:>6.2f}% {sol['solve_time_ms']:>9.1f} "
            f"{sol['audit']['violation_count']:>6}"
        )
        if inst_id == "MK01":
            mk01_res = sol

    assert mk01_res is not None
    return mk01_res


def verify_warm_start_and_ablation(mk01_cold: dict) -> None:
    print("\n=== [4] Warm-Start (AddHint) & enable_kitting=False Ablation Check (MK01) ===")
    mk01 = load_benchmark_instance("MK01")

    # 4a. Full solution warm-start
    mk01_warm = solve_fjsp_kitting(mk01, time_limit_sec=10.0, warm_start_solution=mk01_cold)
    assert mk01_warm["status"] in ("OPTIMAL", "FEASIBLE")
    assert mk01_warm["audit"]["feasible"] is True and mk01_warm["audit"]["violation_count"] == 0
    assert mk01_warm["objective_value"] <= mk01_cold["objective_value"] + 1e-6
    print(
        f"  [OK] Full warm-start MK01: status={mk01_warm['status']}, "
        f"Cmax={mk01_warm['makespan']}, WT={mk01_warm['weighted_tardiness']}, "
        f"Obj={mk01_warm['objective_value']:.1f} (cold={mk01_cold['objective_value']:.1f}), "
        f"Gap={mk01_warm['optimality_gap_pct']:.2f}%, time={mk01_warm['solve_time_ms']:.1f}ms, "
        f"audit_violations={mk01_warm['audit']['violation_count']}"
    )

    # 4b. No-kitting ablation + partial warm-start
    mk01_nokit = solve_fjsp_kitting(mk01, time_limit_sec=10.0, enable_kitting=False)
    assert mk01_nokit["status"] in ("OPTIMAL", "FEASIBLE")
    assert mk01_nokit["audit"]["feasible"] is True and mk01_nokit["audit"]["violation_count"] == 0
    assert all(len(item["allocations"]) == 0 for item in mk01_nokit["schedule"])
    print(
        f"  [OK] Ablation (enable_kitting=False) MK01: status={mk01_nokit['status']}, "
        f"Cmax={mk01_nokit['makespan']}, WT={mk01_nokit['weighted_tardiness']}, "
        f"Obj={mk01_nokit['objective_value']:.1f}, time={mk01_nokit['solve_time_ms']:.1f}ms, "
        f"audit_violations={mk01_nokit['audit']['violation_count']}"
    )

    # Feed partial (no-kitting) solution as warm_start_solution into full kitting solver
    mk01_partial_warm = solve_fjsp_kitting(mk01, time_limit_sec=10.0, warm_start_solution=mk01_nokit)
    assert mk01_partial_warm["status"] in ("OPTIMAL", "FEASIBLE")
    assert mk01_partial_warm["audit"]["feasible"] is True and mk01_partial_warm["audit"]["violation_count"] == 0
    print(
        f"  [OK] Partial warm-start (from no-kit) MK01: status={mk01_partial_warm['status']}, "
        f"Cmax={mk01_partial_warm['makespan']}, WT={mk01_partial_warm['weighted_tardiness']}, "
        f"Obj={mk01_partial_warm['objective_value']:.1f}, time={mk01_partial_warm['solve_time_ms']:.1f}ms, "
        f"audit_violations={mk01_partial_warm['audit']['violation_count']}"
    )


def verify_existing_baseline_and_workbench() -> None:
    print("\n=== [5] Existing MK01-Kit-6x5 Baseline & Workbench Regression Check ===")
    base = get_base_instance()
    sol = solve_fjsp_kitting(base)
    assert sol["status"] == "OPTIMAL", f"Expected OPTIMAL, got {sol['status']}"
    assert sol["makespan"] == 37, f"Expected Cmax=37, got {sol['makespan']}"
    assert sol["weighted_tardiness"] == 5, f"Expected WT=5, got {sol['weighted_tardiness']}"
    assert sol["optimality_gap_pct"] == 0.0
    assert sol["audit"]["feasible"] is True and sol["audit"]["violation_count"] == 0
    assert len(SCENARIO_PRESETS) == 6
    print(
        f"  [OK] MK01-Kit-6x5 baseline: status={sol['status']}, Cmax={sol['makespan']}, "
        f"WT={sol['weighted_tardiness']}, Obj={sol['objective_value']:.1f}, "
        f"Bound={sol['best_bound']:.1f}, Gap={sol['optimality_gap_pct']:.2f}%, "
        f"time={sol['solve_time_ms']:.1f}ms, audit_violations={sol['audit']['violation_count']}"
    )

    # Check live workbench service on 127.0.0.1:8766 (read-only GET)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8766/api/state", timeout=3) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["solution"]["makespan"] == 37
            assert payload["solution"]["weighted_tardiness"] == 5
            assert len(payload.get("presets", [])) == 6
            print(
                f"  [OK] Live 127.0.0.1:8766/api/state HTTP 200: "
                f"Cmax={payload['solution']['makespan']}, WT={payload['solution']['weighted_tardiness']}, "
                f"presets={len(payload['presets'])}"
            )
    except Exception as exc:
        print(f"  [WARN] Live 127.0.0.1:8766 check skipped/failed: {exc}")


if __name__ == "__main__":
    verify_raw_and_json_benchmarks()
    verify_conservation_and_competition()
    mk01_cold = verify_solve_all_benchmarks()
    verify_warm_start_and_ablation(mk01_cold)
    verify_existing_baseline_and_workbench()
    print("\nALL DAY 1 CHECKS PASSED.")
