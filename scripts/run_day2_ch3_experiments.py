# -*- coding: utf-8 -*-
"""
Day 2 Chapter 3 Batch Experiments:
  - Experiment A: Solver Comparison across MK01–MK10
      FIFO vs SPT vs MILP (60s) vs CP-SAT Cold (60s) vs CP-SAT WarmStart (60s)
      -> experiments/day2_ch3/table1_solver_comparison.{csv,md}
  - Experiment B: Kitting Constraint Ablation across MK01–MK10
      No-Kitting Ideal LB (enable_kitting=False) vs NoKit-Shift vs Joint-Kitting (CP-SAT WarmStart)
      -> experiments/day2_ch3/table2_kitting_ablation.{csv,md}
  - Experiment C: Pareto Frontier Sampling on MK01 & MK04 (10s/point)
      -> experiments/day2_ch3/pareto_mk01_mk04.json
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.baselines import (  # noqa: E402
    solve_fifo_kitting,
    solve_milp_kitting,
    solve_no_kitting_then_shift,
    solve_spt_kitting,
)
from backend.benchmark_loader import load_benchmark_instance  # noqa: E402
from backend.solver import compute_pareto_frontier, solve_fjsp_kitting  # noqa: E402

OUT_DIR = PROJECT_ROOT / "experiments" / "day2_ch3"
INSTANCE_IDS = [f"MK{i:02d}" for i in range(1, 11)]

METHOD_ORDER = [
    ("FIFO", "fifo"),
    ("SPT", "spt"),
    ("MILP (60s)", "milp"),
    ("CP-SAT Cold (60s)", "cpsat_cold"),
    ("CP-SAT WarmStart (60s)", "cpsat_warm"),
]


def _slim_record(res: Dict[str, Any]) -> Dict[str, Any]:
    """Keep full scalar metrics, job_metrics, and audit; omit verbose schedule list."""
    keys = (
        "status",
        "engine",
        "solve_time_ms",
        "makespan",
        "weighted_tardiness",
        "objective_value",
        "best_bound",
        "optimality_gap_pct",
        "num_variables",
        "num_constraints",
        "audit",
        "no_kitting_solve_time_ms",
        "shift_time_ms",
    )
    out = {k: res.get(k) for k in keys if k in res}
    return out


def _fmt_int(val: Optional[Any]) -> str:
    return "-" if val is None else str(int(val))


def _fmt_obj(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{val:.1f}" if abs(val - round(val)) > 1e-6 else f"{int(round(val))}"


def _fmt_gap(val: Optional[float]) -> str:
    return "-" if val is None else f"{val:.2f}%"


def _fmt_ms(val: Optional[float]) -> str:
    return "-" if val is None else f"{val:.1f}"


def _fmt_audit(res: Dict[str, Any]) -> str:
    if res.get("status") not in ("OPTIMAL", "FEASIBLE"):
        return "-"
    return str(res["audit"]["violation_count"])


def _write_table1(records: List[Dict[str, Any]], time_limit_sec: float) -> None:
    csv_path = OUT_DIR / "table1_solver_comparison.csv"
    md_path = OUT_DIR / "table1_solver_comparison.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance_id",
            "size",
            "method",
            "status",
            "makespan",
            "weighted_tardiness",
            "objective_value",
            "best_bound",
            "optimality_gap_pct",
            "solve_time_ms",
            "audit_violations",
        ])
        for rec in records:
            inst_id = rec["instance_id"]
            size_str = f"{rec['num_jobs']}x{rec['num_machines']}/{rec['num_operations']}"
            for label, key in METHOD_ORDER:
                r = rec["methods"][key]
                has_sol = r.get("status") in ("OPTIMAL", "FEASIBLE")
                writer.writerow([
                    inst_id,
                    size_str,
                    label,
                    r.get("status"),
                    r.get("makespan") if has_sol else "-",
                    r.get("weighted_tardiness") if has_sol else "-",
                    _fmt_obj(r.get("objective_value")) if has_sol else "-",
                    _fmt_obj(r.get("best_bound")) if (has_sol and r.get("best_bound") is not None) else "-",
                    f"{r['optimality_gap_pct']:.2f}" if (has_sol and r.get("optimality_gap_pct") is not None) else "-",
                    f"{r['solve_time_ms']:.1f}" if r.get("solve_time_ms") is not None else "-",
                    r["audit"]["violation_count"] if has_sol else "-",
                ])

    lines: List[str] = [
        "# 实验 A：第 3 章求解方法横向对比（Brandimarte MK01–MK10 多物料齐套基准）",
        "",
        f"- 时限设置：精确方法（MILP / CP-SAT Cold / CP-SAT WarmStart）单算例上限 `{time_limit_sec:.1f}s`；启发式（FIFO / SPT）无时限直接构造；目标函数 `Obj = Cmax + 2 * WT`。",
        "- 说明：`-` 表示该算法在规定时限内未求得可行解（`UNKNOWN`）或纯启发式无对偶下界。",
        "",
        "## 1. 全量明细对比表",
        "",
        "| 算例 | 规模 (J×M/Ops) | 求解方法 | 状态 | Cmax | WT | Obj | Bound | Gap% | Time (ms) | Audit违规 |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in records:
        inst_id = rec["instance_id"]
        size_str = f"{rec['num_jobs']}×{rec['num_machines']}/{rec['num_operations']}"
        for label, key in METHOD_ORDER:
            r = rec["methods"][key]
            has_sol = r.get("status") in ("OPTIMAL", "FEASIBLE")
            lines.append(
                f"| {inst_id} | {size_str} | {label} | {r.get('status', '-')} | "
                f"{_fmt_int(r.get('makespan')) if has_sol else '-'} | "
                f"{_fmt_int(r.get('weighted_tardiness')) if has_sol else '-'} | "
                f"{_fmt_obj(r.get('objective_value')) if has_sol else '-'} | "
                f"{_fmt_obj(r.get('best_bound')) if has_sol else '-'} | "
                f"{_fmt_gap(r.get('optimality_gap_pct')) if has_sol else '-'} | "
                f"{_fmt_ms(r.get('solve_time_ms'))} | "
                f"{_fmt_audit(r)} |"
            )

    # Compact per-instance Obj side-by-side + relative improvement of CP-SAT WarmStart
    lines.extend([
        "",
        "## 2. 目标值 Obj 横向矩阵与 CP-SAT WarmStart 改进率",
        "",
        "| 算例 | FIFO Obj | SPT Obj | MILP Obj | CP-SAT Cold Obj | CP-SAT Warm Obj | vs FIFO 改进% | vs SPT 改进% | vs MILP 改进% | vs Cold 改进% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    imp_fifo, imp_spt, imp_milp, imp_cold = [], [], [], []
    for rec in records:
        m = rec["methods"]
        w_obj = m["cpsat_warm"].get("objective_value")
        f_obj = m["fifo"].get("objective_value")
        s_obj = m["spt"].get("objective_value")
        milp_ok = m["milp"].get("status") in ("OPTIMAL", "FEASIBLE")
        mi_obj = m["milp"].get("objective_value") if milp_ok else None
        c_obj = m["cpsat_cold"].get("objective_value")

        def pct_imp(base_val: Optional[float], target_val: Optional[float]) -> str:
            if base_val is None or target_val is None or base_val <= 0:
                return "-"
            return f"{(base_val - target_val) / base_val * 100.0:.2f}%"

        if f_obj and w_obj is not None:
            imp_fifo.append((f_obj - w_obj) / f_obj * 100.0)
        if s_obj and w_obj is not None:
            imp_spt.append((s_obj - w_obj) / s_obj * 100.0)
        if mi_obj and w_obj is not None:
            imp_milp.append((mi_obj - w_obj) / mi_obj * 100.0)
        if c_obj and w_obj is not None:
            imp_cold.append((c_obj - w_obj) / c_obj * 100.0)

        lines.append(
            f"| {rec['instance_id']} | {_fmt_obj(f_obj)} | {_fmt_obj(s_obj)} | "
            f"{_fmt_obj(mi_obj)} | {_fmt_obj(c_obj)} | {_fmt_obj(w_obj)} | "
            f"{pct_imp(f_obj, w_obj)} | {pct_imp(s_obj, w_obj)} | "
            f"{pct_imp(mi_obj, w_obj)} | {pct_imp(c_obj, w_obj)} |"
        )

    def mean_str(xs: List[float]) -> str:
        return "-" if not xs else f"{sum(xs) / len(xs):.2f}% (n={len(xs)})"

    lines.append(
        f"| **平均** | - | - | - | - | - | "
        f"**{mean_str(imp_fifo)}** | **{mean_str(imp_spt)}** | "
        f"**{mean_str(imp_milp)}** | **{mean_str(imp_cold)}** |"
    )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table2(records: List[Dict[str, Any]]) -> None:
    csv_path = OUT_DIR / "table2_kitting_ablation.csv"
    md_path = OUT_DIR / "table2_kitting_ablation.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance_id",
            "lb_status",
            "lb_cmax",
            "lb_wt",
            "lb_obj",
            "shift_cmax",
            "shift_wt",
            "shift_obj",
            "shift_audit",
            "joint_status",
            "joint_cmax",
            "joint_wt",
            "joint_obj",
            "joint_gap_pct",
            "joint_audit",
            "shift_vs_lb_degradation_pct",
            "joint_vs_lb_degradation_pct",
            "joint_vs_shift_improvement_pct",
            "shift_vs_joint_degradation_pct",
        ])
        for rec in records:
            lb = rec["methods"]["nokit_lb"]
            sh = rec["methods"]["nokit_shift"]
            jt = rec["methods"]["cpsat_warm"]
            lb_obj = lb["objective_value"]
            sh_obj = sh["objective_value"]
            jt_obj = jt["objective_value"]
            sh_deg_lb = (sh_obj - lb_obj) / max(1.0, lb_obj) * 100.0
            jt_deg_lb = (jt_obj - lb_obj) / max(1.0, lb_obj) * 100.0
            jt_imp_sh = (sh_obj - jt_obj) / max(1.0, sh_obj) * 100.0
            sh_deg_jt = (sh_obj - jt_obj) / max(1.0, jt_obj) * 100.0
            writer.writerow([
                rec["instance_id"],
                lb["status"],
                lb["makespan"],
                lb["weighted_tardiness"],
                _fmt_obj(lb_obj),
                sh["makespan"],
                sh["weighted_tardiness"],
                _fmt_obj(sh_obj),
                sh["audit"]["violation_count"],
                jt["status"],
                jt["makespan"],
                jt["weighted_tardiness"],
                _fmt_obj(jt_obj),
                f"{jt['optimality_gap_pct']:.2f}",
                jt["audit"]["violation_count"],
                f"{sh_deg_lb:.2f}",
                f"{jt_deg_lb:.2f}",
                f"{jt_imp_sh:.2f}",
                f"{sh_deg_jt:.2f}",
            ])

    lines: List[str] = [
        "# 实验 B：多物料齐套约束消融实验（无齐套理想下界 vs 事后平移 vs 本文联合建模）",
        "",
        "- `NoKit-LB`：`enable_kitting=False`（忽略物料齐套约束的理想松弛下界）。",
        "- `NoKit-Shift`：先按无齐套求解，再按拓扑序贪心分配批次并整体右移开工时间以满足齐套与机器不重叠约束（经 `audit_schedule(..., enable_kitting=True)` 核验 0 违规）。",
        "- `Joint-Kitting`：本文第 3 章共享批次齐套联合 CP-SAT 模型（`WarmStart, 60s`）。",
        "",
        "| 算例 | NoKit-LB (Cmax/WT/Obj) | NoKit-Shift (Cmax/WT/Obj) | Joint-Kitting (Cmax/WT/Obj) | Shift相对LB劣化% | 联合建模相对LB劣化% | 联合建模相对Shift改善% | Shift相对联合劣化% | 审计违规(Shift/Joint) |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    sh_degs_lb, jt_degs_lb, jt_imps_sh, sh_degs_jt = [], [], [], []
    for rec in records:
        lb = rec["methods"]["nokit_lb"]
        sh = rec["methods"]["nokit_shift"]
        jt = rec["methods"]["cpsat_warm"]
        lb_obj = lb["objective_value"]
        sh_obj = sh["objective_value"]
        jt_obj = jt["objective_value"]

        sh_deg_lb = (sh_obj - lb_obj) / max(1.0, lb_obj) * 100.0
        jt_deg_lb = (jt_obj - lb_obj) / max(1.0, lb_obj) * 100.0
        jt_imp_sh = (sh_obj - jt_obj) / max(1.0, sh_obj) * 100.0
        sh_deg_jt = (sh_obj - jt_obj) / max(1.0, jt_obj) * 100.0

        sh_degs_lb.append(sh_deg_lb)
        jt_degs_lb.append(jt_deg_lb)
        jt_imps_sh.append(jt_imp_sh)
        sh_degs_jt.append(sh_deg_jt)

        lines.append(
            f"| {rec['instance_id']} | "
            f"{lb['makespan']}/{lb['weighted_tardiness']}/{_fmt_obj(lb_obj)} | "
            f"{sh['makespan']}/{sh['weighted_tardiness']}/{_fmt_obj(sh_obj)} | "
            f"{jt['makespan']}/{jt['weighted_tardiness']}/{_fmt_obj(jt_obj)} | "
            f"{sh_deg_lb:.2f}% | {jt_deg_lb:.2f}% | {jt_imp_sh:.2f}% | {sh_deg_jt:.2f}% | "
            f"{sh['audit']['violation_count']}/{jt['audit']['violation_count']} |"
        )

    n = len(records)
    lines.append(
        f"| **平均 (n={n})** | - | - | - | "
        f"**{sum(sh_degs_lb)/n:.2f}%** | **{sum(jt_degs_lb)/n:.2f}%** | "
        f"**{sum(jt_imps_sh)/n:.2f}%** | **{sum(sh_degs_jt)/n:.2f}%** | **0/0** |"
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day 2 Chapter 3 benchmark experiments.")
    parser.add_argument("--time-limit", type=float, default=60.0, help="Exact solver time limit (sec)")
    parser.add_argument("--pareto-time-limit", type=float, default=10.0, help="Pareto per-point time limit (sec)")
    parser.add_argument(
        "--instances",
        nargs="+",
        default=INSTANCE_IDS,
        help="Subset of instances to run (default: MK01..MK10)",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / "raw_results.json"

    records: List[Dict[str, Any]] = []
    for inst_id in args.instances:
        inst = load_benchmark_instance(inst_id)
        n_jobs = len(inst["jobs"])
        n_mach = len(inst["machines"])
        n_ops = sum(len(j["operations"]) for j in inst["jobs"])
        print(f"\n>>> Running {inst_id} ({n_jobs}x{n_mach}/{n_ops} ops) ...", flush=True)

        fifo_sol = solve_fifo_kitting(inst)
        assert fifo_sol["audit"]["violation_count"] == 0, f"{inst_id} FIFO audit fail"
        print(
            f"  [FIFO]       status={fifo_sol['status']} Cmax={fifo_sol['makespan']} "
            f"WT={fifo_sol['weighted_tardiness']} Obj={fifo_sol['objective_value']:.1f} "
            f"time={fifo_sol['solve_time_ms']:.1f}ms audit={fifo_sol['audit']['violation_count']}",
            flush=True,
        )

        spt_sol = solve_spt_kitting(inst)
        assert spt_sol["audit"]["violation_count"] == 0, f"{inst_id} SPT audit fail"
        print(
            f"  [SPT]        status={spt_sol['status']} Cmax={spt_sol['makespan']} "
            f"WT={spt_sol['weighted_tardiness']} Obj={spt_sol['objective_value']:.1f} "
            f"time={spt_sol['solve_time_ms']:.1f}ms audit={spt_sol['audit']['violation_count']}",
            flush=True,
        )

        milp_sol = solve_milp_kitting(inst, time_limit_sec=args.time_limit)
        if milp_sol["status"] in ("OPTIMAL", "FEASIBLE"):
            assert milp_sol["audit"]["violation_count"] == 0, f"{inst_id} MILP audit fail"
            print(
                f"  [MILP]       status={milp_sol['status']} Cmax={milp_sol['makespan']} "
                f"WT={milp_sol['weighted_tardiness']} Obj={milp_sol['objective_value']:.1f} "
                f"Gap={milp_sol['optimality_gap_pct']:.2f}% time={milp_sol['solve_time_ms']:.1f}ms "
                f"audit={milp_sol['audit']['violation_count']}",
                flush=True,
            )
        else:
            print(
                f"  [MILP]       status={milp_sol['status']} (no solution within {args.time_limit:.1f}s) "
                f"time={milp_sol['solve_time_ms']:.1f}ms",
                flush=True,
            )

        cold_sol = solve_fjsp_kitting(inst, time_limit_sec=args.time_limit)
        assert cold_sol["status"] in ("OPTIMAL", "FEASIBLE"), f"{inst_id} CP-SAT Cold failed"
        assert cold_sol["audit"]["violation_count"] == 0, f"{inst_id} CP-SAT Cold audit fail"
        print(
            f"  [CP-SAT Cold] status={cold_sol['status']} Cmax={cold_sol['makespan']} "
            f"WT={cold_sol['weighted_tardiness']} Obj={cold_sol['objective_value']:.1f} "
            f"Gap={cold_sol['optimality_gap_pct']:.2f}% time={cold_sol['solve_time_ms']:.1f}ms "
            f"audit={cold_sol['audit']['violation_count']}",
            flush=True,
        )

        warm_sol = solve_fjsp_kitting(
            inst, time_limit_sec=args.time_limit, warm_start_solution=fifo_sol
        )
        assert warm_sol["status"] in ("OPTIMAL", "FEASIBLE"), f"{inst_id} CP-SAT Warm failed"
        assert warm_sol["audit"]["violation_count"] == 0, f"{inst_id} CP-SAT Warm audit fail"
        print(
            f"  [CP-SAT Warm] status={warm_sol['status']} Cmax={warm_sol['makespan']} "
            f"WT={warm_sol['weighted_tardiness']} Obj={warm_sol['objective_value']:.1f} "
            f"Gap={warm_sol['optimality_gap_pct']:.2f}% time={warm_sol['solve_time_ms']:.1f}ms "
            f"audit={warm_sol['audit']['violation_count']}",
            flush=True,
        )

        nokit_lb = solve_fjsp_kitting(
            inst, time_limit_sec=args.time_limit, enable_kitting=False
        )
        assert nokit_lb["status"] in ("OPTIMAL", "FEASIBLE"), f"{inst_id} NoKit-LB failed"
        assert nokit_lb["audit"]["violation_count"] == 0, f"{inst_id} NoKit-LB audit fail"
        print(
            f"  [NoKit-LB]   status={nokit_lb['status']} Cmax={nokit_lb['makespan']} "
            f"WT={nokit_lb['weighted_tardiness']} Obj={nokit_lb['objective_value']:.1f} "
            f"time={nokit_lb['solve_time_ms']:.1f}ms",
            flush=True,
        )

        nokit_shift = solve_no_kitting_then_shift(
            inst, time_limit_sec=args.time_limit, no_kitting_solution=nokit_lb
        )
        assert nokit_shift["status"] in ("OPTIMAL", "FEASIBLE"), f"{inst_id} NoKit-Shift failed"
        assert nokit_shift["audit"]["violation_count"] == 0, f"{inst_id} NoKit-Shift audit fail"
        print(
            f"  [NoKit-Shift] status={nokit_shift['status']} Cmax={nokit_shift['makespan']} "
            f"WT={nokit_shift['weighted_tardiness']} Obj={nokit_shift['objective_value']:.1f} "
            f"shift={nokit_shift['shift_time_ms']:.1f}ms audit={nokit_shift['audit']['violation_count']}",
            flush=True,
        )

        records.append({
            "instance_id": inst_id,
            "num_jobs": n_jobs,
            "num_machines": n_mach,
            "num_operations": n_ops,
            "methods": {
                "fifo": _slim_record(fifo_sol),
                "spt": _slim_record(spt_sol),
                "milp": _slim_record(milp_sol),
                "cpsat_cold": _slim_record(cold_sol),
                "cpsat_warm": _slim_record(warm_sol),
                "nokit_lb": _slim_record(nokit_lb),
                "nokit_shift": _slim_record(nokit_shift),
            },
        })

        # Checkpoint raw results after each instance
        raw_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "time_limit_sec": args.time_limit,
                    "instances": records,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    _write_table1(records, args.time_limit)
    _write_table2(records)
    print("\nSaved table1_solver_comparison.{csv,md} and table2_kitting_ablation.{csv,md}", flush=True)

    # Experiment C: Pareto frontier sampling on MK01 and MK04
    print(f"\n>>> Sampling Pareto frontiers (MK01, MK04, time_limit_sec={args.pareto_time_limit}s/pt) ...", flush=True)
    pareto_out: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "max_points": 7,
        "per_point_time_limit_sec": args.pareto_time_limit,
        "instances": {},
    }
    for pid in ("MK01", "MK04"):
        p_inst = load_benchmark_instance(pid)
        pts = compute_pareto_frontier(
            p_inst, max_points=7, time_limit_sec=args.pareto_time_limit
        )
        assert len(pts) >= 1, f"{pid} Pareto returned 0 points"
        pareto_out["instances"][pid] = {
            "num_points": len(pts),
            "points": pts,
        }
        print(
            f"  [Pareto {pid}] {len(pts)} points: "
            + str([(p["makespan"], p["weighted_tardiness"], p["status"]) for p in pts]),
            flush=True,
        )

    pareto_path = OUT_DIR / "pareto_mk01_mk04.json"
    pareto_path.write_text(
        json.dumps(pareto_out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nALL DAY 2 CHAPTER 3 EXPERIMENTS COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
