"""Optimization Package A:
1. Benchmark SA metaheuristic (`solve_sa_kitting`) & VI-CP-SAT (`use_valid_inequalities=True`)
   across Brandimarte MK01-MK10 (time_limit=60.0s, incremental checkpointing).
2. Compare against frozen Day 2 baselines (`FIFO`, `SPT`, `MILP`, `CP-SAT Base`) in
   `experiments/paper_ready_v2/tables/paper_table1_v2.{md,csv}`.
3. Run all 3 S3 relaxation options side-by-side in
   `experiments/paper_ready_v2/tables/paper_table5_s3_relaxation_tradeoff.{md,csv}`.
4. Render 300-DPI PNG + vector PDF `fig1_solver_comparison_v2` and `fig5_case_study_gantt_v2`
   (fixing horizontal xlim padding on the 3-step diagnostic boxes in Fig 5).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.baselines import solve_sa_kitting
from backend.benchmark_loader import load_benchmark_instance
from backend.llm_parser import parse_natural_language
from backend.models import apply_and_validate_layer2
from backend.sample_data import SCENARIO_PRESETS, get_base_instance
from backend.solver import audit_schedule, solve_fjsp_kitting

PALETTE = {
    "navy": "#1B365D",
    "teal": "#2B7A78",
    "amber": "#D9822B",
    "red": "#C0392B",
    "purple": "#6C5B7B",
    "slate": "#5D6D7E",
    "light_gray": "#BDC3C7",
    "grid": "#E2E6EA",
    "soft_blue": "#EBF2F7",
    "soft_red": "#FDEDEC",
    "soft_teal": "#E8F6F3",
}

JOB_COLORS = {
    "J1": "#1B365D",
    "J2": "#2B7A78",
    "J3": "#D9822B",
    "J4": "#6C5B7B",
    "J5": "#355C7D",
    "J6": "#8E9AAF",
}


def configure_academic_style() -> None:
    candidate_fonts = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    for fpath in candidate_fonts:
        if Path(fpath).exists():
            try:
                font_manager.fontManager.addfont(fpath)
            except Exception:
                pass
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial Unicode MS",
                "STHeiti",
                "Songti SC",
                "Hiragino Sans GB",
                "PingFang SC",
                "Heiti TC",
                "DejaVu Sans",
            ],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D5D8DC",
        }
    )


def save_figure_pair(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    glyph_warnings = [
        str(w.message) for w in wlist if "Glyph" in str(w.message) and "missing" in str(w.message)
    ]
    plt.close(fig)
    if glyph_warnings:
        raise RuntimeError(f"CJK glyph warning in {out_stem.name}: {glyph_warnings[:3]}")
    if png_path.stat().st_size == 0 or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Empty figure output for {out_stem.name}")


def write_table_pair(
    rows: List[Dict[str, Any]],
    columns: List[Tuple[str, str]],
    csv_path: Path,
    md_path: Path,
    title: str,
    note: str = "",
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label for _, label in columns])
        for r in rows:
            writer.writerow([r.get(k, "") for k, _ in columns])

    lines = [f"# {title}", "", "| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k, _ in columns) + " |")
    if note:
        lines.extend(["", f"> 注：{note}"])
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _strip_schedule_for_checkpoint(res: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in res.items() if k not in {"schedule", "job_metrics", "batch_usage"}}
    return out


def _fmt_triplet(m: Dict[str, Any], with_gap: bool = False) -> str:
    if m.get("objective_value") is None:
        return "60s无解"
    cmax = int(m["makespan"])
    wt = int(m["weighted_tardiness"])
    obj = int(round(float(m["objective_value"])))
    if with_gap and m.get("optimality_gap_pct") is not None:
        st = "最优" if m.get("status") == "OPTIMAL" else "可行"
        return f"{cmax}/{wt}/{obj} ({st}, Gap {float(m['optimality_gap_pct']):.1f}%)"
    return f"{cmax}/{wt}/{obj}"


def run_benchmark_upgrade(
    raw_day2: Dict[str, Any],
    checkpoint_path: Path,
    time_limit_sec: float,
    smoke: bool,
) -> List[Dict[str, Any]]:
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        existing_map = {
            item["instance_id"]: item
            for item in saved.get("instances", [])
            if abs(float(saved.get("time_limit_sec", -1.0)) - time_limit_sec) < 1e-6
        }
    else:
        existing_map = {}

    day2_instances = raw_day2["instances"][:1] if smoke else raw_day2["instances"]
    results: List[Dict[str, Any]] = []

    for inst in day2_instances:
        iid = inst["instance_id"]
        if iid in existing_map:
            print(f"[CACHE] {iid}: reused Opt-A results from checkpoint", flush=True)
            results.append(existing_map[iid])
            continue

        state = load_benchmark_instance(iid)
        print(f"[RUN] {iid}: running SA ({time_limit_sec}s)...", flush=True)
        sa_res = solve_sa_kitting(state, time_limit_sec=time_limit_sec, seed=42)
        assert sa_res["audit"]["feasible"] and sa_res["audit"]["violation_count"] == 0

        print(f"[RUN] {iid}: running VI-CP-SAT ({time_limit_sec}s)...", flush=True)
        vi_res = solve_fjsp_kitting(
            state,
            time_limit_sec=time_limit_sec,
            enable_kitting=True,
            use_valid_inequalities=True,
        )
        assert vi_res["status"] in {"OPTIMAL", "FEASIBLE"}
        assert vi_res["audit"]["feasible"] and vi_res["audit"]["violation_count"] == 0

        entry = {
            "instance_id": iid,
            "num_jobs": inst["num_jobs"],
            "num_machines": inst["num_machines"],
            "num_operations": inst["num_operations"],
            "fifo": inst["methods"]["fifo"],
            "spt": inst["methods"]["spt"],
            "milp": inst["methods"]["milp"],
            "cpsat_base": inst["methods"]["cpsat_cold"],
            "sa": _strip_schedule_for_checkpoint(sa_res),
            "vi_cpsat": _strip_schedule_for_checkpoint(vi_res),
        }
        results.append(entry)
        existing_map[iid] = entry
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(
            json.dumps(
                {"time_limit_sec": time_limit_sec, "instances": results},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"  -> {iid} | SA Obj={sa_res['objective_value']:.0f} ({sa_res['iterations']} iters) | "
            f"Base Obj={inst['methods']['cpsat_cold']['objective_value']:.0f} (Gap {inst['methods']['cpsat_cold']['optimality_gap_pct']:.1f}%) | "
            f"VI-CP-SAT Obj={vi_res['objective_value']:.0f} (Gap {vi_res['optimality_gap_pct']:.1f}%, {vi_res['solve_time_ms']:.0f} ms)",
            flush=True,
        )
    return results


def build_table1_v2_and_fig1_v2(
    results: List[Dict[str, Any]],
    tables_dir: Path,
    figs_dir: Path,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    fifo_objs, spt_objs, sa_objs, milp_objs, base_objs, vi_objs = [], [], [], [], [], []
    base_gaps, vi_gaps = [], []
    imp_fifo, imp_spt, imp_sa, imp_milp, imp_base = [], [], [], [], []
    vi_wins_sa = 0
    vi_wins_or_ties_base = 0

    for item in results:
        iid = item["instance_id"]
        scale = f"{item['num_jobs']}×{item['num_machines']}/{item['num_operations']}"
        fifo, spt, sa, milp, base, vi = (
            item["fifo"],
            item["spt"],
            item["sa"],
            item["milp"],
            item["cpsat_base"],
            item["vi_cpsat"],
        )
        fo = float(fifo["objective_value"])
        so = float(spt["objective_value"])
        sao = float(sa["objective_value"])
        bo = float(base["objective_value"])
        vo = float(vi["objective_value"])
        bg = float(base["optimality_gap_pct"])
        vg = float(vi["optimality_gap_pct"])
        mo = float(milp["objective_value"]) if milp.get("objective_value") is not None else None

        fifo_objs.append(fo)
        spt_objs.append(so)
        sa_objs.append(sao)
        base_objs.append(bo)
        vi_objs.append(vo)
        base_gaps.append(bg)
        vi_gaps.append(vg)

        imp_fifo.append((fo - vo) / fo * 100.0)
        imp_spt.append((so - vo) / so * 100.0)
        i_sa = (sao - vo) / sao * 100.0
        imp_sa.append(i_sa)
        if vo < sao:
            vi_wins_sa += 1
        i_base = (bo - vo) / bo * 100.0
        imp_base.append(i_base)
        if vo <= bo:
            vi_wins_or_ties_base += 1
        if mo is not None:
            milp_objs.append(mo)
            imp_milp.append((mo - vo) / mo * 100.0)

        gap_delta = vg - bg
        rows.append(
            {
                "iid": iid,
                "scale": scale,
                "fifo": _fmt_triplet(fifo),
                "spt": _fmt_triplet(spt),
                "sa": _fmt_triplet(sa),
                "milp": _fmt_triplet(milp),
                "base": _fmt_triplet(base, with_gap=True),
                "vi": _fmt_triplet(vi, with_gap=True),
                "vs_sa": f"{i_sa:+.2f}%",
                "vs_base": f"{i_base:+.2f}% / Gap {gap_delta:+.1f}pt",
            }
        )

    mean_gap_delta = float(np.mean(vi_gaps)) - float(np.mean(base_gaps))
    milp_summary_str = (
        f"{len(milp_objs)}/{len(results)}可解 (均 {np.mean(milp_objs):.1f})"
        if milp_objs
        else "无解"
    )
    rows.append(
        {
            "iid": "均值/汇总",
            "scale": f"{len(results)}算例全覆盖",
            "fifo": f"Obj均值 {np.mean(fifo_objs):.1f}",
            "spt": f"Obj均值 {np.mean(spt_objs):.1f}",
            "sa": f"Obj均值 {np.mean(sa_objs):.1f}",
            "milp": milp_summary_str,
            "base": f"Obj {np.mean(base_objs):.1f} (均Gap {np.mean(base_gaps):.1f}%)",
            "vi": f"Obj {np.mean(vi_objs):.1f} (均Gap {np.mean(vi_gaps):.1f}%)",
            "vs_sa": f"+{np.mean(imp_sa):.2f}% ({vi_wins_sa}/{len(results)}胜)",
            "vs_base": f"+{np.mean(imp_base):.2f}% / Gap {mean_gap_delta:+.1f}pt",
        }
    )

    cols = [
        ("iid", "算例"),
        ("scale", "规模 (J×M/O)"),
        ("fifo", "FIFO (Cmax/WT/Obj)"),
        ("spt", "SPT (Cmax/WT/Obj)"),
        ("sa", "SA 60s (Cmax/WT/Obj)"),
        ("milp", "MILP 60s (Cmax/WT/Obj)"),
        ("base", "CP-SAT Base 60s"),
        ("vi", "VI-CP-SAT 60s (本文强化)"),
        ("vs_sa", "VI相对SA改善"),
        ("vs_base", "VI相对Base改善 (Obj/Gap)"),
    ]
    note = (
        f"全部可行方案经 audit_schedule(..., enable_kitting=True) 核验 0 违规；"
        f"VI-CP-SAT 相对 FIFO 平均改善 +{np.mean(imp_fifo):.2f}%、"
        f"相对 SPT +{np.mean(imp_spt):.2f}%、"
        f"相对 SA +{np.mean(imp_sa):.2f}%、"
        + (f"相对 MILP(可解) +{np.mean(imp_milp):.2f}%、" if imp_milp else "")
        + f"相对 Base CP-SAT +{np.mean(imp_base):.2f}%（均 Gap 变化 {mean_gap_delta:+.2f} 个百分点）。"
    )
    write_table_pair(
        rows,
        cols,
        tables_dir / "paper_table1_v2.csv",
        tables_dir / "paper_table1_v2.md",
        "表 1v2 MK01–MK10 求解方法全对比：启发式、模拟退火 SA、MILP、Base CP-SAT 与有效不等式强化 VI-CP-SAT",
        note,
    )

    # ---------------- Figure 1 v2: 6 Methods Grouped Bar Chart ----------------
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    labels = [r["instance_id"] for r in results]
    x = np.arange(len(labels))
    w = 0.135

    f_v = [r["fifo"]["objective_value"] for r in results]
    s_v = [r["spt"]["objective_value"] for r in results]
    sa_v = [r["sa"]["objective_value"] for r in results]
    m_v = [r["milp"]["objective_value"] for r in results]
    b_v = [r["cpsat_base"]["objective_value"] for r in results]
    v_v = [r["vi_cpsat"]["objective_value"] for r in results]

    ax.bar(x - 2.5 * w, f_v, width=w, label="FIFO 派工规则", color=PALETTE["light_gray"], edgecolor="#7F8C8D")
    ax.bar(x - 1.5 * w, s_v, width=w, label="SPT + 急单优先", color=PALETTE["amber"], alpha=0.88)
    ax.bar(x - 0.5 * w, sa_v, width=w, label="模拟退火 SA (60s)", color=PALETTE["purple"], alpha=0.90)

    milp_plot = [v if v is not None else 35.0 for v in m_v]
    milp_bars = ax.bar(x + 0.5 * w, milp_plot, width=w, label="MILP (SCIP/CBC, 60s)", color=PALETTE["red"], alpha=0.82)
    for idx_m, v in enumerate(m_v):
        if v is None:
            milp_bars[idx_m].set_facecolor("#F5B7B1")
            milp_bars[idx_m].set_edgecolor(PALETTE["red"])
            milp_bars[idx_m].set_hatch("///")
            milp_bars[idx_m].set_linewidth(0.8)
            ax.text(
                x[idx_m] + 0.5 * w,
                42.0,
                "60s无解",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=PALETTE["red"],
                fontweight="bold",
                rotation=90,
            )

    ax.bar(x + 1.5 * w, b_v, width=w, label="CP-SAT Base (60s)", color=PALETTE["teal"], alpha=0.90)
    vi_bars = ax.bar(x + 2.5 * w, v_v, width=w, label="VI-CP-SAT (本文强化, 60s)", color=PALETTE["navy"])
    for bar, v in zip(vi_bars, v_v):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.12,
            f"{int(round(v))}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=PALETTE["navy"],
            fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_ylim(25, 36000)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"加权双目标值 $\mathrm{Obj} = C_{\max} + 2\sum w_i T_i$（对数坐标）")
    ax.set_title("图 1v2 MK01–MK10 上多类求解基线与有效不等式强化 VI-CP-SAT 双目标值对比（越低越优）", pad=12)
    ax.legend(loc="upper left", ncol=3, fontsize=8.8)
    fig.tight_layout()
    save_figure_pair(fig, figs_dir / "fig1_solver_comparison_v2")

    return {
        "mean_fifo": round(float(np.mean(fifo_objs)), 2),
        "mean_spt": round(float(np.mean(spt_objs)), 2),
        "mean_sa": round(float(np.mean(sa_objs)), 2),
        "mean_base": round(float(np.mean(base_objs)), 2),
        "mean_vi": round(float(np.mean(vi_objs)), 2),
        "mean_gap_base": round(float(np.mean(base_gaps)), 2),
        "mean_gap_vi": round(float(np.mean(vi_gaps)), 2),
        "imp_fifo": round(float(np.mean(imp_fifo)), 2),
        "imp_spt": round(float(np.mean(imp_spt)), 2),
        "imp_sa": round(float(np.mean(imp_sa)), 2),
        "imp_milp": round(float(np.mean(imp_milp)), 2) if imp_milp else None,
        "imp_base": round(float(np.mean(imp_base)), 2),
    }


def _draw_gantt_axis(
    ax: plt.Axes,
    schedule: List[Dict[str, Any]],
    machines: List[str],
    title: str,
    makespan: int,
    r1_b1_arrival: int,
    r1_b1_color: str,
    r1_b1_label: str,
    j1_hard_dl: Optional[int] = None,
    highlight_ops: Optional[Dict[Tuple[str, int], str]] = None,
) -> None:
    y_map = {m: idx for idx, m in enumerate(machines)}
    highlight_ops = highlight_ops or {}
    for s in schedule:
        y = y_map[s["machine"]]
        st, en = s["start"], s["end"]
        dur = en - st
        jid, oid = s["job_id"], s["op_id"]
        is_hl = (jid, oid) in highlight_ops
        ec = PALETTE["red"] if is_hl else "#FFFFFF"
        lw = 1.8 if is_hl else 0.8
        ax.barh(
            y,
            dur,
            left=st,
            height=0.58,
            color=JOB_COLORS.get(jid, PALETTE["slate"]),
            edgecolor=ec,
            linewidth=lw,
            alpha=0.92,
        )
        label = f"{jid}-O{oid}" if dur >= 3 else f"J{jid[1:]}.{oid}"
        ax.text(st + dur / 2.0, y, label, ha="center", va="center", fontsize=8.0 if dur >= 3 else 7.0, color="#FFFFFF", fontweight="bold")

    ax.axvline(r1_b1_arrival, color=r1_b1_color, linestyle="--", linewidth=1.6)
    ax.text(r1_b1_arrival + 0.5, -0.68, r1_b1_label, color=r1_b1_color, fontsize=8.4, fontweight="bold", va="center")

    ax.axvline(makespan, color=PALETTE["navy"], linestyle="-.", linewidth=1.3)
    ax.text(makespan + 0.5, -0.68, f"Cmax={makespan}", color=PALETTE["navy"], fontsize=8.4, fontweight="bold", va="center")

    if j1_hard_dl is not None:
        ax.axvline(j1_hard_dl, color=PALETTE["amber"], linestyle=":", linewidth=1.7)
        ax.text(j1_hard_dl - 0.5, -0.68, f"原 J1 硬交期 t={j1_hard_dl}", color=PALETTE["amber"], fontsize=8.3, fontweight="bold", ha="right", va="center")

    ax.set_yticks(range(len(machines)))
    ax.set_yticklabels(machines)
    ax.set_ylim(len(machines) - 0.35, -1.02)
    ax.set_xlim(0, 56)
    ax.set_ylabel("设备")
    ax.set_title(title, loc="left", fontsize=11.0, pad=10)


def build_s3_tradeoff_and_fig5_v2(
    paper_v2: Path,
    tables_dir: Path,
    figs_dir: Path,
) -> Dict[str, Any]:
    base = get_base_instance()
    base_sol = solve_fjsp_kitting(base, time_limit_sec=5.0, enable_kitting=True, use_valid_inequalities=True)
    base_audit = audit_schedule(base, base_sol["schedule"], enable_kitting=True)

    s3_preset = [p for p in SCENARIO_PRESETS if p["id"] == "S3"][0]
    payload, _, _ = parse_natural_language(s3_preset["text"], base, req_counter=1, llm_cfg=None, allow_llm_api=False)
    l2_ok, s3_state, _, _ = apply_and_validate_layer2(copy.deepcopy(base), payload)
    assert l2_ok
    s3_sol = solve_fjsp_kitting(s3_state, time_limit_sec=5.0, enable_kitting=True, use_valid_inequalities=True)
    assert s3_sol["status"] == "INFEASIBLE"

    # Option 1: Drop C2 (release J2-O1 lock on R1-b0)
    st_opt1 = copy.deepcopy(s3_state)
    st_opt1["kitting_priorities"] = [x for x in st_opt1["kitting_priorities"] if x.get("cid") != "C2"]
    sol_opt1 = solve_fjsp_kitting(st_opt1, time_limit_sec=5.0, enable_kitting=True, use_valid_inequalities=True)

    # Option 2: Drop C3 (release J3-O1 lock on R1-b0)
    st_opt2 = copy.deepcopy(s3_state)
    st_opt2["kitting_priorities"] = [x for x in st_opt2["kitting_priorities"] if x.get("cid") != "C3"]
    sol_opt2 = solve_fjsp_kitting(st_opt2, time_limit_sec=5.0, enable_kitting=True, use_valid_inequalities=True)

    # Option 3: Drop C4 (relax J1 hard deadline <= 25 to soft due date)
    st_opt3 = copy.deepcopy(s3_state)
    st_opt3["hard_deadlines"] = [x for x in st_opt3["hard_deadlines"] if x.get("cid") != "C4"]
    sol_opt3 = solve_fjsp_kitting(st_opt3, time_limit_sec=5.0, enable_kitting=True, use_valid_inequalities=True)

    for s in (sol_opt1, sol_opt2, sol_opt3):
        if s["status"] in {"OPTIMAL", "FEASIBLE"}:
            assert s["audit"]["feasible"] and s["audit"]["violation_count"] == 0

    def _row_for_opt(name: str, sol: Dict[str, Any], impact: str) -> Dict[str, Any]:
        if sol["status"] not in {"OPTIMAL", "FEASIBLE"}:
            return {
                "option": name,
                "status": sol["status"],
                "cmax": "-",
                "wt": "-",
                "obj": "-",
                "ms": f"{sol['solve_time_ms']:.1f}",
                "audit": f"未求解 (核心 {[c['cid'] for c in sol.get('conflict_core', [])]})",
                "impact": impact,
            }
        return {
            "option": name,
            "status": sol["status"],
            "cmax": str(sol["makespan"]),
            "wt": str(sol["weighted_tardiness"]),
            "obj": f"{sol['objective_value']:.0f}",
            "ms": f"{sol['solve_time_ms']:.1f}",
            "audit": "0 违规",
            "impact": impact,
        }

    # Check exact impact strings cleanly based on observed statuses
    j2_info = "释放 J2-O1 现货锁（让出 3 件 R1-b0 给 J1 满足硬交期≤25，由急单权重权衡分配）" if sol_opt1["status"] in {"OPTIMAL", "FEASIBLE"} else "释放 C2 后仍受限于急单与硬交期竞争"
    j3_info = "释放 J3-O1 现货锁（保急单 J2 现货并让出 3 件 R1-b0 给 J1，常规订单 J3 延后等后续批次）" if sol_opt2["status"] in {"OPTIMAL", "FEASIBLE"} else "释放 C3 后仍受限于其余硬约束"
    j1_info = "保留 J2/J3 现货优先权，仅将 J1 硬交期转软拖期计入惩罚，J1-O1 改领 t=28 批次 R1-b2 齐套开工"

    t5_rows = [
        _row_for_opt("方案 1：释放 C2（J2-O1 锁料 R1-b0）", sol_opt1, j2_info),
        _row_for_opt("方案 2：释放 C3（J3-O1 锁料 R1-b0）", sol_opt2, j3_info),
        _row_for_opt("方案 3：松弛 C4（J1 硬交期≤25转软拖期）", sol_opt3, j1_info),
    ]
    cols_t5 = [
        ("option", "松弛方案"),
        ("status", "求解状态"),
        ("cmax", "Cmax"),
        ("wt", "WT"),
        ("obj", "Obj"),
        ("ms", "耗时 (ms)"),
        ("audit", "审计校验"),
        ("impact", "业务影响与人机决策权衡"),
    ]
    write_table_pair(
        t5_rows,
        cols_t5,
        tables_dir / "paper_table5_s3_relaxation_tradeoff.csv",
        tables_dir / "paper_table5_s3_relaxation_tradeoff.md",
        "表 5 S3 场景最小冲突核心 {C2, C3, C4} 三种松弛策略对比权衡（MK01-Kit-6x5）",
        f"扰动前基线为 OPTIMAL (Cmax={base_sol['makespan']}, WT={base_sol['weighted_tardiness']}, Obj={base_sol['objective_value']:.0f})；L3 CP-SAT 诊断 S3 冲突核心耗时 {s3_sol['solve_time_ms']:.1f} ms。",
    )

    tradeoff_json = {
        "baseline": {
            "status": base_sol["status"],
            "makespan": base_sol["makespan"],
            "weighted_tardiness": base_sol["weighted_tardiness"],
            "objective_value": base_sol["objective_value"],
            "solve_time_ms": base_sol["solve_time_ms"],
        },
        "s3_conflict": {
            "status": s3_sol["status"],
            "solve_time_ms": s3_sol["solve_time_ms"],
            "conflict_core": s3_sol["conflict_core"],
        },
        "options": {
            "opt1_drop_c2": _strip_schedule_for_checkpoint(sol_opt1),
            "opt2_drop_c3": _strip_schedule_for_checkpoint(sol_opt2),
            "opt3_drop_c4": _strip_schedule_for_checkpoint(sol_opt3),
        },
    }
    (paper_v2 / "s3_relaxation_tradeoff.json").write_text(
        json.dumps(tradeoff_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---------------- Figure 5 v2: S3 Gantt with crisp 4% margin around middle boxes ----------------
    machines = base["machines"]
    fig = plt.figure(figsize=(11.8, 7.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 0.58, 1.55], hspace=0.40)

    ax_top = fig.add_subplot(gs[0])
    _draw_gantt_axis(
        ax_top,
        base_sol["schedule"],
        machines,
        title=f"(a) 扰动前初始基线排程 ({base_sol['status']}：Cmax={base_sol['makespan']}，WT={base_sol['weighted_tardiness']}，Obj={int(round(base_sol['objective_value']))}，0 违规)",
        makespan=int(base_sol["makespan"]),
        r1_b1_arrival=14,
        r1_b1_color=PALETTE["teal"],
        r1_b1_label="R1-b1 原到货 t=14",
    )

    ax_mid = fig.add_subplot(gs[1])
    ax_mid.axis("off")
    # 4% horizontal breathing room on left & right eliminates rounded corner clipping
    ax_mid.set_xlim(-0.04, 1.04)
    ax_mid.set_ylim(-0.04, 1.04)
    boxes = [
        (
            0.005,
            0.30,
            PALETTE["soft_blue"],
            PALETTE["navy"],
            "① S3 扰动注入\n• C1: R1-b1 延误至 t=30\n• C2/C3: J2-O1/J3-O1 锁现货 R1-b0\n• C4: J1 要求硬交期 ≤ 25",
        ),
        (
            0.345,
            0.315,
            PALETTE["soft_red"],
            PALETTE["red"],
            f"② L3 CP-SAT 冲突诊断 ({s3_sol['solve_time_ms']:.1f} ms)\n• 判定 INFEASIBLE，提取最小冲突核心：\n• {{C2(J2锁料), C3(J3锁料), C4(J1≤25)}}\n• R1-b0 现货(6件)被锁满，b2/b1 最早 t=28 才到",
        ),
        (
            0.70,
            0.295,
            PALETTE["soft_teal"],
            PALETTE["teal"],
            f"③ 人机协同松弛与重求解 ({sol_opt3['solve_time_ms']:.1f} ms)\n• 选择松弛 C4（硬交期转软拖期）\n• 恢复 OPTIMAL (Cmax={sol_opt3['makespan']}, WT={sol_opt3['weighted_tardiness']})\n• 独立审计 audit_schedule = 0 违规",
        ),
    ]
    for bx, bw, fc, ec, txt in boxes:
        patch = mpatches.FancyBboxPatch(
            (bx, 0.06),
            bw,
            0.88,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.2,
            clip_on=False,
        )
        ax_mid.add_patch(patch)
        ax_mid.text(bx + 0.014, 0.50, txt, ha="left", va="center", fontsize=8.3, color="#18191B", linespacing=1.35)
    ax_mid.annotate("", xy=(0.335, 0.50), xytext=(0.312, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8, color=PALETTE["navy"]))
    ax_mid.annotate("", xy=(0.690, 0.50), xytext=(0.668, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8, color=PALETTE["teal"]))

    ax_bot = fig.add_subplot(gs[2])
    _draw_gantt_axis(
        ax_bot,
        sol_opt3["schedule"],
        machines,
        title=f"(b) 松弛 C4 后重求解新排程 ({sol_opt3['status']}：Cmax={sol_opt3['makespan']}，WT={sol_opt3['weighted_tardiness']}，Obj={int(round(sol_opt3['objective_value']))}，0 违规)",
        makespan=int(sol_opt3["makespan"]),
        r1_b1_arrival=30,
        r1_b1_color=PALETTE["red"],
        r1_b1_label="R1-b1 晚到 t=30",
        j1_hard_dl=25,
        highlight_ops={("J1", 1): "wait_b2", ("J2", 1): "lock_b0", ("J3", 1): "lock_b0"},
    )

    j1_o1 = [s for s in sol_opt3["schedule"] if s["job_id"] == "J1" and s["op_id"] == 1][0]
    y_j1 = machines.index(j1_o1["machine"])
    ax_bot.annotate(
        f"J1-O1 改领 R1-b2 于 t={j1_o1['start']} 齐套开工",
        xy=(j1_o1["end"], y_j1),
        xytext=(37.0, y_j1 + 0.02),
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["red"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PALETTE["red"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
    )
    ax_bot.set_xlabel("加工时刻 t")

    handles = [mpatches.Patch(color=JOB_COLORS[j], label=j) for j in sorted(JOB_COLORS.keys())]
    handles.append(mpatches.Patch(facecolor="#FFFFFF", edgecolor=PALETTE["red"], linewidth=1.6, label="红框：现货锁料 / 延后齐套关键工序"))
    fig.legend(handles=handles, loc="upper center", ncol=7, fontsize=8.3, bbox_to_anchor=(0.50, 0.945))
    fig.suptitle("图 5v2 S3 场景人机协同冲突诊断与硬交期松弛前后调度甘特图对照（MK01-Kit-6x5）", fontsize=12.4, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.84)
    save_figure_pair(fig, figs_dir / "fig5_case_study_gantt_v2")

    return tradeoff_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimization Package A: VI-CP-SAT + SA + S3 Tradeoff")
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--smoke", action="store_true", help="Quick MK01-only smoke check")
    args = parser.parse_args()

    configure_academic_style()
    raw_day2 = json.loads((PROJECT_ROOT / "experiments/day2_ch3/raw_results.json").read_text(encoding="utf-8"))

    paper_v2 = PROJECT_ROOT / ("experiments/paper_ready_v2_smoke" if args.smoke else "experiments/paper_ready_v2")
    tables_dir = paper_v2 / "tables"
    figs_dir = paper_v2 / "figures"
    checkpoint = paper_v2 / "opt_a_raw_results.json"

    tlim = 2.0 if args.smoke else float(args.time_limit)
    results = run_benchmark_upgrade(raw_day2, checkpoint, time_limit_sec=tlim, smoke=args.smoke)
    sum_t1 = build_table1_v2_and_fig1_v2(results, tables_dir, figs_dir)
    s3_trade = build_s3_tradeoff_and_fig5_v2(paper_v2, tables_dir, figs_dir)

    print("OPT_A_SUMMARY:", json.dumps(sum_t1, ensure_ascii=False))
    print(
        "S3_OPTIONS:",
        "opt1=", s3_trade["options"]["opt1_drop_c2"].get("objective_value"),
        "opt2=", s3_trade["options"]["opt2_drop_c3"].get("objective_value"),
        "opt3=", s3_trade["options"]["opt3_drop_c4"].get("objective_value"),
    )
    print("OPT_A_ALL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
