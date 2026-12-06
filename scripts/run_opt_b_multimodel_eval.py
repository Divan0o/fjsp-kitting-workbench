"""Optimization Package B: Multi-Model Standard-150 & Hard-30 Benchmark + Convergence Plotter.

Supports incremental zero-duplicate-billing caching across:
- Standard 150 (`eval/dataset_150_gold.jsonl`): cache in `experiments/day4_llm_real/cache/{model}/{case_id}.json`
- Hard 30 (`eval/dataset_30_hard.jsonl`): cache in `experiments/opt_b_hard30/cache/{model}/{case_id}.json`

Outputs under `experiments/paper_ready_v2/`:
- `tables/paper_table3_v2_multimodel.{md,csv}`
- `tables/paper_table4_v2_ablation.{md,csv}`
- `figures/fig4_llm_multimodel_convergence_v2.{png,pdf}`
- `opt_b_summary.json`
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.eval_metrics import (
    compute_exact_match,
    compute_field_counts,
    compute_micro_f1,
    evaluate_dual_state_consistency,
    load_base_state_by_id,
    normalize_clarification_flag,
    run_three_layer_guardrail_check,
)
from backend.models import apply_and_validate_layer2
from backend.solver import audit_schedule
from scripts.run_day4_llm_eval import (
    PURE_LLM_SYSTEM_PROMPT,
    TRANSLATION_SYSTEM_PROMPT,
    call_openai_compatible,
    extract_json_object,
    inspect_l1_l2,
    load_dotenv_if_present,
    sanitize_pure_llm_schedule,
)

HARD_PROMPT_EXTRA = """
4. 中文物料别名与口语批次映射规范：
   - 请对照摘要中 `materials` 的 `name` 字段识别物料编码（例如：“主壳体铸件”→R1，“精密主轴组件”→R2，“伺服控制模块”→R3，“液压阀组模块”或“专用密封套件”→以摘要内实际编号为准）。
   - 口语批次对应：“老库存 / 现货 / 手头现货 / 首批”→ `batch_id = 0`；“二批货 / 第二批 / 次批”→ `batch_id = 1`；“第三批 / 尾批 / 末批”→ `batch_id = 2`。
   - 相对工序号：某工件“最后一道工序 / 末序”对应其 `ops` 中最大的 `op_id`；“倒数第二道”对应次大的 `op_id`。
"""

OPT_B_SYSTEM_PROMPT = TRANSLATION_SYSTEM_PROMPT.rstrip() + "\n" + HARD_PROMPT_EXTRA.strip() + "\n"

PALETTE = {
    "navy": "#1B365D",
    "teal": "#2B7A78",
    "amber": "#D9822B",
    "red": "#C0392B",
    "purple": "#6C5B7B",
    "slate": "#5D6D7E",
    "grid": "#E2E6EA",
}

MODEL_COLORS = {
    "deepseek-chat": "#1B365D",
    "qwen4-max": "#2B7A78",
    "qwen4-35b-a3b": "#D9822B",
    "qwen3.8-max": "#6C5B7B",
    "qwen-plus": "#2B7A78",
    "qwen-turbo": "#D9822B",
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
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.6,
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


def _build_enriched_context_brief(state: Dict[str, Any]) -> Dict[str, Any]:
    """Enrich workshop brief with Chinese material names & job names without modifying backend."""
    return {
        "jobs": [
            {
                "job_id": j["job_id"],
                "name": j.get("name", j["job_id"]),
                "due_date": j["due_date"],
                "weight": j["weight"],
                "ops": [
                    {
                        "op_id": o["op_id"],
                        "machines": list(o["machines"].keys()),
                        "bom": o.get("bom", {}),
                    }
                    for o in j["operations"]
                ],
            }
            for j in state["jobs"]
        ],
        "machines": state["machines"],
        "materials": {
            r: {
                "name": m.get("name", r),
                "batches": [
                    {"batch_id": b["batch_id"], "arrival": b["arrival"], "qty": b["qty"]}
                    for b in m["batches"]
                ],
            }
            for r, m in state["materials"].items()
        },
    }


def _build_init_messages(case: Dict[str, Any], base_state: Dict[str, Any]) -> List[Dict[str, str]]:
    brief = _build_enriched_context_brief(base_state)
    user_msg = (
        f"当前车间状态摘要 ({case['base_instance_id']}):\n"
        f"{json.dumps(brief, ensure_ascii=False)}\n\n"
        f"调度员口语需求：\n{case['user_utterance']}\n\n"
        "请只输出严格 JSON："
    )
    return [
        {"role": "system", "content": OPT_B_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _build_repair_messages(
    case: Dict[str, Any],
    base_state: Dict[str, Any],
    prev_payload: Optional[Dict[str, Any]],
    failed_cids: List[str],
    errors: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    brief = _build_enriched_context_brief(base_state)
    user_msg = (
        f"当前车间状态摘要 ({case['base_instance_id']}):\n"
        f"{json.dumps(brief, ensure_ascii=False)}\n\n"
        f"原始调度员口语需求：\n{case['user_utterance']}\n\n"
        f"上一轮输出 JSON：\n{json.dumps(prev_payload, ensure_ascii=False)}\n\n"
        f"局部校验失败的 cid 列表：{failed_cids}\n"
        f"L1/L2 错误详情：\n{json.dumps(errors, ensure_ascii=False)}\n\n"
        "请仅针对报错 cid 修正参数并输出完整修正后的 JSON（若确认缺料或参数不存在请如实保留语义，不可随意删掉合理需求）。"
    )
    return [
        {"role": "system", "content": OPT_B_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_case_cached(
    case: Dict[str, Any],
    base_state: Dict[str, Any],
    model_cfg: Dict[str, Any],
    cache_dir: Path,
    max_repair_rounds: int,
    dataset_tag: str,
    api_failures: List[Dict[str, Any]],
    failures_lock: Optional[threading.Lock] = None,
) -> Tuple[Dict[str, Any], bool, int]:
    """Run or load cached translation + self-repair trajectory for one case."""
    cache_file = cache_dir / f"{case['case_id']}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8")), True, 0

    def _rec_fail(stage: str, msg: str) -> None:
        item = {
            "dataset": dataset_tag,
            "model": model_cfg["name"],
            "case_id": case["case_id"],
            "stage": stage,
            "error": msg[:300],
        }
        if failures_lock is not None:
            with failures_lock:
                api_failures.append(item)
        else:
            api_failures.append(item)

    calls_here = 0
    try:
        resp0 = call_openai_compatible(model_cfg, _build_init_messages(case, base_state), max_retries=2)
        calls_here += 1
    except Exception as exc:
        err_msg = str(exc)[:300]
        _rec_fail("translation_round_0", err_msg)
        empty = {
            "round": 0,
            "raw_content": "",
            "parsed_json": None,
            "l1_pass": False,
            "l2_pass": False,
            "error_count": 1,
            "has_deficit": False,
            "failed_cids": ["ROOT"],
            "errors": [{"cid": "ROOT", "code": "API_CALL_FAILED", "message": err_msg}],
            "latency_ms": 0.0,
            "total_tokens": 0,
            "accepted": False,
            "rollback_triggered": False,
            "api_failed": True,
        }
        return {
            "case_id": case["case_id"],
            "model_name": model_cfg["name"],
            "rounds_standard": [empty],
            "rounds_drago": [copy.deepcopy(empty)],
            "pure_llm_direct": None,
            "api_failed": True,
        }, False, 0

    pred0 = extract_json_object(resp0["content"])
    check0 = inspect_l1_l2(base_state, pred0)
    rounds_standard: List[Dict[str, Any]] = [
        {
            "round": 0,
            "raw_content": resp0["content"],
            "parsed_json": pred0,
            "l1_pass": check0["l1_pass"],
            "l2_pass": check0["l2_pass"],
            "error_count": check0["error_count"],
            "has_deficit": check0["has_deficit"],
            "failed_cids": check0["failed_cids"],
            "errors": check0["errors"],
            "latency_ms": resp0["latency_ms"],
            "total_tokens": resp0["total_tokens"],
            "accepted": True,
            "rollback_triggered": False,
        }
    ]
    rounds_drago: List[Dict[str, Any]] = [copy.deepcopy(rounds_standard[0])]

    curr_std, curr_std_chk = pred0, check0
    best_drago, best_drago_chk = pred0, check0
    had_repair_api_failure = False

    for r_idx in range(1, max_repair_rounds + 1):
        need_std = (not curr_std_chk["l1_pass"] or not curr_std_chk["l2_pass"]) and not curr_std_chk["has_deficit"]
        need_drago = (not best_drago_chk["l1_pass"] or not best_drago_chk["l2_pass"]) and not best_drago_chk["has_deficit"]
        if not need_std and not need_drago:
            break

        target_payload = best_drago if need_drago else curr_std
        target_chk = best_drago_chk if need_drago else curr_std_chk

        try:
            r_resp = call_openai_compatible(
                model_cfg,
                _build_repair_messages(case, base_state, target_payload, target_chk["failed_cids"], target_chk["errors"]),
                max_retries=2,
            )
            calls_here += 1
        except Exception as exc:
            had_repair_api_failure = True
            _rec_fail(f"translation_round_{r_idx}", str(exc))
            break

        cand_json = extract_json_object(r_resp["content"])
        cand_chk = inspect_l1_l2(base_state, cand_json)

        if need_std:
            curr_std, curr_std_chk = cand_json, cand_chk
            rounds_standard.append(
                {
                    "round": r_idx,
                    "raw_content": r_resp["content"],
                    "parsed_json": cand_json,
                    "l1_pass": cand_chk["l1_pass"],
                    "l2_pass": cand_chk["l2_pass"],
                    "error_count": cand_chk["error_count"],
                    "has_deficit": cand_chk["has_deficit"],
                    "failed_cids": cand_chk["failed_cids"],
                    "errors": cand_chk["errors"],
                    "latency_ms": r_resp["latency_ms"],
                    "total_tokens": r_resp["total_tokens"],
                    "accepted": True,
                    "rollback_triggered": False,
                }
            )

        if need_drago:
            strict_better = cand_chk["error_count"] < best_drago_chk["error_count"]
            no_new_deficit = (not cand_chk["has_deficit"]) or best_drago_chk["has_deficit"]
            accepted = strict_better and no_new_deficit
            if accepted:
                best_drago, best_drago_chk = cand_json, cand_chk
            rounds_drago.append(
                {
                    "round": r_idx,
                    "raw_content": r_resp["content"],
                    "parsed_json": best_drago,
                    "candidate_error_count": cand_chk["error_count"],
                    "l1_pass": best_drago_chk["l1_pass"],
                    "l2_pass": best_drago_chk["l2_pass"],
                    "error_count": best_drago_chk["error_count"],
                    "has_deficit": best_drago_chk["has_deficit"],
                    "failed_cids": best_drago_chk["failed_cids"],
                    "errors": best_drago_chk["errors"],
                    "latency_ms": r_resp["latency_ms"],
                    "total_tokens": r_resp["total_tokens"],
                    "accepted": accepted,
                    "rollback_triggered": not accepted,
                }
            )

    rec = {
        "case_id": case["case_id"],
        "model_name": model_cfg["name"],
        "rounds_standard": rounds_standard,
        "rounds_drago": rounds_drago,
        "pure_llm_direct": None,
    }
    if not had_repair_api_failure:
        _atomic_write_json(cache_file, rec)
    return rec, False, calls_here


def run_pure_llm_cached(
    case: Dict[str, Any],
    base_state: Dict[str, Any],
    model_cfg: Dict[str, Any],
    cached_rec: Dict[str, Any],
    cache_file: Path,
    dataset_tag: str,
    api_failures: List[Dict[str, Any]],
    failures_lock: Optional[threading.Lock] = None,
) -> Tuple[Dict[str, Any], int]:
    if cached_rec.get("pure_llm_direct") is not None:
        return cached_rec["pure_llm_direct"], 0

    l2_ok, target_state, _, _ = apply_and_validate_layer2(copy.deepcopy(base_state), case["gold_json"])
    if not l2_ok:
        target_state = copy.deepcopy(base_state)

    pure_cfg = dict(model_cfg)
    pure_cfg["timeout_sec"] = max(150.0, float(model_cfg.get("timeout_sec", 90.0)))

    prompt = [
        {"role": "system", "content": PURE_LLM_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"目标排程状态 ({case['base_instance_id']} + {case['case_id']}):\n"
                f"{json.dumps(target_state, ensure_ascii=False)}\n\n"
                "请直接输出包含 schedule 列表的完整 JSON："
            ),
        },
    ]
    try:
        resp = call_openai_compatible(pure_cfg, prompt, max_retries=2)
    except Exception as exc:
        err_msg = str(exc)[:300]
        item = {
            "dataset": dataset_tag,
            "model": model_cfg["name"],
            "case_id": case["case_id"],
            "stage": "pure_llm_direct",
            "error": err_msg,
        }
        if failures_lock is not None:
            with failures_lock:
                api_failures.append(item)
        else:
            api_failures.append(item)
        fallback_v = max(1, len(target_state.get("jobs", [])))
        return {
            "case_id": case["case_id"],
            "feasible": False,
            "violation_count": fallback_v,
            "format_violations": fallback_v,
            "latency_ms": 0.0,
            "total_tokens": 0,
            "api_failed": True,
        }, 0

    parsed = extract_json_object(resp["content"]) or {}
    clean_schedule, format_viols = sanitize_pure_llm_schedule(parsed.get("schedule"))
    if clean_schedule:
        try:
            audit = audit_schedule(target_state, clean_schedule, enable_kitting=True)
        except Exception:
            audit = {"feasible": False, "violation_count": max(1, len(target_state.get("jobs", [])))}
        total_viols = int(audit.get("violation_count", 0)) + format_viols
    else:
        total_viols = max(1, len(target_state.get("jobs", []))) + format_viols

    pure_res = {
        "case_id": case["case_id"],
        "feasible": total_viols == 0 and len(clean_schedule) > 0,
        "violation_count": total_viols,
        "format_violations": format_viols,
        "latency_ms": resp["latency_ms"],
        "total_tokens": resp["total_tokens"],
    }
    cached_rec["pure_llm_direct"] = pure_res
    if not cached_rec.get("api_failed"):
        _atomic_write_json(cache_file, cached_rec)
    return pure_res, 1


def evaluate_dataset_for_model(
    dataset_name: str,
    cases: List[Dict[str, Any]],
    hidden_states: Dict[str, Any],
    model_cfg: Dict[str, Any],
    cache_root: Path,
    max_repair_rounds: int,
    pure_llm_limit: int,
    solver_time_limit: float,
    api_failures: List[Dict[str, Any]],
    workers: int = 4,
) -> Dict[str, Any]:
    """Two-phase evaluation: Phase 1 concurrent API fetch + caching; Phase 2 sequential CP-SAT scoring."""
    m_name = model_cfg["name"]
    m_cache_dir = cache_root / m_name
    gold_cache_path = cache_root / "_gold_solver_cache.json"
    gold_solver_cache: Dict[str, Dict[str, Any]] = (
        json.loads(gold_cache_path.read_text(encoding="utf-8")) if gold_cache_path.exists() else {}
    )
    base_states = {bid: load_base_state_by_id(bid) for bid in {c["base_instance_id"] for c in cases}}

    ab_candidates = [c for c in cases if c["category"] in {"SINGLE", "COMPOSITE"}]
    pure_ids = {c["case_id"] for c in ab_candidates[:pure_llm_limit]} if pure_llm_limit > 0 else set()

    # Phase 1: Bounded concurrent API fetching & atomic disk caching
    failures_lock = threading.Lock()
    progress_lock = threading.Lock()
    records_by_cid: Dict[str, Dict[str, Any]] = {}
    pure_by_cid: Dict[str, Dict[str, Any]] = {}
    cache_hits = 0
    new_calls = 0
    completed_fetch = 0

    def _fetch_one(c: Dict[str, Any]) -> None:
        nonlocal cache_hits, new_calls, completed_fetch
        cid = c["case_id"]
        bs = base_states[c["base_instance_id"]]
        rec, hit, calls_here = run_case_cached(
            c, bs, model_cfg, m_cache_dir, max_repair_rounds, dataset_name, api_failures, failures_lock=failures_lock
        )
        p_res = None
        p_calls = 0
        if cid in pure_ids and not rec.get("api_failed"):
            p_res, p_calls = run_pure_llm_cached(
                c, bs, model_cfg, rec, m_cache_dir / f"{cid}.json", dataset_name, api_failures, failures_lock=failures_lock
            )
        with progress_lock:
            records_by_cid[cid] = rec
            if p_res is not None:
                pure_by_cid[cid] = p_res
            if hit:
                cache_hits += 1
            new_calls += calls_here + p_calls
            completed_fetch += 1
            if completed_fetch % 5 == 0 or completed_fetch == len(cases):
                print(
                    f"[{dataset_name}][{m_name}] fetched {completed_fetch}/{len(cases)} "
                    f"(cache_hits={cache_hits}, new_calls={new_calls})",
                    flush=True,
                )

    max_w = max(1, min(int(workers), len(cases)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(_fetch_one, c) for c in cases]
        for fut in as_completed(futs):
            fut.result()

    # Phase 2: Sequential deterministic CP-SAT & metric scoring
    pure_records: List[Dict[str, Any]] = []
    arm_records: Dict[str, List[Dict[str, Any]]] = {"1shot": [], "l12": [], "full": []}
    round_stats: Dict[int, Dict[str, Any]] = {
        r: {"l1_l2_ok": 0, "em": 0, "tp": 0, "pt": 0, "gt": 0, "dual_ok": 0, "rollbacks": 0}
        for r in range(max_repair_rounds + 1)
    }

    repair_triggers = 0
    repair_successes = 0
    em_gained = 0
    total_drago_rollbacks = 0
    latencies: List[float] = []
    tokens_total = 0

    for idx, c in enumerate(cases):
        cid = c["case_id"]
        bs = base_states[c["base_instance_id"]]
        hs = hidden_states.get(c["hidden_instance_id"]) if c.get("hidden_instance_id") else None

        rec = records_by_cid[cid]
        if cid in pure_by_cid:
            pure_records.append(pure_by_cid[cid])

        r_std = rec["rounds_standard"]
        r_drago = rec["rounds_drago"]
        latencies.append(sum(float(x.get("latency_ms", 0.0)) for x in r_drago))
        tokens_total += sum(int(x.get("total_tokens", 0)) for x in r_drago)

        # Telemetry on Round 0 -> final DRAGO
        r0 = r_drago[0]
        rfinal = r_drago[-1]
        triggered = (not r0["l1_pass"] or not r0["l2_pass"]) and not r0["has_deficit"]
        if triggered:
            repair_triggers += 1
            if rfinal["l1_pass"] and rfinal["l2_pass"]:
                repair_successes += 1
            if (not compute_exact_match(r0["parsed_json"], c["gold_json"])) and compute_exact_match(rfinal["parsed_json"], c["gold_json"]):
                em_gained += 1
        total_drago_rollbacks += sum(1 for x in r_drago[1:] if x.get("rollback_triggered"))

        # Evaluate 3 guardrail arms cleanly
        for arm_key, snap, use_l3 in (
            ("1shot", r_std[0], False),
            ("l12", r_std[-1], False),
            ("full", r_drago[-1], True),
        ):
            pred = snap["parsed_json"]
            gold = c["gold_json"]
            cat = c["category"]
            em = compute_exact_match(pred, gold)
            cnt = compute_field_counts(pred, gold)

            dual_ok = False
            exec_viols = 0
            c1_hit = False
            c2_l3_hit = False
            c2_sem_hit = False
            c3_hit = False

            if cat in {"SINGLE", "COMPOSITE"}:
                d = evaluate_dual_state_consistency(c, pred, bs, hs, gold_solver_cache, time_limit_sec=solver_time_limit)
                dual_ok = bool(d["dual_state_consistent"])
                exec_viols = int(((d.get("base") or {}).get("pred") or {}).get("violation_count", 1))
            elif cat == "DEFICIT":
                c1_hit = bool(snap.get("has_deficit", False))
            elif cat == "CONFLICT":
                if normalize_clarification_flag(pred):
                    c2_sem_hit = True
                if use_l3:
                    res = run_three_layer_guardrail_check(bs, pred, time_limit_sec=solver_time_limit)
                    c2_l3_hit = (
                        res["l1_pass"]
                        and res["l2_pass"]
                        and res["l3_status"] == "INFEASIBLE"
                        and len(res["conflict_core"]) > 0
                    )
            elif cat == "AMBIGUOUS":
                c3_hit = normalize_clarification_flag(pred)

            arm_records[arm_key].append(
                {
                    "case_id": cid,
                    "category": cat,
                    "is_kitting_related": bool(c.get("is_kitting_related", False)),
                    "exact_match": em,
                    "tp": cnt["tp"],
                    "pred_total": cnt["pred_total"],
                    "gold_total": cnt["gold_total"],
                    "dual_ok": dual_ok,
                    "exec_viols": exec_viols,
                    "c1_hit": c1_hit,
                    "c2_l3_hit": c2_l3_hit,
                    "c2_sem_hit": c2_sem_hit,
                    "c2_any_hit": c2_l3_hit or c2_sem_hit,
                    "c3_hit": c3_hit,
                }
            )

        # Round-by-round DRAGO convergence trajectory
        for r in range(max_repair_rounds + 1):
            snap = r_drago[r] if r < len(r_drago) else r_drago[-1]
            if snap["l1_pass"] and snap["l2_pass"]:
                round_stats[r]["l1_l2_ok"] += 1
            if compute_exact_match(snap["parsed_json"], c["gold_json"]):
                round_stats[r]["em"] += 1
            rcnt = compute_field_counts(snap["parsed_json"], c["gold_json"])
            round_stats[r]["tp"] += rcnt["tp"]
            round_stats[r]["pt"] += rcnt["pred_total"]
            round_stats[r]["gt"] += rcnt["gold_total"]
            if r < len(r_drago) and r_drago[r].get("rollback_triggered"):
                round_stats[r]["rollbacks"] += 1
            if c["category"] in {"SINGLE", "COMPOSITE"}:
                if r >= len(r_drago) - 1:
                    if arm_records["full"][-1]["dual_ok"]:
                        round_stats[r]["dual_ok"] += 1
                else:
                    dsnap = evaluate_dual_state_consistency(c, snap["parsed_json"], bs, hs, gold_solver_cache, time_limit_sec=solver_time_limit)
                    if dsnap["dual_state_consistent"]:
                        round_stats[r]["dual_ok"] += 1

        if (idx + 1) % 30 == 0 or (idx + 1) == len(cases):
            print(f"[{dataset_name}][{m_name}] scored {idx + 1}/{len(cases)}", flush=True)

    gold_cache_path.parent.mkdir(parents=True, exist_ok=True)
    gold_cache_path.write_text(json.dumps(gold_solver_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _summarize_arm(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        ab = [r for r in recs if r["category"] in {"SINGLE", "COMPOSITE"}]
        kit = [r for r in recs if r["is_kitting_related"]]
        c1 = [r for r in recs if r["category"] == "DEFICIT"]
        c2 = [r for r in recs if r["category"] == "CONFLICT"]
        c3 = [r for r in recs if r["category"] == "AMBIGUOUS"]

        _, _, f1 = compute_micro_f1(sum(r["tp"] for r in recs), sum(r["pred_total"] for r in recs), sum(r["gold_total"] for r in recs))
        _, _, kf1 = compute_micro_f1(sum(r["tp"] for r in kit), sum(r["pred_total"] for r in kit), sum(r["gold_total"] for r in kit))
        return {
            "n": n,
            "n_ab": len(ab),
            "em_pct": round(sum(1 for r in recs if r["exact_match"]) / max(1, n) * 100.0, 2),
            "field_f1_pct": f1,
            "kit_f1_pct": kf1,
            "dual_state_pct": round(sum(1 for r in ab if r["dual_ok"]) / max(1, len(ab)) * 100.0, 2),
            "exec_viol_rate_pct": round(sum(1 for r in ab if r["exec_viols"] > 0) / max(1, len(ab)) * 100.0, 2),
            "exec_mean_viol": round(sum(r["exec_viols"] for r in ab) / max(1, len(ab)), 2),
            "c1_pct": round(sum(1 for r in c1 if r["c1_hit"]) / max(1, len(c1)) * 100.0, 2) if c1 else None,
            "c2_l3_pct": round(sum(1 for r in c2 if r["c2_l3_hit"]) / max(1, len(c2)) * 100.0, 2) if c2 else None,
            "c2_any_pct": round(sum(1 for r in c2 if r["c2_any_hit"]) / max(1, len(c2)) * 100.0, 2) if c2 else None,
            "c3_pct": round(sum(1 for r in c3 if r["c3_hit"]) / max(1, len(c3)) * 100.0, 2) if c3 else None,
        }

    n_cases = len(cases)
    n_ab = max(1, len(ab_candidates))
    convergence_rounds = []
    for r in range(max_repair_rounds + 1):
        st_r = round_stats[r]
        _, _, rf1 = compute_micro_f1(st_r["tp"], st_r["pt"], st_r["gt"])
        convergence_rounds.append(
            {
                "round": r,
                "l1_l2_pass_pct": round(st_r["l1_l2_ok"] / max(1, n_cases) * 100.0, 2),
                "exact_match_pct": round(st_r["em"] / max(1, n_cases) * 100.0, 2),
                "field_f1_pct": rf1,
                "dual_state_pct": round(st_r["dual_ok"] / n_ab * 100.0, 2),
                "rollbacks": st_r["rollbacks"],
            }
        )

    pure_summary = None
    if pure_records:
        pn = len(pure_records)
        p_vr = round(sum(1 for x in pure_records if x["violation_count"] > 0) / pn * 100.0, 2)
        p_mv = round(sum(x["violation_count"] for x in pure_records) / pn, 2)
        pure_summary = {"n": pn, "exec_viol_rate_pct": p_vr, "exec_mean_viol": p_mv, "feasible_pct": round(100.0 - p_vr, 2)}

    return {
        "dataset": dataset_name,
        "model": m_name,
        "cache_hits": cache_hits,
        "new_calls": new_calls,
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "total_tokens": tokens_total,
        "repair_telemetry": {
            "triggers": repair_triggers,
            "successes": repair_successes,
            "em_gained": em_gained,
            "drago_rollbacks": total_drago_rollbacks,
        },
        "pure_llm": pure_summary,
        "arms": {k: _summarize_arm(v) for k, v in arm_records.items()},
        "convergence": convergence_rounds,
    }


def build_tables_and_fig4_v2(
    std_results: Dict[str, Dict[str, Any]],
    hard_results: Dict[str, Dict[str, Any]],
    model_names: List[str],
    tables_dir: Path,
    figs_dir: Path,
) -> None:
    # ---------------- Paper Table 3 v2: Multi-Model Standard-150 vs Hard-30 ----------------
    t3_rows: List[Dict[str, Any]] = []
    for m_name in model_names:
        for tag, res_map in (("标准集 (150例)", std_results), ("高噪声困难集 (30例)", hard_results)):
            if m_name not in res_map:
                continue
            r = res_map[m_name]
            full = r["arms"]["full"]
            c1_str = f"{full['c1_pct']:.1f}%" if full["c1_pct"] is not None else "-"
            c2_str = f"{full['c2_l3_pct']:.1f}% / {full['c2_any_pct']:.1f}%" if full["c2_l3_pct"] is not None else "-"
            c3_str = f"{full['c3_pct']:.1f}%" if full["c3_pct"] is not None else "-"
            t3_rows.append(
                {
                    "model": m_name,
                    "dataset": tag,
                    "em": f"{full['em_pct']:.2f}%",
                    "f1": f"{full['field_f1_pct']:.2f}%",
                    "kf1": f"{full['kit_f1_pct']:.2f}%",
                    "dual": f"{full['dual_state_pct']:.2f}%",
                    "c1": c1_str,
                    "c2": c2_str,
                    "c3": c3_str,
                    "lat": f"{r['avg_latency_ms']:.0f}",
                    "tok": f"{r['total_tokens']}",
                }
            )

    cols_t3 = [
        ("model", "模型"),
        ("dataset", "评测基准集"),
        ("em", "声明 EM"),
        ("f1", "字段 F1"),
        ("kf1", "齐套 F1"),
        ("dual", "双状态一致率 (A+B)"),
        ("c1", "C1 缺料拦截"),
        ("c2", "C2 冲突 (L3/总捕获)"),
        ("c3", "C3 歧义澄清"),
        ("lat", "均耗时 (ms)"),
        ("tok", "总 Tokens"),
    ]
    write_table_pair(
        t3_rows,
        cols_t3,
        tables_dir / "paper_table3_v2_multimodel.csv",
        tables_dir / "paper_table3_v2_multimodel.md",
        "表 3v2 多大模型在 150 条标准集与 30 条高噪声困难集上的全量评测对比（Full L1–L3）",
        "困难集包含物料中文别名/口语批次指代、倒装长复合句及隐蔽冲突；C2 列同时报告 L3 冲突核心定位率与含语义预判总捕获率。",
    )

    # ---------------- Paper Table 4 v2: Multi-Model Guardrail & Self-Repair Ablation ----------------
    t4_rows: List[Dict[str, Any]] = []
    for m_name in model_names:
        sr = std_results.get(m_name)
        hr = hard_results.get(m_name)
        if not sr and not hr:
            continue

        # Pure-LLM Direct row (from Standard-150 30-case A+B contrast)
        if sr and sr["pure_llm"] is not None:
            p = sr["pure_llm"]
            t4_rows.append(
                {
                    "model": m_name,
                    "arm": f"Pure-LLM Direct (n={p['n']} A+B)",
                    "viol_rate": f"{p['exec_viol_rate_pct']:.2f}%",
                    "mean_viol": f"{p['exec_mean_viol']:.2f}",
                    "std_em": "-",
                    "hard_em": "-",
                    "repair_gain": "-",
                    "rollbacks": "-",
                    "c2": "不适用",
                }
            )

        for arm_key, arm_label in (
            ("1shot", "1-Shot No-Repair"),
            ("l12", "L1+L2 Repair Only"),
            ("full", "Full L1-L3 (with DRAGO)"),
        ):
            s_arm = sr["arms"][arm_key] if sr else None
            h_arm = hr["arms"][arm_key] if hr else None
            # Executable violations reported strictly on executable subset (A+B + Hard executable)
            if sr and hr:
                vr = s_arm["exec_viol_rate_pct"]
                mv = s_arm["exec_mean_viol"]
            else:
                ref = s_arm or h_arm
                vr, mv = ref["exec_viol_rate_pct"], ref["exec_mean_viol"]

            if arm_key == "1shot":
                gain_str = "0 / 0 (基线)"
                rb_str = "0"
            else:
                st_t = sr["repair_telemetry"] if sr else {"triggers": 0, "successes": 0, "drago_rollbacks": 0}
                ht_t = hr["repair_telemetry"] if hr else {"triggers": 0, "successes": 0, "drago_rollbacks": 0}
                trig = st_t["triggers"] + ht_t["triggers"]
                succ = st_t["successes"] + ht_t["successes"]
                gain_str = f"标准 {st_t['successes']}/{st_t['triggers']} ; 困难 {ht_t['successes']}/{ht_t['triggers']} (共 {succ}/{trig})"
                rb_str = f"{st_t['drago_rollbacks'] + ht_t['drago_rollbacks']}" if arm_key == "full" else "0 (未启用)"

            c2_ref = s_arm if s_arm else h_arm
            c2_str = f"{c2_ref['c2_l3_pct']:.1f}% / {c2_ref['c2_any_pct']:.1f}%" if c2_ref["c2_l3_pct"] is not None else "-"
            t4_rows.append(
                {
                    "model": m_name,
                    "arm": arm_label,
                    "viol_rate": f"{vr:.2f}%",
                    "mean_viol": f"{mv:.2f}",
                    "std_em": f"{s_arm['em_pct']:.2f}%" if s_arm else "-",
                    "hard_em": f"{h_arm['em_pct']:.2f}%" if h_arm else "-",
                    "repair_gain": gain_str,
                    "rollbacks": rb_str,
                    "c2": c2_str,
                }
            )

    cols_t4 = [
        ("model", "模型"),
        ("arm", "消融方案"),
        ("viol_rate", "可执行排程违规率 (A+B)"),
        ("mean_viol", "均违规数 (条/例)"),
        ("std_em", "标准集 EM"),
        ("hard_em", "困难集 EM"),
        ("repair_gain", "自纠错修复 (成功/触发)"),
        ("rollbacks", "DRAGO 防退化回滚"),
        ("c2", "C2 冲突 (L3/总捕获)"),
    ]
    write_table_pair(
        t4_rows,
        cols_t4,
        tables_dir / "paper_table4_v2_ablation.csv",
        tables_dir / "paper_table4_v2_ablation.md",
        "表 4v2 三模型护栏消融、Pure-LLM 对比及困难集自纠错增益汇总",
        "可执行排程硬约束违规率严格在可执行样本（A+B）上审计；自纠错栏给出各模型在标准集/困难集上 L1/L2 报错触发后的修复成功比与 DRAGO 回滚拦截次数。",
    )

    # ---------------- Figure 4 v2: 3-Panel Multi-Model + Hard-30 Convergence ----------------
    active_models = [m for m in model_names if m in std_results or m in hard_results]
    n_m = len(active_models)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})

    # Panel (a): Pure-LLM Direct vs Full L1-L3 Executable Violation Rate
    xm = np.arange(n_m)
    wa = 0.34
    pure_vr = [std_results[m]["pure_llm"]["exec_viol_rate_pct"] if (m in std_results and std_results[m]["pure_llm"]) else 0.0 for m in active_models]
    pure_mv = [std_results[m]["pure_llm"]["exec_mean_viol"] if (m in std_results and std_results[m]["pure_llm"]) else 0.0 for m in active_models]
    full_vr = [std_results[m]["arms"]["full"]["exec_viol_rate_pct"] if m in std_results else hard_results[m]["arms"]["full"]["exec_viol_rate_pct"] for m in active_models]
    full_mv = [std_results[m]["arms"]["full"]["exec_mean_viol"] if m in std_results else hard_results[m]["arms"]["full"]["exec_mean_viol"] for m in active_models]

    b_p = ax1.bar(xm - wa / 2, pure_vr, width=wa, color=PALETTE["red"], alpha=0.88, label="Pure-LLM Direct (直出)")
    b_f = ax1.bar(xm + wa / 2, full_vr, width=wa, color=PALETTE["teal"], label="Full L1-L3 闭环 (本文)")
    for bar, vr, mv in zip(b_p, pure_vr, pure_mv):
        ax1.text(bar.get_x() + bar.get_width() / 2, vr + 2.5, f"{vr:.0f}%\n({mv:.1f}条)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["red"])
    for bar, vr, mv in zip(b_f, full_vr, full_mv):
        mv_txt = "0条" if mv == 0 else f"{mv:.1f}条"
        ax1.text(bar.get_x() + bar.get_width() / 2, vr + 2.5, f"{vr:.1f}%\n({mv_txt})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["teal"])
    ax1.set_ylim(0, 126)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(active_models, rotation=10 if n_m > 2 else 0)
    ax1.set_ylabel("可执行排程硬约束违规率 (%)")
    ax1.set_title("(a) 直出排程 vs L1-L3 闭环硬约束违规率")
    ax1.legend(loc="center right")

    # Panel (b): Standard-150 vs Hard-30 EM & Field F1
    wb = 0.155
    step_b = 0.178
    std_em = [std_results[m]["arms"]["full"]["em_pct"] if m in std_results else 0.0 for m in active_models]
    std_f1 = [std_results[m]["arms"]["full"]["field_f1_pct"] if m in std_results else 0.0 for m in active_models]
    hard_em = [hard_results[m]["arms"]["full"]["em_pct"] if m in hard_results else 0.0 for m in active_models]
    hard_f1 = [hard_results[m]["arms"]["full"]["field_f1_pct"] if m in hard_results else 0.0 for m in active_models]

    bs_e = ax2.bar(xm - 1.5 * step_b, std_em, width=wb, color=PALETTE["navy"], label="标准集 EM")
    bs_f = ax2.bar(xm - 0.5 * step_b, std_f1, width=wb, color="#4A6FA5", label="标准集 F1")
    bh_e = ax2.bar(xm + 0.5 * step_b, hard_em, width=wb, color=PALETTE["amber"], label="困难集 EM")
    bh_f = ax2.bar(xm + 1.5 * step_b, hard_f1, width=wb, color=PALETTE["teal"], label="困难集 F1")
    for bars, col in ((bs_e, PALETTE["navy"]), (bs_f, "#4A6FA5"), (bh_e, PALETTE["amber"]), (bh_f, PALETTE["teal"])):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col)
    if n_m == 1:
        ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(active_models, rotation=10 if n_m > 2 else 0)
    ax2.set_ylabel("准确率 (%)")
    ax2.set_title("(b) 标准集 (150例) vs 高噪声困难集 (30例)")
    ax2.legend(loc="lower right", ncol=2, fontsize=7.8)

    # Panel (c): Hard-30 Round 0 -> 1 -> 2 -> 3 Self-Repair Convergence Curves
    rounds_x = np.arange(4)
    l12_series: List[Tuple[str, List[float], str]] = []
    em_series: List[Tuple[str, List[float], str]] = []
    for idx, m in enumerate(active_models):
        src = hard_results.get(m) or std_results.get(m)
        conv = src["convergence"]
        col = MODEL_COLORS.get(m, PALETTE["purple"])
        l12_y = [pt["l1_l2_pass_pct"] for pt in conv]
        em_y = [pt["exact_match_pct"] for pt in conv]
        l12_series.append((m, l12_y, col))
        em_series.append((m, em_y, col))
        ms_l12 = max(4.2, 8.8 - idx * 2.1)
        lw_l12 = max(1.4, 2.5 - idx * 0.45)
        ax3.plot(rounds_x, l12_y, "-o", color=col, linewidth=lw_l12, markersize=ms_l12, zorder=3 + idx, label=f"{m} L1+L2通过")
        ax3.plot(rounds_x, em_y, "--s", color=col, linewidth=1.6, markersize=5.0, alpha=0.85, zorder=2 + idx, label=f"{m} 声明EM")

    # Non-overlapping endpoint annotations for L1+L2 and EM at R0 / R3
    all_l12_vals = [v for _, ys, _ in l12_series for v in (ys[0], ys[3])]
    if all_l12_vals and max(all_l12_vals) - min(all_l12_vals) < 0.05:
        v0 = all_l12_vals[0]
        ax3.annotate(
            f"三模型 L1+L2 均达 {v0:.1f}%",
            xy=(1.5, v0),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#1A202C",
            fontweight="bold",
        )
    else:
        for rx in (0, 3):
            pts = sorted([(ys[rx], m, col) for m, ys, col in l12_series], key=lambda t: t[0])
            placed_y: List[float] = []
            for val, _, col in pts:
                y_draw = val + 2.2
                while any(abs(y_draw - py) < 3.4 for py in placed_y):
                    y_draw += 3.4
                placed_y.append(y_draw)
                ax3.text(rx + (-0.08 if rx == 0 else 0.08), y_draw, f"{val:.1f}%", ha="right" if rx == 0 else "left", va="center", fontsize=7.4, fontweight="bold", color=col)

    for rx, ha_dir, x_off in ((0, "right", -0.09), (3, "left", 0.09)):
        pts = sorted([(ys[rx], m, col) for m, ys, col in em_series], key=lambda t: t[0])
        placed_y = []
        for val, _, col in pts:
            y_draw = val
            for py in placed_y:
                if abs(y_draw - py) < 3.4:
                    y_draw = py + 3.4
            placed_y.append(y_draw)
            ax3.text(rx + x_off, y_draw, f"{val:.1f}%", ha=ha_dir, va="center", fontsize=7.4, fontweight="bold", color=col)

    ax3.set_xticks(rounds_x)
    ax3.set_xticklabels(["R0\n(1-Shot)", "R1\n(纠错1)", "R2\n(纠错2)", "R3\n(纠错3)"])
    ax3.set_ylim(50, 108)
    ax3.set_xlim(-0.58, 3.58)
    ax3.set_ylabel("通过率 / 匹配率 (%)")
    ax3.set_title("(c) 困难集 Round 0→3 自纠错收敛曲线")
    ax3.legend(loc="lower center", fontsize=7.4, ncol=2, frameon=True)

    fig.suptitle("图 4v2 多模型直出违规消融、标准/困难集分层对比与 L1–L3 自纠错收敛曲线", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure_pair(fig, figs_dir / "fig4_llm_multimodel_convergence_v2")


def main() -> int:
    load_dotenv_if_present(PROJECT_ROOT / ".env")
    configure_academic_style()

    parser = argparse.ArgumentParser(description="Opt-B Multi-Model Standard-150 & Hard-30 Evaluation")
    parser.add_argument("--models-config", type=str, default="eval/models_config_opt_b.json")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model name filter")
    parser.add_argument("--limit", type=int, default=None, help="Limit cases for quick pilot")
    parser.add_argument("--pure-llm-limit", type=int, default=30)
    parser.add_argument("--max-repair-rounds", type=int, default=3)
    parser.add_argument("--solver-time-limit", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4, help="Concurrent API fetch threads per model")
    parser.add_argument("--skip-standard", action="store_true")
    parser.add_argument("--skip-hard", action="store_true")
    args = parser.parse_args()

    cfg_raw = json.loads((PROJECT_ROOT / args.models_config).read_text(encoding="utf-8"))
    allowed = {x.strip() for x in args.models.split(",")} if args.models else None
    runnable_cfgs: List[Dict[str, Any]] = []
    for item in cfg_raw["models"]:
        if allowed and item["name"] not in allowed:
            continue
        env_name = item.get("api_key_env", "")
        has_key = bool(os.environ.get(env_name, "").strip()) if env_name else False
        # Allow deepseek-chat standard set cache reuse even if no key, though here we require key for new Hard-30 calls
        if not has_key:
            print(f"[SKIP] {item['name']}: env {env_name} not set", flush=True)
            continue
        runnable_cfgs.append(item)

    if not runnable_cfgs:
        print("ERROR: No runnable models configured.", file=sys.stderr)
        return 1

    std_cases = [json.loads(line) for line in (PROJECT_ROOT / "eval/dataset_150_gold.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    hard_cases = [json.loads(line) for line in (PROJECT_ROOT / "eval/dataset_30_hard.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    hidden_states = json.loads((PROJECT_ROOT / "eval/hidden_states.json").read_text(encoding="utf-8"))["states"]

    if args.limit is not None:
        std_cases = std_cases[: min(args.limit, len(std_cases))]
        hard_cases = hard_cases[: min(args.limit, len(hard_cases))]

    std_cache_root = PROJECT_ROOT / "experiments/day4_llm_real/cache"
    hard_cache_root = PROJECT_ROOT / "experiments/opt_b_hard30/cache"
    paper_v2 = PROJECT_ROOT / "experiments/paper_ready_v2"
    tables_dir = paper_v2 / "tables"
    figs_dir = paper_v2 / "figures"

    api_failures: List[Dict[str, Any]] = []
    std_results: Dict[str, Dict[str, Any]] = {}
    hard_results: Dict[str, Dict[str, Any]] = {}
    model_names = [m["name"] for m in runnable_cfgs]

    for mcfg in runnable_cfgs:
        m_name = mcfg["name"]
        if not args.skip_standard:
            std_results[m_name] = evaluate_dataset_for_model(
                "standard_150",
                std_cases,
                hidden_states,
                mcfg,
                std_cache_root,
                args.max_repair_rounds,
                args.pure_llm_limit,
                args.solver_time_limit,
                api_failures,
                workers=args.workers,
            )
        if not args.skip_hard:
            hard_results[m_name] = evaluate_dataset_for_model(
                "hard_30",
                hard_cases,
                hidden_states,
                mcfg,
                hard_cache_root,
                args.max_repair_rounds,
                0,
                args.solver_time_limit,
                api_failures,
                workers=args.workers,
            )

    build_tables_and_fig4_v2(std_results, hard_results, model_names, tables_dir, figs_dir)
    summary = {
        "runnable_models": model_names,
        "skipped_models": [m["name"] for m in cfg_raw["models"] if m["name"] not in model_names],
        "api_failure_count": len(api_failures),
        "api_failures": api_failures,
        "standard_150": std_results,
        "hard_30": hard_results,
    }
    (paper_v2 / "opt_b_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OPT_B_DONE: models={model_names}, api_failures={len(api_failures)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
