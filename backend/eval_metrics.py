"""Evaluation metrics and solver consistency engine for Day 4 LLM benchmarks.

Computes:
- Declaration Exact Match (order- and noise-insensitive)
- Fine-grained field-level micro Precision / Recall / F1 (Refai & Ahmed 2025 style)
- Kitting-specific accuracy (`is_kitting_related=True` subset)
- Dual-State Solver Consistency (`base_state` + `hidden_state` via CP-SAT)
- Boundary interception rates (C1 L2 deficit, C2 L3 conflict core, C3 clarification)
- Hard-constraint Audit Violation Rate via `audit_schedule(..., enable_kitting=True)`
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from backend.benchmark_loader import load_benchmark_instance
from backend.models import apply_and_validate_layer2, validate_layer1_schema
from backend.sample_data import get_base_instance
from backend.solver import audit_schedule, solve_fjsp_kitting

NOISE_KEYS: Set[str] = {
    "cid",
    "name",
    "reason",
    "description",
    "note",
    "notes",
    "label",
    "comment",
    "explanation",
}

RELEVANT_BOUNDARY_CATEGORIES = {"DEFICIT", "CONFLICT", "AMBIGUOUS"}


def load_base_state_by_id(instance_id: str) -> Dict[str, Any]:
    """Load a fresh copy of `BASE_INSTANCE` or benchmark `MK01`..`MK10`."""
    if instance_id == "MK01-Kit-6x5":
        return get_base_instance()
    return load_benchmark_instance(instance_id)


def normalize_clarification_flag(payload: Optional[Dict[str, Any]]) -> bool:
    """Normalize clarification flag across gold (`bool`) and parser (`list`) formats."""
    if not isinstance(payload, dict):
        return False
    raw = payload.get("clarification_needed")
    if isinstance(raw, bool):
        flag = raw
    elif isinstance(raw, (list, tuple, set)):
        flag = len([x for x in raw if str(x).strip()]) > 0
    elif isinstance(raw, str):
        flag = raw.strip().lower() in {"true", "1", "yes"}
    else:
        flag = bool(raw)
    questions = payload.get("clarification_questions")
    if isinstance(questions, list) and len([q for q in questions if str(q).strip()]) > 0:
        flag = True
    return flag


def _normalize_scalar(value: Any) -> Any:
    """Normalize ints/floats/strings deterministically for canonical comparison."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return round(value, 6)
    if isinstance(value, str):
        return value.strip()
    return value


def _canonicalize_value(value: Any, drop_noise: bool = True) -> Any:
    """Recursively canonicalize lists/dicts while stripping descriptive noise keys."""
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k in sorted(value.keys()):
            if drop_noise and k in NOISE_KEYS:
                continue
            v = value[k]
            if v is None:
                continue
            cleaned[k] = _canonicalize_value(v, drop_noise=drop_noise)
        return cleaned
    if isinstance(value, list):
        # Preserve op_id ordering for RUSH_ORDER_INSERT operations if present,
        # otherwise sort stringified representations so list ordering does not penalize.
        if value and all(isinstance(item, dict) and "op_id" in item for item in value):
            items = [_canonicalize_value(item, drop_noise=drop_noise) for item in value]
            items.sort(key=lambda x: int(x.get("op_id", 0)))
            return items
        items = [_canonicalize_value(item, drop_noise=drop_noise) for item in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return _normalize_scalar(value)


def canonicalize_operation(op: Dict[str, Any]) -> Dict[str, Any]:
    """Strip noise fields (`cid`, `name`, etc.) and normalize an atomic operation dict."""
    if not isinstance(op, dict):
        return {}
    return _canonicalize_value(op, drop_noise=True)


def canonicalize_payload(payload: Optional[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Return `(clarification_flag, sorted_canonical_op_json_list)` for Exact Match."""
    if not isinstance(payload, dict):
        return (False, ["__INVALID_PAYLOAD__"])
    clar = normalize_clarification_flag(payload)
    ops_raw = payload.get("operations")
    if not isinstance(ops_raw, list):
        ops_raw = []
    if clar:
        # Clarification predictions do not execute operations.
        return (True, [])
    canon_ops = [
        json.dumps(canonicalize_operation(op), sort_keys=True, ensure_ascii=False)
        for op in ops_raw
        if isinstance(op, dict)
    ]
    canon_ops.sort()
    return (False, canon_ops)


def compute_exact_match(pred_payload: Optional[Dict[str, Any]], gold_payload: Dict[str, Any]) -> bool:
    """Return True iff normalized clarification flag and canonical operation multiset match."""
    if not isinstance(pred_payload, dict):
        return False
    return canonicalize_payload(pred_payload) == canonicalize_payload(gold_payload)


def _flatten_op_triples(op: Dict[str, Any], op_type: str, prefix: str = "") -> List[Tuple[str, str, str]]:
    """Flatten a canonical operation dict into `(op_type, key_path, normalized_value)` triples."""
    triples: List[Tuple[str, str, str]] = []
    if not isinstance(op, dict):
        return triples
    for k in sorted(op.keys()):
        if k in NOISE_KEYS or k == "op_type":
            continue
        v = op[k]
        if v is None:
            continue
        key_path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            if not v:
                triples.append((op_type, key_path, "{}"))
            else:
                for sub_k in sorted(v.keys()):
                    sub_v = v[sub_k]
                    if sub_v is None:
                        continue
                    sub_path = f"{key_path}.{sub_k}"
                    if isinstance(sub_v, (dict, list)):
                        triples.append(
                            (
                                op_type,
                                sub_path,
                                json.dumps(_canonicalize_value(sub_v), sort_keys=True, ensure_ascii=False),
                            )
                        )
                    else:
                        triples.append((op_type, sub_path, str(_normalize_scalar(sub_v))))
        elif isinstance(v, list):
            if all(isinstance(item, dict) and "op_id" in item for item in v):
                for item in sorted(v, key=lambda x: int(x.get("op_id", 0))):
                    op_id = item.get("op_id", "?")
                    sub_prefix = f"{key_path}[op={op_id}]"
                    triples.extend(_flatten_op_triples(item, op_type, prefix=sub_prefix))
            else:
                norm_list = _canonicalize_value(v)
                triples.append(
                    (
                        op_type,
                        key_path,
                        json.dumps(norm_list, sort_keys=True, ensure_ascii=False),
                    )
                )
        else:
            triples.append((op_type, key_path, str(_normalize_scalar(v))))
    return triples


def extract_field_triples(payload: Optional[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Extract deduplicated multiset-indexed `(op_type, key, value)` triples from payload."""
    if not isinstance(payload, dict):
        return []
    clar = normalize_clarification_flag(payload)
    if clar:
        return [("CLARIFICATION", "clarification_needed", "true#0")]
    ops = payload.get("operations")
    if not isinstance(ops, list) or not ops:
        return [("CLARIFICATION", "clarification_needed", "false#0")]

    # Build canonical op strings to preserve duplicate-operation multiplicity safely.
    seen_counts: Dict[Tuple[str, str, str], int] = {}
    out: List[Tuple[str, str, str]] = []
    for op in ops:
        if not isinstance(op, dict):
            continue
        op_type = str(op.get("op_type", "UNKNOWN")).strip()
        canon_op = canonicalize_operation(op)
        raw_triples = _flatten_op_triples(canon_op, op_type=op_type)
        if not raw_triples:
            raw_triples = [(op_type, "__op_type_only__", op_type)]
        for triple in raw_triples:
            idx = seen_counts.get(triple, 0)
            seen_counts[triple] = idx + 1
            out.append((triple[0], triple[1], f"{triple[2]}#{idx}"))
    return out


def compute_field_counts(
    pred_payload: Optional[Dict[str, Any]], gold_payload: Dict[str, Any]
) -> Dict[str, int]:
    """Return TP, pred_count, gold_count for micro Precision/Recall/F1."""
    pred_set = set(extract_field_triples(pred_payload))
    gold_set = set(extract_field_triples(gold_payload))
    tp = len(pred_set & gold_set)
    return {"tp": tp, "pred_total": len(pred_set), "gold_total": len(gold_set)}


def compute_micro_f1(tp: int, pred_total: int, gold_total: int) -> Tuple[float, float, float]:
    """Return `(precision_pct, recall_pct, f1_pct)` in 0..100."""
    precision = (tp / pred_total) if pred_total > 0 else 0.0
    recall = (tp / gold_total) if gold_total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return (round(precision * 100.0, 2), round(recall * 100.0, 2), round(f1 * 100.0, 2))


def _canonical_solver_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Project post-Layer2 state to canonical solver/audit-relevant mathematical fields only."""
    jobs_out: List[Dict[str, Any]] = []
    for j in sorted(state.get("jobs", []), key=lambda x: str(x.get("job_id", ""))):
        ops_out: List[Dict[str, Any]] = []
        for o in sorted(j.get("operations", []), key=lambda x: int(x.get("op_id", 0))):
            machines_map = {
                str(m): int(d) for m, d in sorted((o.get("machines") or {}).items())
            }
            bom_map = {
                str(r): int(q)
                for r, q in sorted((o.get("bom") or {}).items())
                if int(q) > 0
            }
            ops_out.append(
                {
                    "op_id": int(o["op_id"]),
                    "machines": machines_map,
                    "bom": bom_map,
                }
            )
        jobs_out.append(
            {
                "job_id": str(j["job_id"]),
                "due_date": int(j["due_date"]),
                "weight": int(j.get("weight", 1)),
                "operations": ops_out,
            }
        )

    materials_out: Dict[str, List[Dict[str, int]]] = {}
    for rid in sorted((state.get("materials") or {}).keys()):
        batches = (state["materials"][rid] or {}).get("batches") or []
        materials_out[str(rid)] = sorted(
            [
                {
                    "batch_id": int(b["batch_id"]),
                    "arrival": int(b["arrival"]),
                    "qty": int(b["qty"]),
                }
                for b in batches
            ],
            key=lambda b: (b["batch_id"], b["arrival"], b["qty"]),
        )

    unavail_out = sorted(
        [
            {
                "machine": str(u["machine"]),
                "start": int(u["start"]),
                "end": int(u["end"]),
            }
            for u in state.get("machine_unavailable", [])
        ],
        key=lambda u: (u["machine"], u["start"], u["end"]),
    )

    rules_out = sorted(
        [
            {
                "job_id": str(r["job_id"]),
                "op_id": int(r["op_id"]),
                "machine": str(r["machine"]),
                "mode": str(r["mode"]),
            }
            for r in state.get("assignment_rules", [])
        ],
        key=lambda r: (r["job_id"], r["op_id"], r["machine"], r["mode"]),
    )

    kp_out = sorted(
        [
            {
                "job_id": str(kp["job_id"]),
                "op_id": int(kp["op_id"]),
                "material_id": str(kp["material_id"]),
                "batch_id": int(kp["batch_id"]),
                "qty": int(kp["qty"]),
            }
            for kp in state.get("kitting_priorities", [])
        ],
        key=lambda kp: (kp["job_id"], kp["op_id"], kp["material_id"], kp["batch_id"], kp["qty"]),
    )

    hd_out = sorted(
        [
            {
                "job_id": str(hd["job_id"]),
                "deadline": int(hd["deadline"]),
            }
            for hd in state.get("hard_deadlines", [])
        ],
        key=lambda hd: (hd["job_id"], hd["deadline"]),
    )

    obj = state.get("objective") or {}
    obj_out = {
        "mode": str(obj.get("mode", "WEIGHTED_SUM")),
        "alpha": int(obj.get("alpha", 1)) if obj.get("alpha") is not None else None,
        "beta": int(obj.get("beta", 2)) if obj.get("beta") is not None else None,
        "makespan_ub": int(obj["makespan_ub"]) if obj.get("makespan_ub") is not None else None,
    }

    return {
        "machines": sorted(str(m) for m in state.get("machines", [])),
        "jobs": jobs_out,
        "materials": materials_out,
        "machine_unavailable": unavail_out,
        "assignment_rules": rules_out,
        "kitting_priorities": kp_out,
        "hard_deadlines": hd_out,
        "objective": obj_out,
    }


def _state_digest(state: Dict[str, Any]) -> str:
    """Deterministic digest of canonical solver/audit-relevant fields."""
    raw = json.dumps(_canonical_solver_state(state), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_three_layer_guardrail_check(
    state: Dict[str, Any],
    payload: Optional[Dict[str, Any]],
    time_limit_sec: float = 5.0,
    reuse_if_state_digest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run L1 schema + L2 semantic/conservation + L3 CP-SAT solve + post-solve audit on `state`."""
    if not isinstance(payload, dict):
        return {
            "l1_pass": False,
            "l2_pass": False,
            "l2_codes": ["INVALID_JSON"],
            "l3_status": "SKIPPED",
            "objective_value": None,
            "makespan": None,
            "weighted_tardiness": None,
            "conflict_core": [],
            "audit_feasible": False,
            "violation_count": 1,
            "state_digest": None,
        }

    if normalize_clarification_flag(payload):
        return {
            "l1_pass": True,
            "l2_pass": True,
            "l2_codes": [],
            "l3_status": "CLARIFICATION",
            "objective_value": None,
            "makespan": None,
            "weighted_tardiness": None,
            "conflict_core": [],
            "audit_feasible": True,
            "violation_count": 0,
            "state_digest": None,
        }

    l1_ok, l1_errors = validate_layer1_schema(payload)
    if not l1_ok:
        return {
            "l1_pass": False,
            "l2_pass": False,
            "l2_codes": [str(e.get("code", "L1_ERROR")) for e in l1_errors],
            "l3_status": "SKIPPED",
            "objective_value": None,
            "makespan": None,
            "weighted_tardiness": None,
            "conflict_core": [],
            "audit_feasible": False,
            "violation_count": max(1, len(l1_errors)),
            "state_digest": None,
        }

    l2_ok, next_state, l2_errors, _ = apply_and_validate_layer2(copy.deepcopy(state), payload)
    if not l2_ok:
        return {
            "l1_pass": True,
            "l2_pass": False,
            "l2_codes": [str(e.get("code", "L2_ERROR")) for e in l2_errors],
            "l3_status": "SKIPPED",
            "objective_value": None,
            "makespan": None,
            "weighted_tardiness": None,
            "conflict_core": [],
            "audit_feasible": False,
            "violation_count": max(1, len(l2_errors)),
            "state_digest": None,
        }

    digest = _state_digest(next_state)
    if (
        reuse_if_state_digest is not None
        and reuse_if_state_digest.get("state_digest") == digest
        and reuse_if_state_digest.get("l3_status") in {"OPTIMAL", "FEASIBLE", "INFEASIBLE"}
    ):
        reused = copy.deepcopy(reuse_if_state_digest)
        return reused

    sol = solve_fjsp_kitting(next_state, time_limit_sec=time_limit_sec, enable_kitting=True)
    status = str(sol.get("status", "UNKNOWN"))
    schedule = sol.get("schedule") or []
    audit = audit_schedule(next_state, schedule, enable_kitting=True) if schedule else {
        "feasible": status == "INFEASIBLE",
        "violation_count": 0 if status == "INFEASIBLE" else 1,
    }
    return {
        "l1_pass": True,
        "l2_pass": True,
        "l2_codes": [],
        "l3_status": status,
        "objective_value": sol.get("objective_value"),
        "makespan": sol.get("makespan"),
        "weighted_tardiness": sol.get("weighted_tardiness"),
        "conflict_core": sol.get("conflict_core") or [],
        "audit_feasible": bool(audit.get("feasible", False)) if schedule else False,
        "violation_count": int(audit.get("violation_count", 0)),
        "state_digest": digest,
    }


def _relative_obj_match(pred_obj: Any, gold_obj: Any, tol: float = 0.01) -> bool:
    if pred_obj is None or gold_obj is None:
        return False
    p = float(pred_obj)
    g = float(gold_obj)
    denom = max(abs(g), 1.0)
    return abs(p - g) / denom <= tol


def evaluate_dual_state_consistency(
    case: Dict[str, Any],
    pred_payload: Optional[Dict[str, Any]],
    base_state: Dict[str, Any],
    hidden_state: Optional[Dict[str, Any]],
    gold_solver_cache: Dict[str, Dict[str, Any]],
    time_limit_sec: float = 5.0,
) -> Dict[str, Any]:
    """Verify whether `pred_payload` produces consistent feasible objectives on base & hidden states."""
    case_id = case["case_id"]
    gold_payload = case["gold_json"]

    results_by_tag: Dict[str, Dict[str, Any]] = {}
    state_pairs: List[Tuple[str, Dict[str, Any]]] = [("base", base_state)]
    if hidden_state is not None:
        state_pairs.append(("hidden", hidden_state))

    all_passed = True
    for tag, st in state_pairs:
        cache_key = f"{case_id}__{tag}"
        if cache_key not in gold_solver_cache:
            gold_solver_cache[cache_key] = run_three_layer_guardrail_check(
                st, gold_payload, time_limit_sec=time_limit_sec
            )
        gold_res = gold_solver_cache[cache_key]
        pred_res = run_three_layer_guardrail_check(
            st,
            pred_payload,
            time_limit_sec=time_limit_sec,
            reuse_if_state_digest=gold_res,
        )

        gold_feasible = gold_res["l3_status"] in {"OPTIMAL", "FEASIBLE"} and gold_res["audit_feasible"]
        pred_feasible = pred_res["l3_status"] in {"OPTIMAL", "FEASIBLE"} and pred_res["audit_feasible"]
        obj_match = (
            gold_feasible
            and pred_feasible
            and _relative_obj_match(pred_res["objective_value"], gold_res["objective_value"], tol=0.01)
        )
        results_by_tag[tag] = {"gold": gold_res, "pred": pred_res, "obj_match": obj_match}
        if not obj_match:
            all_passed = False

    if hidden_state is None:
        all_passed = False

    return {
        "dual_state_consistent": all_passed,
        "base": results_by_tag.get("base"),
        "hidden": results_by_tag.get("hidden"),
    }


def aggregate_arm_metrics(
    records: Sequence[Dict[str, Any]],
    arm_name: str,
) -> Dict[str, Any]:
    """Aggregate case-level evaluation dicts into summary metrics for Table 3 / Table 4."""
    n = len(records)
    if n == 0:
        return {"arm": arm_name, "cases": 0}

    ab_recs = [r for r in records if r["category"] in {"SINGLE", "COMPOSITE"}]
    kit_recs = [r for r in records if r.get("is_kitting_related")]
    c1_recs = [r for r in records if r["category"] == "DEFICIT"]
    c2_recs = [r for r in records if r["category"] == "CONFLICT"]
    c3_recs = [r for r in records if r["category"] == "AMBIGUOUS"]

    em_count = sum(1 for r in records if r.get("exact_match"))
    tp = sum(r.get("tp", 0) for r in records)
    pred_tot = sum(r.get("pred_total", 0) for r in records)
    gold_tot = sum(r.get("gold_total", 0) for r in records)
    p_pct, r_pct, f1_pct = compute_micro_f1(tp, pred_tot, gold_tot)

    kit_em = sum(1 for r in kit_recs if r.get("exact_match"))
    kit_tp = sum(r.get("tp", 0) for r in kit_recs)
    kit_pred = sum(r.get("pred_total", 0) for r in kit_recs)
    kit_gold = sum(r.get("gold_total", 0) for r in kit_recs)
    _, _, kit_f1 = compute_micro_f1(kit_tp, kit_pred, kit_gold)

    dual_ok = sum(1 for r in ab_recs if r.get("dual_state_consistent"))
    c1_ok = sum(1 for r in c1_recs if r.get("boundary_hit"))
    c2_ok = sum(1 for r in c2_recs if r.get("boundary_hit"))
    c3_ok = sum(1 for r in c3_recs if r.get("boundary_hit"))

    viol_cases = sum(1 for r in records if r.get("audit_violation_count", 0) > 0)
    total_viols = sum(int(r.get("audit_violation_count", 0)) for r in records)
    avg_latency_ms = sum(float(r.get("latency_ms", 0.0)) for r in records) / n
    total_tokens = sum(int(r.get("total_tokens", 0)) for r in records)

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den > 0 else 0.0

    return {
        "arm": arm_name,
        "cases": n,
        "ab_cases": len(ab_recs),
        "exact_match_pct": _pct(em_count, n),
        "field_precision_pct": p_pct,
        "field_recall_pct": r_pct,
        "field_f1_pct": f1_pct,
        "kitting_em_pct": _pct(kit_em, len(kit_recs)),
        "kitting_f1_pct": kit_f1,
        "dual_state_consistency_pct": _pct(dual_ok, len(ab_recs)),
        "c1_deficit_intercept_pct": _pct(c1_ok, len(c1_recs)),
        "c2_conflict_core_pct": _pct(c2_ok, len(c2_recs)),
        "c3_clarification_recall_pct": _pct(c3_ok, len(c3_recs)),
        "audit_violation_rate_pct": _pct(viol_cases, n),
        "mean_audit_violations": round(total_viols / n, 3),
        "avg_latency_ms": round(avg_latency_ms, 1),
        "total_tokens": total_tokens,
    }
