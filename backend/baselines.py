# -*- coding: utf-8 -*-
"""
Chapter 3 Baselines & Kitting Ablation Solvers:
  1. solve_fifo_kitting: FIFO operation availability + earliest-machine + greedy kitting.
  2. solve_spt_kitting: Urgent-weight-first + SPT (Shortest Processing Time) + greedy kitting.
  3. solve_milp_kitting: Exact MILP formulation via OR-Tools pywraplp (SCIP / CBC).
  4. solve_no_kitting_then_shift: No-kitting CP-SAT followed by post-hoc kitting & right-shift repair.

All methods reuse `backend.solver.audit_schedule(..., enable_kitting=True)` for 0-violation verification.
"""
import bisect
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from ortools.linear_solver import pywraplp

from .solver import _compute_horizon, audit_schedule, solve_fjsp_kitting


def _compute_objective_value(
    state: Dict[str, Any], makespan: int, weighted_tardiness: int
) -> float:
    obj_cfg = state.get("objective", {})
    alpha = int(obj_cfg.get("alpha", 1))
    beta = int(obj_cfg.get("beta", 2))
    return float(alpha * makespan + beta * weighted_tardiness)


def _earliest_machine_slot(
    intervals: List[Tuple[int, int]], est: int, dur: int
) -> int:
    t = est
    for s_i, e_i in sorted(intervals):
        if t + dur <= s_i:
            break
        if t < e_i:
            t = e_i
    return t


def _prepare_kitting_state(
    state: Dict[str, Any],
) -> Tuple[
    Dict[str, Dict[int, int]],
    Dict[str, Dict[int, int]],
    Dict[Tuple[str, int, str], List[Dict[str, Any]]],
]:
    materials = state["materials"]
    rem_qty: Dict[str, Dict[int, int]] = {
        rid: {b["batch_id"]: int(b["qty"]) for b in m_info["batches"]}
        for rid, m_info in materials.items()
    }
    arr_map: Dict[str, Dict[int, int]] = {
        rid: {b["batch_id"]: int(b["arrival"]) for b in m_info["batches"]}
        for rid, m_info in materials.items()
    }
    locked_allocs: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for kp in state.get("kitting_priorities", []):
        rid, bid, q = kp["material_id"], int(kp["batch_id"]), int(kp["qty"])
        if rem_qty[rid][bid] < q:
            raise ValueError(f"Insufficient batch qty for kitting priority {kp['cid']}")
        rem_qty[rid][bid] -= q
        locked_allocs.setdefault((kp["job_id"], int(kp["op_id"]), rid), []).append(
            {
                "material_id": rid,
                "batch_id": bid,
                "qty": q,
                "arrival": arr_map[rid][bid],
            }
        )
    return rem_qty, arr_map, locked_allocs


def _preview_kitting_alloc(
    op: Dict[str, Any],
    jid: str,
    materials: Dict[str, Any],
    rem_qty: Dict[str, Dict[int, int]],
    locked_allocs: Dict[Tuple[str, int, str], List[Dict[str, Any]]],
) -> Tuple[bool, int, List[Dict[str, Any]]]:
    """Read-only preview of greedy earliest-arrival batch allocation for an operation."""
    oid = int(op["op_id"])
    allocs: List[Dict[str, Any]] = []
    ready = 0
    for rid, q_need in op.get("bom", {}).items():
        need = int(q_need)
        if need <= 0:
            continue
        if (jid, oid, rid) in locked_allocs:
            for la in locked_allocs[(jid, oid, rid)]:
                allocs.append(dict(la))
                ready = max(ready, int(la["arrival"]))
                need -= int(la["qty"])
        if need > 0:
            batches = sorted(
                materials[rid]["batches"], key=lambda b: (int(b["arrival"]), int(b["batch_id"]))
            )
            for b in batches:
                bid = int(b["batch_id"])
                take = min(need, rem_qty[rid][bid])
                if take > 0:
                    need -= take
                    ready = max(ready, int(b["arrival"]))
                    allocs.append(
                        {
                            "material_id": rid,
                            "batch_id": bid,
                            "qty": take,
                            "arrival": int(b["arrival"]),
                        }
                    )
                if need == 0:
                    break
        if need > 0:
            return False, 0, []
    return True, ready, allocs


def _commit_kitting_alloc(
    allocs: List[Dict[str, Any]],
    rem_qty: Dict[str, Dict[int, int]],
    locked_keys: set,
    jid: str,
    oid: int,
) -> None:
    """Deduct non-locked greedy allocations from remaining batch capacities."""
    locked_by_mat_batch: Dict[Tuple[str, int], int] = {}
    for (lk_jid, lk_oid, lk_rid), items in locked_keys.items():
        if lk_jid == jid and lk_oid == oid:
            for it in items:
                key = (lk_rid, int(it["batch_id"]))
                locked_by_mat_batch[key] = locked_by_mat_batch.get(key, 0) + int(it["qty"])

    for a in allocs:
        rid = a["material_id"]
        bid = int(a["batch_id"])
        qty = int(a["qty"])
        locked_used = locked_by_mat_batch.get((rid, bid), 0)
        if locked_used > 0:
            consumed_from_locked = min(qty, locked_used)
            locked_by_mat_batch[(rid, bid)] = locked_used - consumed_from_locked
            qty -= consumed_from_locked
        if qty > 0:
            rem_qty[rid][bid] -= qty
            if rem_qty[rid][bid] < 0:
                raise RuntimeError(f"Batch {rid}-b{bid} underflow during commit")


def _build_metrics_and_result(
    state: Dict[str, Any],
    schedule: List[Dict[str, Any]],
    engine: str,
    status: str,
    elapsed_ms: float,
    objective_value: Optional[float] = None,
    best_bound: Optional[float] = None,
    optimality_gap_pct: Optional[float] = None,
    num_variables: int = 0,
    num_constraints: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    jobs = state["jobs"]
    materials = state["materials"]
    sorted_sched = sorted(schedule, key=lambda x: (x["start"], x["machine"], x["job_id"], x["op_id"]))
    makespan = max((int(item["end"]) for item in sorted_sched), default=0)

    job_metrics: List[Dict[str, Any]] = []
    weighted_tardiness = 0
    for j in jobs:
        jid = j["job_id"]
        comp = max((int(item["end"]) for item in sorted_sched if item["job_id"] == jid), default=0)
        tard = max(0, comp - int(j["due_date"]))
        weighted_tardiness += int(j["weight"]) * tard
        job_metrics.append(
            {
                "job_id": jid,
                "name": j["name"],
                "urgent": j["urgent"],
                "due_date": j["due_date"],
                "completion": comp,
                "tardiness": tard,
                "weight": j["weight"],
            }
        )

    batch_usage = {
        rid: {b["batch_id"]: 0 for b in m_info["batches"]}
        for rid, m_info in materials.items()
    }
    for item in sorted_sched:
        for a in item.get("allocations", []):
            batch_usage[a["material_id"]][a["batch_id"]] += int(a["qty"])

    if objective_value is None:
        objective_value = _compute_objective_value(state, makespan, weighted_tardiness)

    audit = audit_schedule(state, sorted_sched, enable_kitting=True)
    res: Dict[str, Any] = {
        "status": status,
        "engine": engine,
        "solve_time_ms": round(elapsed_ms, 1),
        "makespan": makespan,
        "weighted_tardiness": weighted_tardiness,
        "objective_value": round(float(objective_value), 4),
        "best_bound": round(float(best_bound), 4) if best_bound is not None else None,
        "optimality_gap_pct": round(float(optimality_gap_pct), 4) if optimality_gap_pct is not None else None,
        "num_variables": num_variables,
        "num_constraints": num_constraints,
        "schedule": sorted_sched,
        "job_metrics": job_metrics,
        "batch_usage": batch_usage,
        "conflict_core": [],
        "relaxation_options": [],
        "audit": audit,
    }
    if extra:
        res.update(extra)
    return res


def _solve_dispatch_rule(state: Dict[str, Any], rule_name: str) -> Dict[str, Any]:
    """
    Dynamic constructive dispatching loop supporting FIFO and SPT kitting rules.
    Guarantees precedence, machine no-overlap, maintenance windows, assignment rules,
    kitting batch capacity, and arrival times.
    """
    t0 = time.perf_counter()
    jobs = state["jobs"]
    machines = state["machines"]
    materials = state["materials"]

    rem_qty, _, locked_allocs = _prepare_kitting_state(state)

    rule_map: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in state.get("assignment_rules", []):
        rule_map.setdefault((r["job_id"], int(r["op_id"])), []).append(r)

    occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in machines}
    for u in state.get("machine_unavailable", []):
        occ[u["machine"]].append((int(u["start"]), int(u["end"])))

    job_ops = {
        j["job_id"]: sorted(j["operations"], key=lambda o: int(o["op_id"]))
        for j in jobs
    }
    job_order = {j["job_id"]: idx for idx, j in enumerate(jobs)}
    job_lookup = {j["job_id"]: j for j in jobs}
    next_idx = {j["job_id"]: 0 for j in jobs}
    pred_end = {j["job_id"]: 0 for j in jobs}

    total_ops = sum(len(v) for v in job_ops.values())
    schedule: List[Dict[str, Any]] = []

    for _ in range(total_ops):
        candidates = []
        for j in jobs:
            jid = j["job_id"]
            idx = next_idx[jid]
            if idx >= len(job_ops[jid]):
                continue
            op = job_ops[jid][idx]
            oid = int(op["op_id"])

            ok_kit, kit_ready, allocs = _preview_kitting_alloc(
                op, jid, materials, rem_qty, locked_allocs
            )
            if not ok_kit:
                continue

            eligible = dict(op["machines"])
            for rule in rule_map.get((jid, oid), []):
                if rule["mode"] == "FORCE":
                    eligible = {k: v for k, v in eligible.items() if k == rule["machine"]}
                elif rule["mode"] == "FORBID":
                    eligible.pop(rule["machine"], None)
            if not eligible:
                continue

            avail_t = max(pred_end[jid], kit_ready)

            best_m = None
            best_m_key = None
            best_st, best_en, best_dur = 0, 0, 0
            for m, dur in eligible.items():
                st = _earliest_machine_slot(occ[m], avail_t, int(dur))
                en = st + int(dur)
                if rule_name == "fifo":
                    m_key = (st, en, int(dur), m)
                else:
                    # SPT: shortest processing time & earliest finish
                    m_key = (int(dur), en, st, m)
                if best_m_key is None or m_key < best_m_key:
                    best_m_key = m_key
                    best_m = m
                    best_st, best_en, best_dur = st, en, int(dur)

            if rule_name == "fifo":
                # FIFO: earliest operation availability (precedence + kitting ready)
                op_key = (avail_t, pred_end[jid], best_st, job_order[jid], oid)
            else:
                # SPT: urgent job weight first, then shortest processing time
                op_key = (
                    -int(j["weight"]),
                    best_dur,
                    avail_t,
                    best_en,
                    int(j["due_date"]),
                    job_order[jid],
                    oid,
                )

            candidates.append(
                (op_key, jid, op, best_m, best_st, best_en, kit_ready, allocs)
            )

        if not candidates:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "INFEASIBLE",
                "engine": f"{rule_name}_kitting",
                "solve_time_ms": round(elapsed_ms, 1),
                "makespan": None,
                "weighted_tardiness": None,
                "objective_value": None,
                "best_bound": None,
                "optimality_gap_pct": None,
                "num_variables": 0,
                "num_constraints": 0,
                "schedule": [],
                "job_metrics": [],
                "batch_usage": {},
                "conflict_core": [],
                "relaxation_options": [],
                "audit": {"feasible": False, "violation_count": 1, "violations": [{"type": "DISPATCH_DEADLOCK", "message": "启发式派工无可分配候选工序"}]},
            }

        candidates.sort(key=lambda x: x[0])
        _, jid, op, chosen_m, st, en, kit_ready, allocs = candidates[0]
        oid = int(op["op_id"])
        j = job_lookup[jid]

        _commit_kitting_alloc(allocs, rem_qty, locked_allocs, jid, oid)
        occ[chosen_m].append((st, en))
        pred_end[jid] = en
        next_idx[jid] += 1

        schedule.append(
            {
                "job_id": jid,
                "job_name": j["name"],
                "urgent": j["urgent"],
                "weight": j["weight"],
                "due_date": j["due_date"],
                "op_id": oid,
                "op_name": op["name"],
                "machine": chosen_m,
                "start": st,
                "end": en,
                "duration": en - st,
                "kit_ready": kit_ready,
                "allocations": allocs,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _build_metrics_and_result(
        state=state,
        schedule=schedule,
        engine=f"{rule_name}_kitting",
        status="FEASIBLE",
        elapsed_ms=elapsed_ms,
    )


def solve_fifo_kitting(state: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatching baseline: FIFO operation availability + earliest-available machine + greedy earliest kitting."""
    return _solve_dispatch_rule(state, "fifo")


def solve_spt_kitting(state: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatching baseline: Urgent job weight first + Shortest Processing Time (SPT) + greedy earliest kitting."""
    return _solve_dispatch_rule(state, "spt")


def solve_milp_kitting(
    state: Dict[str, Any], time_limit_sec: float = 60.0
) -> Dict[str, Any]:
    """
    Exact Mixed-Integer Linear Programming (MILP) baseline via OR-Tools pywraplp
    (SCIP preferred, CBC fallback), isomorphic to Chapter 3 CP-SAT formulation.
    """
    t0 = time.perf_counter()
    solver_name = None
    solver = None
    for candidate in ("SCIP", "CBC"):
        s = pywraplp.Solver.CreateSolver(candidate)
        if s is not None:
            solver = s
            solver_name = candidate
            break
    if solver is None:
        raise RuntimeError(
            "Neither SCIP nor CBC MILP solver is available in OR-Tools pywraplp."
        )

    solver.SetTimeLimit(int(round(float(time_limit_sec) * 1000)))

    jobs = state["jobs"]
    materials = state["materials"]
    H = float(_compute_horizon(state, enable_kitting=True))

    S: Dict[Tuple[str, int], Any] = {}
    C: Dict[Tuple[str, int], Any] = {}
    X: Dict[Tuple[str, int, str], Any] = {}
    U: Dict[Tuple[str, int, str, int], Any] = {}
    Z: Dict[Tuple[str, int, str, int], Any] = {}

    # 1. Operations, machine selection & precedence
    for j in jobs:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = int(o["op_id"])
            s_var = solver.IntVar(0.0, H, f"S_{jid}_{oid}")
            c_var = solver.NumVar(0.0, H, f"C_{jid}_{oid}")
            S[(jid, oid)] = s_var
            C[(jid, oid)] = c_var

            x_vars = []
            proc_expr = 0
            for m, dur in o["machines"].items():
                x_var = solver.BoolVar(f"x_{jid}_{oid}_{m}")
                X[(jid, oid, m)] = x_var
                x_vars.append(x_var)
                proc_expr = proc_expr + int(dur) * x_var
            solver.Add(solver.Sum(x_vars) == 1.0)
            solver.Add(c_var == s_var + proc_expr)

        ops_sorted = sorted(j["operations"], key=lambda x: int(x["op_id"]))
        for k in range(len(ops_sorted) - 1):
            o1, o2 = int(ops_sorted[k]["op_id"]), int(ops_sorted[k + 1]["op_id"])
            solver.Add(S[(jid, o2)] >= C[(jid, o1)])

    # 2. Disjunctive machine no-overlap constraints (1 binary y per cross-job pair)
    all_ops = [
        (j["job_id"], int(o["op_id"]), o)
        for j in jobs
        for o in j["operations"]
    ]
    for i in range(len(all_ops)):
        j1, o1, d1 = all_ops[i]
        m1 = set(d1["machines"].keys())
        for k in range(i + 1, len(all_ops)):
            j2, o2, d2 = all_ops[k]
            if j1 == j2:
                continue
            common = m1.intersection(d2["machines"].keys())
            if not common:
                continue
            y = solver.BoolVar(f"y_{j1}_{o1}_{j2}_{o2}")
            for m in common:
                x1 = X[(j1, o1, m)]
                x2 = X[(j2, o2, m)]
                solver.Add(S[(j2, o2)] >= C[(j1, o1)] - H * (3.0 - y - x1 - x2))
                solver.Add(S[(j1, o1)] >= C[(j2, o2)] - H * (2.0 + y - x1 - x2))

    # 3. Machine unavailability windows
    for u_idx, u in enumerate(state.get("machine_unavailable", [])):
        um = u["machine"]
        ust, uen = float(u["start"]), float(u["end"])
        for jid, oid, o in all_ops:
            if um in o["machines"]:
                w = solver.BoolVar(f"unavail_{u_idx}_{jid}_{oid}_{um}")
                xm = X[(jid, oid, um)]
                solver.Add(S[(jid, oid)] >= uen - H * (2.0 - w - xm))
                solver.Add(C[(jid, oid)] <= ust + H * (1.0 + w - xm))

    # 4. Assignment rules
    for rule in state.get("assignment_rules", []):
        x = X[(rule["job_id"], int(rule["op_id"]), rule["machine"])]
        solver.Add(x == (1.0 if rule["mode"] == "FORCE" else 0.0))

    # 5. Multi-material BOM kitting & shared batch allocation
    for rid, m_info in materials.items():
        for b in m_info["batches"]:
            bid = int(b["batch_id"])
            arr = float(b["arrival"])
            bqty = int(b["qty"])
            batch_us = []
            for j in jobs:
                jid = j["job_id"]
                for o in j["operations"]:
                    oid = int(o["op_id"])
                    q = int(o.get("bom", {}).get(rid, 0))
                    if q > 0:
                        cap = min(q, bqty)
                        u_var = solver.IntVar(0.0, float(cap), f"u_{jid}_{oid}_{rid}_{bid}")
                        z_var = solver.BoolVar(f"z_{jid}_{oid}_{rid}_{bid}")
                        U[(jid, oid, rid, bid)] = u_var
                        Z[(jid, oid, rid, bid)] = z_var
                        solver.Add(u_var <= float(cap) * z_var)
                        if cap > 0:
                            solver.Add(u_var >= z_var)
                        else:
                            solver.Add(z_var == 0.0)
                        solver.Add(S[(jid, oid)] >= arr * z_var)
                        batch_us.append(u_var)
            if batch_us:
                solver.Add(solver.Sum(batch_us) <= float(bqty))

    for j in jobs:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = int(o["op_id"])
            for rid, q in o.get("bom", {}).items():
                if int(q) > 0:
                    solver.Add(
                        solver.Sum(
                            U[(jid, oid, rid, int(b["batch_id"]))]
                            for b in materials[rid]["batches"]
                        )
                        == float(q)
                    )

    # 6. Kitting priority allocations
    for kp in state.get("kitting_priorities", []):
        key = (kp["job_id"], int(kp["op_id"]), kp["material_id"], int(kp["batch_id"]))
        solver.Add(U[key] == float(kp["qty"]))

    # 7. Makespan, tardiness, hard deadlines & objective
    cmax = solver.NumVar(0.0, H, "Cmax")
    tardiness_vars = {}
    for j in jobs:
        jid = j["job_id"]
        last_oid = max(int(o["op_id"]) for o in j["operations"])
        c_last = C[(jid, last_oid)]
        solver.Add(cmax >= c_last)
        t_var = solver.NumVar(0.0, H, f"T_{jid}")
        solver.Add(t_var >= c_last - float(j["due_date"]))
        tardiness_vars[jid] = t_var

    for hd in state.get("hard_deadlines", []):
        jid = hd["job_id"]
        last_oid = max(
            int(o["op_id"])
            for o in next(jj for jj in jobs if jj["job_id"] == jid)["operations"]
        )
        solver.Add(C[(jid, last_oid)] <= float(hd["deadline"]))

    obj_cfg = state.get("objective", {})
    wt_expr = solver.Sum(
        int(j["weight"]) * tardiness_vars[j["job_id"]] for j in jobs
    )
    if obj_cfg.get("mode") == "EPSILON_CONSTRAINT" and obj_cfg.get("makespan_ub") is not None:
        ub = float(obj_cfg["makespan_ub"])
        solver.Add(cmax <= ub)
        solver.Minimize((H + 1.0) * wt_expr + cmax)
    else:
        alpha = int(obj_cfg.get("alpha", 1))
        beta = int(obj_cfg.get("beta", 2))
        if alpha > 0 and beta == 0:
            solver.Minimize((H + 1.0) * cmax + wt_expr)
        elif alpha == 0 and beta > 0:
            solver.Minimize((H + 1.0) * wt_expr + cmax)
        else:
            solver.Minimize(alpha * cmax + beta * wt_expr)

    num_vars = solver.NumVariables()
    num_cons = solver.NumConstraints()
    raw_status = solver.Solve()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if raw_status == pywraplp.Solver.INFEASIBLE:
        return {
            "status": "INFEASIBLE",
            "engine": f"milp_{solver_name.lower()}",
            "solve_time_ms": round(elapsed_ms, 1),
            "makespan": None,
            "weighted_tardiness": None,
            "objective_value": None,
            "best_bound": None,
            "optimality_gap_pct": None,
            "num_variables": num_vars,
            "num_constraints": num_cons,
            "schedule": [],
            "job_metrics": [],
            "batch_usage": {},
            "conflict_core": [],
            "relaxation_options": [],
            "audit": {"feasible": False, "violation_count": 0, "violations": []},
        }

    if raw_status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return {
            "status": "UNKNOWN",
            "engine": f"milp_{solver_name.lower()}",
            "solve_time_ms": round(elapsed_ms, 1),
            "makespan": None,
            "weighted_tardiness": None,
            "objective_value": None,
            "best_bound": None,
            "optimality_gap_pct": None,
            "num_variables": num_vars,
            "num_constraints": num_cons,
            "schedule": [],
            "job_metrics": [],
            "batch_usage": {},
            "conflict_core": [],
            "relaxation_options": [],
            "audit": {"feasible": False, "violation_count": 0, "violations": []},
        }

    schedule: List[Dict[str, Any]] = []
    for j in jobs:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = int(o["op_id"])
            chosen_m = max(
                o["machines"].keys(),
                key=lambda m: X[(jid, oid, m)].solution_value(),
            )
            dur = int(o["machines"][chosen_m])
            st = int(round(S[(jid, oid)].solution_value()))
            en = st + dur

            allocs: List[Dict[str, Any]] = []
            kit_ready = 0
            for rid, q_req in o.get("bom", {}).items():
                if int(q_req) <= 0:
                    continue
                for b in materials[rid]["batches"]:
                    bid = int(b["batch_id"])
                    qty_used = int(round(U[(jid, oid, rid, bid)].solution_value()))
                    if qty_used > 0:
                        kit_ready = max(kit_ready, int(b["arrival"]))
                        allocs.append(
                            {
                                "material_id": rid,
                                "batch_id": bid,
                                "qty": qty_used,
                                "arrival": int(b["arrival"]),
                            }
                        )

            schedule.append(
                {
                    "job_id": jid,
                    "job_name": j["name"],
                    "urgent": j["urgent"],
                    "weight": j["weight"],
                    "due_date": j["due_date"],
                    "op_id": oid,
                    "op_name": o["name"],
                    "machine": chosen_m,
                    "start": st,
                    "end": en,
                    "duration": dur,
                    "kit_ready": kit_ready,
                    "allocations": allocs,
                }
            )

    raw_obj = float(solver.Objective().Value())
    raw_bound = float(solver.Objective().BestBound())
    finite_bound = (
        max(0.0, raw_bound)
        if math.isfinite(raw_bound) and abs(raw_bound) < 1e15
        else None
    )
    status_str = "OPTIMAL" if raw_status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
    if status_str == "OPTIMAL":
        gap_pct: Optional[float] = 0.0
        if finite_bound is None:
            finite_bound = raw_obj
    elif finite_bound is not None:
        gap_pct = max(0.0, (raw_obj - finite_bound) / max(1.0, raw_obj) * 100.0)
    else:
        gap_pct = None

    return _build_metrics_and_result(
        state=state,
        schedule=schedule,
        engine=f"milp_{solver_name.lower()}",
        status=status_str,
        elapsed_ms=elapsed_ms,
        objective_value=raw_obj,
        best_bound=finite_bound,
        optimality_gap_pct=gap_pct,
        num_variables=num_vars,
        num_constraints=num_cons,
    )


def solve_no_kitting_then_shift(
    state: Dict[str, Any],
    time_limit_sec: float = 60.0,
    no_kitting_solution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Two-stage 'ignore kitting, shift afterwards' contrast baseline:
      1. Solve FJSP with `enable_kitting=False` (or reuse provided `no_kitting_solution`).
      2. Traverse operations in topological order `(orig_start, orig_end, job_id, op_id)`,
         greedily allocate earliest available material batches, and right-shift start times
         to satisfy `S_{ij} >= arrival_{rb}`, precedence, and machine no-overlap.
      3. Verify full feasibility via `audit_schedule(..., enable_kitting=True)`.
    """
    t_total_0 = time.perf_counter()
    if no_kitting_solution is None:
        no_kit_sol = solve_fjsp_kitting(
            state, time_limit_sec=time_limit_sec, enable_kitting=False
        )
    else:
        no_kit_sol = no_kitting_solution

    if no_kit_sol.get("status") not in ("OPTIMAL", "FEASIBLE") or not no_kit_sol.get("schedule"):
        elapsed_ms = (time.perf_counter() - t_total_0) * 1000.0
        return {
            "status": no_kit_sol.get("status", "INFEASIBLE"),
            "engine": "no_kitting_then_shift",
            "solve_time_ms": round(elapsed_ms, 1),
            "makespan": None,
            "weighted_tardiness": None,
            "objective_value": None,
            "best_bound": None,
            "optimality_gap_pct": None,
            "num_variables": 0,
            "num_constraints": 0,
            "schedule": [],
            "job_metrics": [],
            "batch_usage": {},
            "conflict_core": [],
            "relaxation_options": [],
            "audit": {"feasible": False, "violation_count": 1, "violations": []},
        }

    t_shift_0 = time.perf_counter()
    jobs = state["jobs"]
    machines = state["machines"]
    materials = state["materials"]
    op_lookup = {
        (j["job_id"], int(o["op_id"])): (j, o)
        for j in jobs
        for o in j["operations"]
    }

    rem_qty, _, locked_allocs = _prepare_kitting_state(state)
    occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in machines}
    for u in state.get("machine_unavailable", []):
        occ[u["machine"]].append((int(u["start"]), int(u["end"])))

    pred_end: Dict[str, int] = {j["job_id"]: 0 for j in jobs}
    ordered_items = sorted(
        no_kit_sol["schedule"],
        key=lambda x: (int(x["start"]), int(x["end"]), x["job_id"], int(x["op_id"])),
    )

    shifted_schedule: List[Dict[str, Any]] = []
    for item in ordered_items:
        jid = item["job_id"]
        oid = int(item["op_id"])
        j_def, o_def = op_lookup[(jid, oid)]
        chosen_m = item["machine"]
        dur = int(o_def["machines"][chosen_m])

        ok_kit, kit_ready, allocs = _preview_kitting_alloc(
            o_def, jid, materials, rem_qty, locked_allocs
        )
        if not ok_kit:
            raise RuntimeError(
                f"NoKit-Shift failed greedy batch allocation at {jid}-O{oid}"
            )
        _commit_kitting_alloc(allocs, rem_qty, locked_allocs, jid, oid)

        est = max(int(item["start"]), pred_end[jid], kit_ready)
        new_st = _earliest_machine_slot(occ[chosen_m], est, dur)
        new_en = new_st + dur
        occ[chosen_m].append((new_st, new_en))
        pred_end[jid] = new_en

        shifted_schedule.append(
            {
                "job_id": jid,
                "job_name": j_def["name"],
                "urgent": j_def["urgent"],
                "weight": j_def["weight"],
                "due_date": j_def["due_date"],
                "op_id": oid,
                "op_name": o_def["name"],
                "machine": chosen_m,
                "start": new_st,
                "end": new_en,
                "duration": dur,
                "kit_ready": kit_ready,
                "allocations": allocs,
            }
        )

    shift_ms = (time.perf_counter() - t_shift_0) * 1000.0
    no_kit_ms = float(no_kit_sol.get("solve_time_ms") or 0.0)
    total_ms = no_kit_ms + shift_ms

    return _build_metrics_and_result(
        state=state,
        schedule=shifted_schedule,
        engine="no_kitting_then_shift",
        status="FEASIBLE",
        elapsed_ms=total_ms,
        extra={
            "no_kitting_solve_time_ms": round(no_kit_ms, 1),
            "shift_time_ms": round(shift_ms, 1),
            "no_kitting_status": no_kit_sol.get("status"),
            "no_kitting_makespan": no_kit_sol.get("makespan"),
            "no_kitting_weighted_tardiness": no_kit_sol.get("weighted_tardiness"),
            "no_kitting_objective_value": no_kit_sol.get("objective_value"),
        },
    )


def _insert_earliest_slot_fast(
    intervals: List[Tuple[int, int]], est: int, dur: int
) -> int:
    """Find earliest feasible non-overlapping slot and insert into sorted intervals."""
    t = est
    for s_i, e_i in intervals:
        if t + dur <= s_i:
            break
        if t < e_i:
            t = e_i
    bisect.insort(intervals, (t, t + dur))
    return t


def solve_sa_kitting(
    state: Dict[str, Any],
    time_limit_sec: float = 60.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Simulated Annealing (SA) metaheuristic baseline for multi-material kitting bi-objective FJSP.
    - Dual-chromosome representation: OS (job-based Operation Sequence) + MS (Machine Selection).
    - Exact kitting decoder: greedy earliest-arrival batch allocation (respecting kitting_priorities)
      and right-shifted machine placement honoring precedence, machine no-overlap, and unavailability windows.
    - Neighborhood moves: OS Swap, OS Insert, and MS Reassign with geometric cooling + stagnation reheating.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    jobs = state["jobs"]
    machines = state["machines"]
    materials = state["materials"]

    obj_cfg = state.get("objective", {})
    alpha = int(obj_cfg.get("alpha", 1))
    beta = int(obj_cfg.get("beta", 2))
    eps_ub = (
        int(obj_cfg["makespan_ub"])
        if obj_cfg.get("mode") == "EPSILON_CONSTRAINT" and obj_cfg.get("makespan_ub") is not None
        else None
    )
    hd_map = {hd["job_id"]: int(hd["deadline"]) for hd in state.get("hard_deadlines", [])}

    # Assignment rules per (jid, oid)
    force_map: Dict[Tuple[str, int], str] = {}
    forbid_map: Dict[Tuple[str, int], set] = {}
    for r in state.get("assignment_rules", []):
        key = (r["job_id"], int(r["op_id"]))
        if r["mode"] == "FORCE":
            force_map[key] = r["machine"]
        elif r["mode"] == "FORBID":
            forbid_map.setdefault(key, set()).add(r["machine"])

    # Precompute flat operation descriptors & per-job indexing
    sorted_jobs = list(jobs)
    n_jobs = len(sorted_jobs)
    jid_to_jidx = {j["job_id"]: i for i, j in enumerate(sorted_jobs)}
    job_ops_list: List[List[Dict[str, Any]]] = []
    job_weights: List[int] = []
    job_dues: List[int] = []
    job_op_global_idx: List[List[int]] = []

    op_eligible_ms: List[List[Tuple[str, int]]] = []
    op_bom_items: List[List[Tuple[str, int]]] = []
    op_locked_map: List[Dict[str, List[Tuple[int, int, int]]]] = []  # rid -> [(bid, qty, arrival)]

    base_rem_qty, _, locked_allocs = _prepare_kitting_state(state)

    # Sorted batch tuples per material
    mat_batches_sorted: Dict[str, List[Tuple[int, int, int]]] = {
        rid: sorted(
            [(int(b["arrival"]), int(b["batch_id"]), int(b["qty"])) for b in m_info["batches"]],
            key=lambda x: (x[0], x[1]),
        )
        for rid, m_info in materials.items()
    }

    global_idx = 0
    for j in sorted_jobs:
        jid = j["job_id"]
        ops_sorted = sorted(j["operations"], key=lambda x: int(x["op_id"]))
        job_ops_list.append(ops_sorted)
        job_weights.append(int(j["weight"]))
        job_dues.append(int(j["due_date"]))
        g_indices: List[int] = []
        for o in ops_sorted:
            oid = int(o["op_id"])
            key = (jid, oid)
            if key in force_map:
                fm = force_map[key]
                cand_ms = [(fm, int(o["machines"][fm]))]
            else:
                fb = forbid_map.get(key, set())
                cand_ms = sorted(
                    [(m, int(d)) for m, d in o["machines"].items() if m not in fb],
                    key=lambda x: (x[1], x[0]),
                )
            if not cand_ms:
                raise RuntimeError(f"No eligible machine for {jid}-O{oid}")
            op_eligible_ms.append(cand_ms)

            bom_pairs = [(rid, int(q)) for rid, q in o.get("bom", {}).items() if int(q) > 0]
            op_bom_items.append(bom_pairs)

            lmap: Dict[str, List[Tuple[int, int, int]]] = {}
            for rid, _ in bom_pairs:
                if (jid, oid, rid) in locked_allocs:
                    lmap[rid] = [
                        (int(it["batch_id"]), int(it["qty"]), int(it["arrival"]))
                        for it in locked_allocs[(jid, oid, rid)]
                    ]
            op_locked_map.append(lmap)
            g_indices.append(global_idx)
            global_idx += 1
        job_op_global_idx.append(g_indices)

    n_ops = global_idx
    flex_indices = [idx for idx, cands in enumerate(op_eligible_ms) if len(cands) > 1]

    base_occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in machines}
    for u in state.get("machine_unavailable", []):
        bisect.insort(base_occ[u["machine"]], (int(u["start"]), int(u["end"])))

    def evaluate(
        os_seq: List[int], ms_choice: List[int], build_schedule: bool = False
    ) -> Tuple[float, int, int, Optional[List[Dict[str, Any]]]]:
        rem_qty = {rid: dict(bmap) for rid, bmap in base_rem_qty.items()}
        occ = {m: list(ivs) for m, ivs in base_occ.items()}
        op_ptr = [0] * n_jobs
        pred_end = [0] * n_jobs
        schedule_out: Optional[List[Dict[str, Any]]] = [] if build_schedule else None

        for jidx in os_seq:
            oidx = op_ptr[jidx]
            op_ptr[jidx] = oidx + 1
            gidx = job_op_global_idx[jidx][oidx]

            m_name, dur = op_eligible_ms[gidx][ms_choice[gidx]]
            kit_ready = 0
            allocs_op: Optional[List[Dict[str, Any]]] = [] if build_schedule else None

            bom_list = op_bom_items[gidx]
            if bom_list:
                lmap = op_locked_map[gidx]
                for rid, need_total in bom_list:
                    need = need_total
                    if rid in lmap:
                        for bid, qty, arr in lmap[rid]:
                            if arr > kit_ready:
                                kit_ready = arr
                            need -= qty
                            if allocs_op is not None:
                                allocs_op.append(
                                    {"material_id": rid, "batch_id": bid, "qty": qty, "arrival": arr}
                                )
                    if need > 0:
                        rem_mat = rem_qty[rid]
                        for arr, bid, _ in mat_batches_sorted[rid]:
                            avail = rem_mat[bid]
                            if avail > 0:
                                take = need if need <= avail else avail
                                rem_mat[bid] = avail - take
                                need -= take
                                if arr > kit_ready:
                                    kit_ready = arr
                                if allocs_op is not None:
                                    allocs_op.append(
                                        {"material_id": rid, "batch_id": bid, "qty": take, "arrival": arr}
                                    )
                                if need == 0:
                                    break
                        if need > 0:
                            return (1e12, 10**6, 10**6, None)

            est = pred_end[jidx]
            if kit_ready > est:
                est = kit_ready
            st = _insert_earliest_slot_fast(occ[m_name], est, dur)
            en = st + dur
            pred_end[jidx] = en

            if schedule_out is not None:
                j_def = sorted_jobs[jidx]
                o_def = job_ops_list[jidx][oidx]
                schedule_out.append(
                    {
                        "job_id": j_def["job_id"],
                        "job_name": j_def["name"],
                        "urgent": j_def["urgent"],
                        "weight": j_def["weight"],
                        "due_date": j_def["due_date"],
                        "op_id": int(o_def["op_id"]),
                        "op_name": o_def["name"],
                        "machine": m_name,
                        "start": st,
                        "end": en,
                        "duration": dur,
                        "kit_ready": kit_ready,
                        "allocations": allocs_op or [],
                    }
                )

        cmax = max(pred_end) if pred_end else 0
        wt = 0
        penalty = 0.0
        for jidx in range(n_jobs):
            comp = pred_end[jidx]
            due = job_dues[jidx]
            if comp > due:
                wt += job_weights[jidx] * (comp - due)
            jid = sorted_jobs[jidx]["job_id"]
            if jid in hd_map and comp > hd_map[jid]:
                penalty += 10000.0 * (comp - hd_map[jid])
        if eps_ub is not None and cmax > eps_ub:
            penalty += 10000.0 * (cmax - eps_ub)
        fit = float(alpha * cmax + beta * wt) + penalty
        return (fit, cmax, wt, schedule_out)

    # Seed initial OS/MS population using fast dispatch rules + random perturbations
    candidates: List[Tuple[List[int], List[int]]] = []
    # Rule A: shortest machine per op + urgent-weight/EDD/SPT OS
    ms_fastest = [0] * n_ops  # op_eligible_ms sorted by shortest duration first
    ms_balanced = [0] * n_ops
    m_loads = {m: 0 for m in machines}
    for jidx in range(n_jobs):
        for gidx in job_op_global_idx[jidx]:
            cands = op_eligible_ms[gidx]
            best_c_i = min(range(len(cands)), key=lambda ci: (m_loads[cands[ci][0]] + cands[ci][1], cands[ci][1]))
            ms_balanced[gidx] = best_c_i
            chosen_m, chosen_d = cands[best_c_i]
            m_loads[chosen_m] += chosen_d

    # Job-interleaved SPT/Urgent/FIFO OS constructions
    os_urgent = []
    for round_i in range(max(len(x) for x in job_ops_list)):
        order = sorted(
            range(n_jobs),
            key=lambda ji: (-job_weights[ji], job_dues[ji], len(job_ops_list[ji][round_i]["machines"]) if round_i < len(job_ops_list[ji]) else 0),
        )
        for ji in order:
            if round_i < len(job_ops_list[ji]):
                os_urgent.append(ji)
    os_fifo = []
    for round_i in range(max(len(x) for x in job_ops_list)):
        for ji in range(n_jobs):
            if round_i < len(job_ops_list[ji]):
                os_fifo.append(ji)
    os_edd = []
    for round_i in range(max(len(x) for x in job_ops_list)):
        for ji in sorted(range(n_jobs), key=lambda ji: (job_dues[ji], -job_weights[ji])):
            if round_i < len(job_ops_list[ji]):
                os_edd.append(ji)

    candidates.append((os_urgent, list(ms_fastest)))
    candidates.append((os_edd, list(ms_balanced)))
    candidates.append((os_fifo, list(ms_fastest)))
    candidates.append((os_urgent, list(ms_balanced)))

    base_os = list(os_urgent)
    for _ in range(8):
        ros = list(base_os)
        rng.shuffle(ros)
        rms = [rng.randrange(len(op_eligible_ms[g])) for g in range(n_ops)]
        candidates.append((ros, rms))

    curr_os, curr_ms = candidates[0]
    curr_fit, curr_c, curr_wt, _ = evaluate(curr_os, curr_ms, build_schedule=False)
    for cos, cms in candidates[1:]:
        f, c, w, _ = evaluate(cos, cms, build_schedule=False)
        if f < curr_fit:
            curr_os, curr_ms = cos, cms
            curr_fit, curr_c, curr_wt = f, c, w

    best_os = list(curr_os)
    best_ms = list(curr_ms)
    best_fit = curr_fit
    best_c = curr_c
    best_wt = curr_wt

    # Geometric cooling scheduled over wall-clock budget with stagnation reheating
    t_init = max(8.0, 0.12 * max(best_fit, 10.0))
    t_min = 0.05
    log_ratio = math.log(t_min / t_init)
    budget = max(0.05, float(time_limit_sec) - 0.05)

    iters = 0
    improvements = 0
    stagnant = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget:
            break

        frac = min(1.0, elapsed / budget)
        temp = t_init * math.exp(log_ratio * frac)
        if stagnant >= 6000:
            temp = max(temp, 0.25 * t_init)
            stagnant = 0

        cand_os = list(curr_os)
        cand_ms = list(curr_ms)
        r_move = rng.random()

        if r_move < 0.35 or not flex_indices:
            # OS Swap of two distinct-job positions
            i = rng.randrange(n_ops)
            j = rng.randrange(n_ops)
            if cand_os[i] != cand_os[j]:
                cand_os[i], cand_os[j] = cand_os[j], cand_os[i]
        elif r_move < 0.70:
            # OS Insert
            i = rng.randrange(n_ops)
            j = rng.randrange(n_ops)
            if i != j:
                val = cand_os.pop(i)
                cand_os.insert(j, val)
        else:
            # MS Reassign on a flexible operation
            g = rng.choice(flex_indices)
            nc = len(op_eligible_ms[g])
            old_m = cand_ms[g]
            new_m = rng.randrange(nc)
            if new_m == old_m:
                new_m = (old_m + 1) % nc
            cand_ms[g] = new_m

        # Occasionally perturb both OS and MS together for escaping local basins
        if rng.random() < 0.12 and flex_indices:
            g2 = rng.choice(flex_indices)
            cand_ms[g2] = rng.randrange(len(op_eligible_ms[g2]))

        cand_fit, cand_c, cand_wt, _ = evaluate(cand_os, cand_ms, build_schedule=False)
        iters += 1
        delta = cand_fit - curr_fit
        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
            curr_os = cand_os
            curr_ms = cand_ms
            curr_fit = cand_fit
            curr_c = cand_c
            curr_wt = cand_wt
            if curr_fit < best_fit:
                best_os = list(curr_os)
                best_ms = list(curr_ms)
                best_fit = curr_fit
                best_c = curr_c
                best_wt = curr_wt
                improvements += 1
                stagnant = 0
            else:
                stagnant += 1
        else:
            stagnant += 1

    _, final_c, final_wt, best_schedule = evaluate(best_os, best_ms, build_schedule=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_schedule is None:
        raise RuntimeError("SA failed to decode feasible schedule")

    res = _build_metrics_and_result(
        state=state,
        schedule=best_schedule,
        engine="sa_metaheuristic",
        status="FEASIBLE",
        elapsed_ms=elapsed_ms,
        extra={"iterations": iters, "improvements": improvements, "seed": seed},
    )
    if not res["audit"]["feasible"] or res["audit"]["violation_count"] != 0:
        raise RuntimeError(f"SA audit failed: {res['audit']}")
    return res
