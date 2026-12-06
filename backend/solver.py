# -*- coding: utf-8 -*-
"""
Chapter 3 & 4 Core Solver:
  - Primary engine: Google OR-Tools CP-SAT with multi-material BOM kitting,
    shared batch allocation (u_{ijrb}, z_{ijrb}), bi-objective (weighted sum +
    epsilon-constraint), and two-phase AddAssumptions + SufficientAssumptionsForInfeasibility.
  - Independent mathematical constraint auditor (audit_schedule).
  - Pure-LLM heuristic contrast simulator (solve_pure_llm_contrast).
  - Real-time Pareto frontier sampler (compute_pareto_frontier).
  - Built-in fallback engine (zero-dependency) when OR-Tools is unavailable.
"""
import math
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from ortools.sat.python import cp_model
    HAS_ORTOOLS = True
except ImportError:
    cp_model = None
    HAS_ORTOOLS = False


def _compute_horizon(state: Dict[str, Any], enable_kitting: bool = True) -> int:
    jobs = state["jobs"]
    materials = state["materials"]
    max_arrival = (
        max((b["arrival"] for m in materials.values() for b in m["batches"]), default=0)
        if enable_kitting
        else 0
    )
    max_unavail = max((u["end"] for u in state.get("machine_unavailable", [])), default=0)
    sum_max_proc = sum(max(o["machines"].values()) for j in jobs for o in j["operations"])
    return max_arrival + max_unavail + sum_max_proc + 40


def _build_ortools_model(
    state: Dict[str, Any],
    use_assumptions: bool,
    enable_kitting: bool = True,
    use_valid_inequalities: bool = True,
) -> Dict[str, Any]:
    """
    Build CP-SAT model.
    - use_assumptions=False: optimization model with hard constraints + objective.
    - use_assumptions=True: pure feasibility model (no Minimize) with AddAssumptions
      for SufficientAssumptionsForInfeasibility() extraction.
    - enable_kitting=False: disables BOM material kitting & batch constraints for ablation.
    - use_valid_inequalities=True: adds tight operation tail & kitting/workload lower bounds.
    """
    model = cp_model.CpModel()
    jobs = state["jobs"]
    machines = state["machines"]
    materials = state["materials"]
    horizon = _compute_horizon(state, enable_kitting=enable_kitting)

    S: Dict[Tuple[str, int], Any] = {}
    C: Dict[Tuple[str, int], Any] = {}
    X: Dict[Tuple[str, int, str], Any] = {}
    machine_intervals: Dict[str, List[Any]] = {m: [] for m in machines}
    U: Dict[Tuple[str, int, str, int], Any] = {}
    Z: Dict[Tuple[str, int, str, int], Any] = {}

    assumptions: List[Any] = []
    lit_meta: Dict[int, Dict[str, Any]] = {}

    def register_assumption(cid: str, desc: str, kind: str) -> Any:
        lit = model.NewBoolVar(f"assump_{cid}_{len(assumptions)}")
        assumptions.append(lit)
        lit_meta[lit.Index()] = {"cid": cid, "desc": desc, "kind": kind}
        return lit

    # 1. Operations & Flexible machine assignment
    for j in jobs:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = o["op_id"]
            s_var = model.NewIntVar(0, horizon, f"S_{jid}_{oid}")
            c_var = model.NewIntVar(0, horizon, f"C_{jid}_{oid}")
            S[(jid, oid)] = s_var
            C[(jid, oid)] = c_var

            x_lits = []
            for m, dur in o["machines"].items():
                x = model.NewBoolVar(f"x_{jid}_{oid}_{m}")
                X[(jid, oid, m)] = x
                x_lits.append(x)
                s_opt = model.NewIntVar(0, horizon, f"s_{jid}_{oid}_{m}")
                e_opt = model.NewIntVar(0, horizon, f"e_{jid}_{oid}_{m}")
                iv = model.NewOptionalIntervalVar(s_opt, dur, e_opt, x, f"iv_{jid}_{oid}_{m}")
                machine_intervals[m].append(iv)
                model.Add(s_opt == s_var).OnlyEnforceIf(x)
                model.Add(e_opt == c_var).OnlyEnforceIf(x)
                model.Add(c_var == s_var + dur).OnlyEnforceIf(x)
            model.AddExactlyOne(x_lits)

        ops_sorted = sorted(j["operations"], key=lambda x: x["op_id"])
        for k in range(len(ops_sorted) - 1):
            o1, o2 = ops_sorted[k]["op_id"], ops_sorted[k + 1]["op_id"]
            model.Add(S[(jid, o2)] >= C[(jid, o1)])

    # 2. Machine unavailability windows
    for u in state.get("machine_unavailable", []):
        if use_assumptions:
            lit = register_assumption(u["cid"], u["desc"], "MACHINE_UNAVAILABLE")
            iv = model.NewOptionalIntervalVar(
                u["start"], u["end"] - u["start"], u["end"], lit,
                f"unavail_{u['cid']}_{u['machine']}"
            )
        else:
            iv = model.NewIntervalVar(
                u["start"], u["end"] - u["start"], u["end"],
                f"unavail_{u['cid']}_{u['machine']}"
            )
        machine_intervals[u["machine"]].append(iv)

    for m, ivs in machine_intervals.items():
        if ivs:
            model.AddNoOverlap(ivs)

    # 3. Assignment rules
    for rule in state.get("assignment_rules", []):
        x = X[(rule["job_id"], rule["op_id"], rule["machine"])]
        target_val = 1 if rule["mode"] == "FORCE" else 0
        if use_assumptions:
            lit = register_assumption(rule["cid"], rule["desc"], "MACHINE_ASSIGNMENT_RULE")
            model.Add(x == target_val).OnlyEnforceIf(lit)
        else:
            model.Add(x == target_val)

    # 4. Multi-material BOM kitting & shared batch allocation
    if enable_kitting:
        for rid, m_info in materials.items():
            for b in m_info["batches"]:
                bid = b["batch_id"]
                batch_us = []
                for j in jobs:
                    jid = j["job_id"]
                    for o in j["operations"]:
                        oid = o["op_id"]
                        q = o.get("bom", {}).get(rid, 0)
                        if q > 0:
                            cap = min(q, b["qty"])
                            u_var = model.NewIntVar(0, cap, f"u_{jid}_{oid}_{rid}_{bid}")
                            z_var = model.NewBoolVar(f"z_{jid}_{oid}_{rid}_{bid}")
                            U[(jid, oid, rid, bid)] = u_var
                            Z[(jid, oid, rid, bid)] = z_var
                            if cap > 0:
                                model.Add(u_var >= 1).OnlyEnforceIf(z_var)
                            else:
                                model.Add(z_var == 0)
                            model.Add(u_var == 0).OnlyEnforceIf(z_var.Not())
                            model.Add(S[(jid, oid)] >= b["arrival"]).OnlyEnforceIf(z_var)
                            batch_us.append(u_var)
                if batch_us:
                    model.Add(sum(batch_us) <= b["qty"])

        for j in jobs:
            jid = j["job_id"]
            for o in j["operations"]:
                oid = o["op_id"]
                for rid, q in o.get("bom", {}).items():
                    if q > 0:
                        model.Add(sum(U[(jid, oid, rid, b["batch_id"])] for b in materials[rid]["batches"]) == q)

        # 5. Kitting priority allocations
        for kp in state.get("kitting_priorities", []):
            key = (kp["job_id"], kp["op_id"], kp["material_id"], kp["batch_id"])
            if use_assumptions:
                lit = register_assumption(kp["cid"], kp["desc"], "KITTING_PRIORITY_ALLOCATION")
                model.Add(U[key] == kp["qty"]).OnlyEnforceIf(lit)
            else:
                model.Add(U[key] == kp["qty"])

    # 6. Makespan, tardiness, hard deadlines & epsilon bound
    cmax = model.NewIntVar(0, horizon, "Cmax")
    tardiness_vars = {}
    for j in jobs:
        jid = j["job_id"]
        last_oid = max(o["op_id"] for o in j["operations"])
        c_last = C[(jid, last_oid)]
        model.Add(cmax >= c_last)
        t_var = model.NewIntVar(0, horizon, f"T_{jid}")
        model.Add(t_var >= c_last - j["due_date"])
        tardiness_vars[jid] = t_var

    for hd in state.get("hard_deadlines", []):
        jid = hd["job_id"]
        last_oid = max(o["op_id"] for o in next(jj for jj in jobs if jj["job_id"] == jid)["operations"])
        if use_assumptions:
            lit = register_assumption(hd["cid"], hd["desc"], "HARD_DEADLINE")
            model.Add(C[(jid, last_oid)] <= hd["deadline"]).OnlyEnforceIf(lit)
        else:
            model.Add(C[(jid, last_oid)] <= hd["deadline"])

    # 6b. Tight valid inequalities (VI-1 operation tail lower bound + VI-2 workload/kitting lower bound)
    if use_valid_inequalities and not use_assumptions:
        tail_lookup: Dict[Tuple[str, int], int] = {}
        active_machines: Set[str] = set()
        total_min_work = 0
        for j in jobs:
            jid = j["job_id"]
            ops_sorted = sorted(j["operations"], key=lambda x: x["op_id"])
            if not ops_sorted:
                continue
            last_oid = ops_sorted[-1]["op_id"]
            min_p = [min(int(d) for d in o["machines"].values()) for o in ops_sorted]
            active_machines.update(m for o in ops_sorted for m in o["machines"].keys())
            total_min_work += sum(min_p)

            running_tail = 0
            for k in range(len(ops_sorted) - 1, -1, -1):
                running_tail += min_p[k]
                oid = ops_sorted[k]["op_id"]
                tail_lookup[(jid, oid)] = running_tail
                # VI-1: Remaining minimum tail工时下界
                model.Add(C[(jid, last_oid)] >= S[(jid, oid)] + running_tail)
                model.Add(cmax >= S[(jid, oid)] + running_tail)

        # VI-2: Shop workload + multi-batch kitting arrival lower bound on Cmax
        lb_workload = math.ceil(total_min_work / len(active_machines)) if active_machines else 0
        lb_kitting = 0
        if enable_kitting:
            for rid, m_info in materials.items():
                consumers = [
                    (j["job_id"], o["op_id"], int(q))
                    for j in jobs
                    for o in j["operations"]
                    for q in [o.get("bom", {}).get(rid, 0)]
                    if int(q) > 0
                ]
                if not consumers:
                    continue
                total_demand = sum(q for _, _, q in consumers)
                min_tail = min(tail_lookup[(jid, oid)] for jid, oid, _ in consumers)
                by_arr: Dict[int, int] = {}
                for b in m_info.get("batches", []):
                    a = int(b["arrival"])
                    by_arr[a] = by_arr.get(a, 0) + int(b["qty"])
                cum_qty = 0
                for a in sorted(by_arr.keys()):
                    if total_demand > cum_qty:
                        lb_kitting = max(lb_kitting, a + min_tail)
                    cum_qty += by_arr[a]

        cmax_lb = min(horizon, max(0, lb_workload, lb_kitting))
        if cmax_lb > 0:
            model.Add(cmax >= cmax_lb)

    obj_cfg = state.get("objective", {})
    wt_expr = sum(j["weight"] * tardiness_vars[j["job_id"]] for j in jobs)
    if obj_cfg.get("mode") == "EPSILON_CONSTRAINT" and obj_cfg.get("makespan_ub") is not None:
        ub = int(obj_cfg["makespan_ub"])
        if use_assumptions:
            lit = register_assumption("EPS_CMAX", f"ε-约束: Cmax <= {ub}", "EPSILON_CONSTRAINT")
            model.Add(cmax <= ub).OnlyEnforceIf(lit)
        else:
            model.Add(cmax <= ub)
            # Lexicographic minimization: primary weighted tardiness, secondary Cmax
            model.Minimize((horizon + 1) * wt_expr + cmax)
    elif not use_assumptions:
        alpha = int(obj_cfg.get("alpha", 1))
        beta = int(obj_cfg.get("beta", 2))
        if alpha > 0 and beta == 0:
            model.Minimize((horizon + 1) * cmax + wt_expr)
        elif alpha == 0 and beta > 0:
            model.Minimize((horizon + 1) * wt_expr + cmax)
        else:
            model.Minimize(alpha * cmax + beta * wt_expr)

    if use_assumptions and assumptions:
        model.AddAssumptions(assumptions)

    return {
        "model": model,
        "S": S,
        "C": C,
        "X": X,
        "U": U,
        "Z": Z,
        "cmax": cmax,
        "horizon": horizon,
        "assumptions": assumptions,
        "lit_meta": lit_meta,
    }


def _apply_warm_start_hints(
    built: Dict[str, Any],
    state: Dict[str, Any],
    warm_start_solution: Dict[str, Any],
    enable_kitting: bool = True,
) -> int:
    """
    Inject CP-SAT AddHint values from a warm_start_solution dict (containing `schedule`).
    Guards against duplicate hints and out-of-range/invalid machine or batch keys.
    Returns total number of variable hints applied.
    """
    sched_items = warm_start_solution.get("schedule")
    if not isinstance(sched_items, list) or not sched_items:
        return 0

    model = built["model"]
    S, C, X, U, Z = built["S"], built["C"], built["X"], built["U"], built["Z"]
    horizon = int(built["horizon"])
    materials = state["materials"]
    op_lookup = {(j["job_id"], o["op_id"]): o for j in state["jobs"] for o in j["operations"]}

    hinted_indices: Set[int] = set()
    hint_count = 0

    def safe_hint(var: Any, val: int) -> None:
        nonlocal hint_count
        idx = var.Index()
        if idx not in hinted_indices:
            hinted_indices.add(idx)
            model.AddHint(var, int(val))
            hint_count += 1

    for item in sched_items:
        if not isinstance(item, dict):
            continue
        jid = item.get("job_id")
        oid = item.get("op_id")
        if jid is None or oid is None:
            continue
        key = (jid, int(oid))
        op_def = op_lookup.get(key)
        if op_def is None:
            continue

        raw_start = item.get("start")
        chosen_m = item.get("machine")
        clamped_start: Optional[int] = None
        if isinstance(raw_start, int) and not isinstance(raw_start, bool):
            clamped_start = max(0, min(horizon, raw_start))
            if key in S:
                safe_hint(S[key], clamped_start)

        if isinstance(chosen_m, str) and chosen_m in op_def["machines"]:
            for m_name in op_def["machines"]:
                x_var = X.get((jid, int(oid), m_name))
                if x_var is not None:
                    safe_hint(x_var, 1 if m_name == chosen_m else 0)
            if clamped_start is not None and key in C:
                dur = op_def["machines"][chosen_m]
                clamped_end = max(0, min(horizon, clamped_start + dur))
                safe_hint(C[key], clamped_end)
        else:
            raw_end = item.get("end")
            if isinstance(raw_end, int) and not isinstance(raw_end, bool) and key in C:
                safe_hint(C[key], max(0, min(horizon, raw_end)))

        if enable_kitting and isinstance(item.get("allocations"), list):
            alloc_map: Dict[Tuple[str, int], int] = {}
            for a in item["allocations"]:
                if not isinstance(a, dict):
                    continue
                rid = a.get("material_id")
                bid = a.get("batch_id")
                qty = a.get("qty", 0)
                if (
                    isinstance(rid, str)
                    and isinstance(bid, int)
                    and not isinstance(bid, bool)
                    and isinstance(qty, int)
                    and not isinstance(qty, bool)
                    and qty >= 0
                ):
                    alloc_map[(rid, bid)] = alloc_map.get((rid, bid), 0) + qty

            for rid, req_q in op_def.get("bom", {}).items():
                if req_q <= 0 or rid not in materials:
                    continue
                batches = materials[rid]["batches"]
                total_hinted_r = sum(alloc_map.get((rid, b["batch_id"]), 0) for b in batches)
                if total_hinted_r != req_q:
                    continue
                for b in batches:
                    bid = b["batch_id"]
                    u_key = (jid, int(oid), rid, bid)
                    if u_key not in U:
                        continue
                    q_used = alloc_map.get((rid, bid), 0)
                    cap = min(req_q, b["qty"])
                    q_clamped = max(0, min(cap, q_used))
                    safe_hint(U[u_key], q_clamped)
                    if u_key in Z:
                        safe_hint(Z[u_key], 1 if q_clamped > 0 else 0)

    return hint_count


def _extract_ortools_solution(
    state: Dict[str, Any],
    built: Dict[str, Any],
    solver: Any,
    status: int,
    elapsed_ms: float,
    enable_kitting: bool = True,
    num_variables: int = 0,
    num_constraints: int = 0,
) -> Dict[str, Any]:
    jobs = state["jobs"]
    materials = state["materials"]
    S, C, X, U, cmax = built["S"], built["C"], built["X"], built["U"], built["cmax"]

    schedule = []
    batch_usage = {rid: {b["batch_id"]: 0 for b in m_info["batches"]} for rid, m_info in materials.items()}
    for j in jobs:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = o["op_id"]
            chosen_m = next(m for m in o["machines"] if solver.Value(X[(jid, oid, m)]) == 1)
            st = solver.Value(S[(jid, oid)])
            en = solver.Value(C[(jid, oid)])
            allocs = []
            kit_ready = 0
            if enable_kitting:
                for rid in o.get("bom", {}).keys():
                    for b in materials[rid]["batches"]:
                        bid = b["batch_id"]
                        qty_used = solver.Value(U[(jid, oid, rid, bid)])
                        if qty_used > 0:
                            batch_usage[rid][bid] += qty_used
                            kit_ready = max(kit_ready, b["arrival"])
                            allocs.append({
                                "material_id": rid,
                                "batch_id": bid,
                                "qty": qty_used,
                                "arrival": b["arrival"],
                            })
            schedule.append({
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
                "duration": en - st,
                "kit_ready": kit_ready,
                "allocations": allocs,
            })

    job_metrics = []
    weighted_tardiness = 0
    for j in jobs:
        jid = j["job_id"]
        comp = max(item["end"] for item in schedule if item["job_id"] == jid)
        tard = max(0, comp - j["due_date"])
        weighted_tardiness += j["weight"] * tard
        job_metrics.append({
            "job_id": jid,
            "name": j["name"],
            "urgent": j["urgent"],
            "due_date": j["due_date"],
            "completion": comp,
            "tardiness": tard,
            "weight": j["weight"],
        })

    sorted_sched = sorted(schedule, key=lambda x: (x["start"], x["machine"]))
    audit = audit_schedule(state, sorted_sched, enable_kitting=enable_kitting)

    obj_val = round(float(solver.ObjectiveValue()), 4)
    best_bound = round(float(solver.BestObjectiveBound()), 4)
    if status == cp_model.OPTIMAL:
        gap_pct = 0.0
    else:
        gap_pct = round(max(0.0, (obj_val - best_bound) / max(1.0, obj_val) * 100.0), 4)

    return {
        "status": "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE",
        "engine": "ortools_cpsat",
        "solve_time_ms": elapsed_ms,
        "makespan": solver.Value(cmax),
        "weighted_tardiness": weighted_tardiness,
        "objective_value": obj_val,
        "best_bound": best_bound,
        "optimality_gap_pct": gap_pct,
        "num_variables": num_variables,
        "num_constraints": num_constraints,
        "schedule": sorted_sched,
        "job_metrics": job_metrics,
        "batch_usage": batch_usage,
        "conflict_core": [],
        "relaxation_options": [],
        "audit": audit,
    }


def _solve_with_ortools(
    state: Dict[str, Any],
    time_limit_s: float = 10.0,
    warm_start_solution: Optional[Dict[str, Any]] = None,
    enable_kitting: bool = True,
    use_valid_inequalities: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # Phase A: Bi-objective / epsilon-constraint optimization without AddAssumptions
    opt_built = _build_ortools_model(
        state,
        use_assumptions=False,
        enable_kitting=enable_kitting,
        use_valid_inequalities=use_valid_inequalities,
    )
    if warm_start_solution is not None:
        _apply_warm_start_hints(opt_built, state, warm_start_solution, enable_kitting=enable_kitting)

    proto = opt_built["model"].Proto()
    num_variables = len(proto.variables)
    num_constraints = len(proto.constraints)

    opt_solver = cp_model.CpSolver()
    opt_solver.parameters.max_time_in_seconds = time_limit_s
    opt_solver.parameters.num_search_workers = 8
    status = opt_solver.Solve(opt_built["model"])
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    if status == cp_model.MODEL_INVALID:
        raise RuntimeError(f"CP-SAT MODEL_INVALID: {opt_built['model'].Validate()}")

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return _extract_ortools_solution(
            state,
            opt_built,
            opt_solver,
            status,
            elapsed_ms,
            enable_kitting=enable_kitting,
            num_variables=num_variables,
            num_constraints=num_constraints,
        )

    if status == cp_model.UNKNOWN:
        return {
            "status": "UNKNOWN",
            "engine": "ortools_cpsat",
            "solve_time_ms": elapsed_ms,
            "makespan": None,
            "weighted_tardiness": None,
            "objective_value": None,
            "best_bound": None,
            "optimality_gap_pct": None,
            "num_variables": num_variables,
            "num_constraints": num_constraints,
            "schedule": [],
            "job_metrics": [],
            "batch_usage": {},
            "conflict_core": [],
            "relaxation_options": [],
            "audit": {"feasible": False, "violation_count": 0, "violations": []},
        }

    # Phase B: Pure feasibility model with AddAssumptions to extract minimal conflict core
    diag_built = _build_ortools_model(state, use_assumptions=True, enable_kitting=enable_kitting)
    conflict_core: List[Dict[str, Any]] = []
    if diag_built["assumptions"]:
        diag_solver = cp_model.CpSolver()
        diag_solver.parameters.max_time_in_seconds = min(5.0, time_limit_s)
        diag_solver.parameters.num_search_workers = 1
        diag_status = diag_solver.Solve(diag_built["model"])
        if diag_status == cp_model.MODEL_INVALID:
            raise RuntimeError(f"CP-SAT Diag MODEL_INVALID: {diag_built['model'].Validate()}")
        if diag_status == cp_model.INFEASIBLE:
            core_indices = list(diag_solver.SufficientAssumptionsForInfeasibility())
            conflict_core = [
                diag_built["lit_meta"][i]
                for i in core_indices
                if i in diag_built["lit_meta"]
            ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    relaxation_options = _build_relaxation_options(state, conflict_core)
    return {
        "status": "INFEASIBLE",
        "engine": "ortools_cpsat",
        "solve_time_ms": elapsed_ms,
        "makespan": None,
        "weighted_tardiness": None,
        "objective_value": None,
        "best_bound": None,
        "optimality_gap_pct": None,
        "num_variables": num_variables,
        "num_constraints": num_constraints,
        "schedule": [],
        "job_metrics": [],
        "batch_usage": {},
        "conflict_core": conflict_core,
        "relaxation_options": relaxation_options,
        "audit": {"feasible": False, "violation_count": len(conflict_core), "violations": []},
    }


def audit_schedule(
    state: Dict[str, Any], schedule: List[Dict[str, Any]], enable_kitting: bool = True
) -> Dict[str, Any]:
    """Independent post-hoc verifier across all Chapter 3 physical & kitting constraints."""
    violations: List[Dict[str, Any]] = []
    jobs = state["jobs"]
    materials = state["materials"]

    op_lookup = {(j["job_id"], o["op_id"]): o for j in jobs for o in j["operations"]}
    sched_lookup = {(s["job_id"], s["op_id"]): s for s in schedule}

    # 1. Operation completeness & machine/duration validity
    for key, o in op_lookup.items():
        s = sched_lookup.get(key)
        if s is None:
            violations.append({"type": "MISSING_OP", "message": f"缺少工序 {key[0]}-O{key[1]}"})
            continue
        m = s["machine"]
        if m not in o["machines"]:
            violations.append({"type": "INELIGIBLE_MACHINE", "message": f"{key[0]}-O{key[1]} 不可在 {m} 加工"})
        elif s["end"] - s["start"] != o["machines"][m]:
            violations.append({"type": "DURATION_MISMATCH", "message": f"{key[0]}-O{key[1]} 在 {m} 耗时应为 {o['machines'][m]}"})
        if s["start"] < 0:
            violations.append({"type": "NEGATIVE_START", "message": f"{key[0]}-O{key[1]} 开工时刻为负 ({s['start']})"})

    # 2. Job precedence
    for j in jobs:
        jid = j["job_id"]
        ops_sorted = sorted(j["operations"], key=lambda x: x["op_id"])
        for k in range(len(ops_sorted) - 1):
            s1 = sched_lookup.get((jid, ops_sorted[k]["op_id"]))
            s2 = sched_lookup.get((jid, ops_sorted[k + 1]["op_id"]))
            if s1 and s2 and s2["start"] < s1["end"]:
                violations.append({
                    "type": "PRECEDENCE",
                    "message": f"{jid}-O{ops_sorted[k + 1]['op_id']} 开工({s2['start']}) 早于前序完工({s1['end']})",
                })

    # 3. Machine no-overlap & maintenance windows
    by_machine: Dict[str, List[Dict[str, Any]]] = {m: [] for m in state["machines"]}
    for s in schedule:
        if s["machine"] in by_machine:
            by_machine[s["machine"]].append(s)

    for m, items in by_machine.items():
        items.sort(key=lambda x: (x["start"], x["end"]))
        for i in range(len(items) - 1):
            a, b = items[i], items[i + 1]
            if a["end"] > b["start"]:
                violations.append({
                    "type": "MACHINE_OVERLAP",
                    "message": f"设备 {m} 上 {a['job_id']}-O{a['op_id']}[{a['start']},{a['end']}] 与 {b['job_id']}-O{b['op_id']}[{b['start']},{b['end']}] 冲突重叠",
                })
        for u in state.get("machine_unavailable", []):
            if u["machine"] == m:
                for s in items:
                    if s["start"] < u["end"] and s["end"] > u["start"]:
                        violations.append({
                            "type": "MAINTENANCE_CONFLICT",
                            "message": f"{s['job_id']}-O{s['op_id']}[{s['start']},{s['end']}] 侵犯 {m} 检修窗口 [{u['start']},{u['end']}]",
                        })

    # 4. Assignment rules
    for rule in state.get("assignment_rules", []):
        s = sched_lookup.get((rule["job_id"], rule["op_id"]))
        if s:
            if rule["mode"] == "FORCE" and s["machine"] != rule["machine"]:
                violations.append({"type": "ASSIGNMENT_RULE", "message": f"{rule['job_id']}-O{rule['op_id']} 未在指定设备 {rule['machine']} 加工"})
            if rule["mode"] == "FORBID" and s["machine"] == rule["machine"]:
                violations.append({"type": "ASSIGNMENT_RULE", "message": f"{rule['job_id']}-O{rule['op_id']} 违规使用了回避设备 {rule['machine']}"})

    # 5. BOM kitting arrival & shared batch capacity
    if enable_kitting:
        batch_used: Dict[Tuple[str, int], int] = {
            (rid, b["batch_id"]): 0
            for rid, m_info in materials.items()
            for b in m_info["batches"]
        }
        batch_cap = {
            (rid, b["batch_id"]): (b["arrival"], b["qty"])
            for rid, m_info in materials.items()
            for b in m_info["batches"]
        }
        alloc_by_op_mat: Dict[Tuple[str, int, str, int], int] = {}

        for key, o in op_lookup.items():
            s = sched_lookup.get(key)
            if not s:
                continue
            allocs = s.get("allocations", [])
            for rid, req_q in o.get("bom", {}).items():
                got_q = sum(a["qty"] for a in allocs if a["material_id"] == rid)
                if got_q != req_q:
                    violations.append({
                        "type": "BOM_MISMATCH",
                        "message": f"{key[0]}-O{key[1]} 物料 {rid} 领料 {got_q} != BOM需求 {req_q}",
                    })
            for a in allocs:
                rid, bid, qty = a["material_id"], a["batch_id"], a["qty"]
                if (rid, bid) not in batch_cap:
                    violations.append({"type": "UNKNOWN_BATCH", "message": f"引用不存在批次 {rid}-b{bid}"})
                    continue
                arr, _ = batch_cap[(rid, bid)]
                batch_used[(rid, bid)] += qty
                alloc_by_op_mat[(key[0], key[1], rid, bid)] = alloc_by_op_mat.get((key[0], key[1], rid, bid), 0) + qty
                if s["start"] < arr:
                    violations.append({
                        "type": "KITTING_ARRIVAL",
                        "message": f"{key[0]}-O{key[1]} 在 t={s['start']} 提前开工，早于 {rid}-b{bid} 到货时刻 t={arr}",
                    })

        for (rid, bid), used in batch_used.items():
            _, cap = batch_cap[(rid, bid)]
            if used > cap:
                violations.append({
                    "type": "BATCH_OVERALLOCATION",
                    "message": f"共享批次 {rid}-b{bid} 超额领料：分配 {used} > 库存上限 {cap}",
                })

        # 6. Kitting priorities
        for kp in state.get("kitting_priorities", []):
            got = alloc_by_op_mat.get((kp["job_id"], kp["op_id"], kp["material_id"], kp["batch_id"]), 0)
            if got != kp["qty"]:
                violations.append({
                    "type": "KITTING_PRIORITY",
                    "message": f"{kp['job_id']}-O{kp['op_id']} 未满足优先锁 {kp['material_id']}-b{kp['batch_id']} ({got}/{kp['qty']})",
                })

    # 7. Hard deadlines & epsilon bound
    makespan = max((s["end"] for s in schedule), default=0)
    for hd in state.get("hard_deadlines", []):
        jid = hd["job_id"]
        comp = max((s["end"] for s in schedule if s["job_id"] == jid), default=0)
        if comp > hd["deadline"]:
            violations.append({
                "type": "HARD_DEADLINE",
                "message": f"工件 {jid} 完工时刻 {comp} 超过硬交期 {hd['deadline']}",
            })

    obj_cfg = state.get("objective", {})
    if obj_cfg.get("mode") == "EPSILON_CONSTRAINT" and obj_cfg.get("makespan_ub") is not None:
        ub = int(obj_cfg["makespan_ub"])
        if makespan > ub:
            violations.append({
                "type": "EPSILON_BOUND",
                "message": f"最大完工时间 {makespan} 超出 ε-上限 {ub}",
            })

    return {
        "feasible": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


def solve_pure_llm_contrast(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pure-LLM contrast baseline simulator:
    Simulates an unverified LLM directly emitting a schedule without Layer 1-3 guardrails
    or CP-SAT kitting/conflict checks — greedily assigns fastest machine, ignores shared
    spot batch contention (naively pulls from batch 0 at t=0), and ignores maintenance gaps.
    """
    t0 = time.perf_counter()
    jobs = sorted(state["jobs"], key=lambda j: (-j["weight"], j["due_date"], j["job_id"]))
    materials = state["materials"]
    machine_free = {m: 0 for m in state["machines"]}
    schedule: List[Dict[str, Any]] = []
    batch_usage = {rid: {b["batch_id"]: 0 for b in m_info["batches"]} for rid, m_info in materials.items()}

    for j in jobs:
        jid = j["job_id"]
        prev_end = 0
        for o in sorted(j["operations"], key=lambda x: x["op_id"]):
            oid = o["op_id"]
            # Greedy fastest machine regardless of maintenance windows or FORBID rules
            best_m, dur = min(o["machines"].items(), key=lambda kv: (kv[1], machine_free.get(kv[0], 0)))
            st = max(prev_end, machine_free.get(best_m, 0))
            en = st + dur
            machine_free[best_m] = en
            prev_end = en

            # Naive kitting assumption: always pull from batch 0 (or earliest batch) without checking qty/arrival
            allocs = []
            for rid, q in o.get("bom", {}).items():
                if q <= 0:
                    continue
                batches = sorted(materials[rid]["batches"], key=lambda b: b["arrival"])
                b0 = batches[0]
                bid = b0["batch_id"]
                batch_usage[rid][bid] += q
                allocs.append({
                    "material_id": rid,
                    "batch_id": bid,
                    "qty": q,
                    "arrival": b0["arrival"],
                })

            schedule.append({
                "job_id": jid,
                "job_name": j["name"],
                "urgent": j["urgent"],
                "weight": j["weight"],
                "due_date": j["due_date"],
                "op_id": oid,
                "op_name": o["name"],
                "machine": best_m,
                "start": st,
                "end": en,
                "duration": dur,
                "kit_ready": max((a["arrival"] for a in allocs), default=0),
                "allocations": allocs,
            })

    makespan = max((s["end"] for s in schedule), default=0)
    job_metrics = []
    weighted_tardiness = 0
    for j in state["jobs"]:
        jid = j["job_id"]
        comp = max((s["end"] for s in schedule if s["job_id"] == jid), default=0)
        tard = max(0, comp - j["due_date"])
        weighted_tardiness += j["weight"] * tard
        job_metrics.append({
            "job_id": jid,
            "name": j["name"],
            "urgent": j["urgent"],
            "due_date": j["due_date"],
            "completion": comp,
            "tardiness": tard,
            "weight": j["weight"],
        })

    sorted_sched = sorted(schedule, key=lambda x: (x["start"], x["machine"]))
    audit = audit_schedule(state, sorted_sched)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "status": "UNVERIFIED_HEURISTIC",
        "engine": "pure_llm_contrast",
        "solve_time_ms": elapsed_ms,
        "makespan": makespan,
        "weighted_tardiness": weighted_tardiness,
        "schedule": sorted_sched,
        "job_metrics": job_metrics,
        "batch_usage": batch_usage,
        "conflict_core": [],
        "relaxation_options": [],
        "audit": audit,
    }


def compute_pareto_frontier(
    state: Dict[str, Any], max_points: int = 7, time_limit_sec: float = 2.0
) -> List[Dict[str, Any]]:
    """Sample real CP-SAT Pareto tradeoff points between min-Cmax and min-WeightedTardiness."""
    if not HAS_ORTOOLS:
        return []

    st_min_c = deepcopy(state)
    st_min_c["objective"] = {"mode": "WEIGHTED_SUM", "alpha": 1, "beta": 0, "makespan_ub": None}
    sol_min_c = solve_fjsp_kitting(st_min_c, time_limit_sec=time_limit_sec)
    if sol_min_c["status"] not in ("OPTIMAL", "FEASIBLE"):
        return []

    st_min_w = deepcopy(state)
    st_min_w["objective"] = {"mode": "WEIGHTED_SUM", "alpha": 0, "beta": 1, "makespan_ub": None}
    sol_min_w = solve_fjsp_kitting(st_min_w, time_limit_sec=time_limit_sec)
    if sol_min_w["status"] not in ("OPTIMAL", "FEASIBLE"):
        return []

    c_lo = sol_min_c["makespan"]
    c_hi = sol_min_w["makespan"]
    if c_lo is None or c_hi is None:
        return []

    candidates: List[Dict[str, Any]] = [
        {
            "makespan_ub": c_lo,
            "makespan": sol_min_c["makespan"],
            "weighted_tardiness": sol_min_c["weighted_tardiness"],
            "status": sol_min_c["status"],
            "optimality_gap_pct": sol_min_c.get("optimality_gap_pct"),
            "solve_time_ms": sol_min_c.get("solve_time_ms"),
        },
        {
            "makespan_ub": c_hi,
            "makespan": sol_min_w["makespan"],
            "weighted_tardiness": sol_min_w["weighted_tardiness"],
            "status": sol_min_w["status"],
            "optimality_gap_pct": sol_min_w.get("optimality_gap_pct"),
            "solve_time_ms": sol_min_w.get("solve_time_ms"),
        },
    ]

    if c_hi > c_lo:
        ubs = sorted({
            c_lo + round((c_hi - c_lo) * i / (max_points - 1))
            for i in range(max_points)
        })
        prev_sol: Optional[Dict[str, Any]] = sol_min_c
        for ub in ubs:
            st_eps = deepcopy(state)
            st_eps["objective"] = {"mode": "EPSILON_CONSTRAINT", "alpha": 1, "beta": 2, "makespan_ub": ub}
            warm = (
                prev_sol
                if prev_sol is not None
                and prev_sol.get("makespan") is not None
                and prev_sol["makespan"] <= ub
                else None
            )
            sol_eps = solve_fjsp_kitting(
                st_eps,
                time_limit_sec=time_limit_sec,
                warm_start_solution=warm,
            )
            if sol_eps["status"] in ("OPTIMAL", "FEASIBLE"):
                prev_sol = sol_eps
                candidates.append({
                    "makespan_ub": ub,
                    "makespan": sol_eps["makespan"],
                    "weighted_tardiness": sol_eps["weighted_tardiness"],
                    "status": sol_eps["status"],
                    "optimality_gap_pct": sol_eps.get("optimality_gap_pct"),
                    "solve_time_ms": sol_eps.get("solve_time_ms"),
                })

    # Deduplicate by (makespan, weighted_tardiness) keeping lowest makespan_ub / OPTIMAL preference
    dedup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for pt in candidates:
        key = (int(pt["makespan"]), int(pt["weighted_tardiness"]))
        if key not in dedup or (pt["status"] == "OPTIMAL" and dedup[key]["status"] != "OPTIMAL"):
            dedup[key] = pt

    # Strict non-dominated filtering in (makespan, weighted_tardiness)
    unique_pts = sorted(dedup.values(), key=lambda p: (p["makespan"], p["weighted_tardiness"]))
    nondominated: List[Dict[str, Any]] = []
    for p in unique_pts:
        dominated = any(
            q is not p
            and q["makespan"] <= p["makespan"]
            and q["weighted_tardiness"] <= p["weighted_tardiness"]
            and (q["makespan"] < p["makespan"] or q["weighted_tardiness"] < p["weighted_tardiness"])
            for q in unique_pts
        )
        if not dominated:
            nondominated.append(p)
    return nondominated


def _try_schedule_builtin(
    state: Dict[str, Any], seed_mode: int = 0, enable_kitting: bool = True
) -> Optional[Dict[str, Any]]:
    """
    Deterministic constructive scheduler honoring all hard constraints (zero-dep fallback).
    """
    jobs = state["jobs"]
    machines = state["machines"]
    materials = state["materials"]

    rem_qty = {
        rid: {b["batch_id"]: b["qty"] for b in m_info["batches"]}
        for rid, m_info in materials.items()
    }
    arr_map = {
        rid: {b["batch_id"]: b["arrival"] for b in m_info["batches"]}
        for rid, m_info in materials.items()
    }

    locked_allocs: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for kp in state.get("kitting_priorities", []):
        rid, bid, q = kp["material_id"], kp["batch_id"], kp["qty"]
        if rem_qty[rid][bid] < q:
            return None
        rem_qty[rid][bid] -= q
        locked_allocs.setdefault((kp["job_id"], kp["op_id"], rid), []).append({
            "material_id": rid, "batch_id": bid, "qty": q, "arrival": arr_map[rid][bid]
        })

    hd_map = {hd["job_id"]: hd["deadline"] for hd in state.get("hard_deadlines", [])}
    rule_map: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in state.get("assignment_rules", []):
        rule_map.setdefault((r["job_id"], r["op_id"]), []).append(r)

    def job_priority(j):
        jid = j["job_id"]
        has_hd = 0 if jid in hd_map else 1
        eff_due = hd_map.get(jid, j["due_date"])
        if seed_mode == 0:
            return (has_hd, -j["weight"], eff_due, jid)
        elif seed_mode == 1:
            return (has_hd, eff_due, -j["weight"], jid)
        else:
            tot_p = sum(min(o["machines"].values()) for o in j["operations"])
            return (has_hd, eff_due - tot_p, -j["weight"], jid)

    sorted_jobs = sorted(jobs, key=job_priority)

    op_allocs: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    op_kit_ready: Dict[Tuple[str, int], int] = {}
    for j in sorted_jobs:
        jid = j["job_id"]
        for o in sorted(j["operations"], key=lambda x: x["op_id"]):
            oid = o["op_id"]
            if not enable_kitting:
                op_allocs[(jid, oid)] = []
                op_kit_ready[(jid, oid)] = 0
                continue
            allocs = []
            ready = 0
            for rid, q_need in o.get("bom", {}).items():
                if (jid, oid, rid) in locked_allocs:
                    for la in locked_allocs[(jid, oid, rid)]:
                        allocs.append(la)
                        ready = max(ready, la["arrival"])
                        q_need -= la["qty"]
                if q_need > 0:
                    for b in sorted(materials[rid]["batches"], key=lambda x: x["arrival"]):
                        bid = b["batch_id"]
                        take = min(q_need, rem_qty[rid][bid])
                        if take > 0:
                            rem_qty[rid][bid] -= take
                            q_need -= take
                            ready = max(ready, b["arrival"])
                            allocs.append({
                                "material_id": rid, "batch_id": bid, "qty": take, "arrival": b["arrival"]
                            })
                        if q_need == 0:
                            break
                if q_need > 0:
                    return None
            op_allocs[(jid, oid)] = allocs
            op_kit_ready[(jid, oid)] = ready

    occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in machines}
    for u in state.get("machine_unavailable", []):
        occ[u["machine"]].append((u["start"], u["end"]))

    def earliest_slot(m: str, est: int, dur: int) -> int:
        intervals = sorted(occ[m])
        t = est
        for s_i, e_i in intervals:
            if t + dur <= s_i:
                break
            if t < e_i:
                t = e_i
        return t

    next_op_idx = {j["job_id"]: 0 for j in jobs}
    job_ops = {j["job_id"]: sorted(j["operations"], key=lambda x: x["op_id"]) for j in jobs}
    job_lookup = {j["job_id"]: j for j in jobs}
    pred_end = {j["job_id"]: 0 for j in jobs}
    schedule = []

    total_ops = sum(len(v) for v in job_ops.values())
    for _ in range(total_ops):
        candidates = []
        for j in sorted_jobs:
            jid = j["job_id"]
            idx = next_op_idx[jid]
            if idx < len(job_ops[jid]):
                o = job_ops[jid][idx]
                est = max(pred_end[jid], op_kit_ready[(jid, o["op_id"])])
                rem_work = sum(min(oo["machines"].values()) for oo in job_ops[jid][idx:])
                eff_due = hd_map.get(jid, j["due_date"])
                if seed_mode == 0:
                    score = (0 if jid in hd_map else 1, -j["weight"], est, eff_due)
                elif seed_mode == 1:
                    score = (0 if jid in hd_map else 1, est, eff_due - rem_work, -j["weight"])
                else:
                    score = (0 if jid in hd_map else 1, eff_due - rem_work, est, -j["weight"])
                candidates.append((score, jid, o, est))
        candidates.sort(key=lambda x: x[0])
        _, jid, o, est = candidates[0]
        oid = o["op_id"]
        j = job_lookup[jid]

        eligible = dict(o["machines"])
        for rule in rule_map.get((jid, oid), []):
            if rule["mode"] == "FORCE":
                eligible = {k: v for k, v in eligible.items() if k == rule["machine"]}
            elif rule["mode"] == "FORBID":
                eligible.pop(rule["machine"], None)
        if not eligible:
            return None

        best_m, best_st, best_en = None, None, None
        for m, dur in eligible.items():
            st = earliest_slot(m, est, dur)
            en = st + dur
            if best_en is None or en < best_en or (en == best_en and st < best_st):
                best_m, best_st, best_en = m, st, en

        occ[best_m].append((best_st, best_en))
        pred_end[jid] = best_en
        next_op_idx[jid] += 1
        schedule.append({
            "job_id": jid, "job_name": j["name"], "urgent": j["urgent"],
            "weight": j["weight"], "due_date": j["due_date"],
            "op_id": oid, "op_name": o["name"], "machine": best_m,
            "start": best_st, "end": best_en, "duration": best_en - best_st,
            "kit_ready": op_kit_ready[(jid, oid)],
            "allocations": op_allocs[(jid, oid)],
        })

    job_metrics = []
    weighted_tardiness = 0
    makespan = max(item["end"] for item in schedule) if schedule else 0
    for j in jobs:
        jid = j["job_id"]
        comp = max(item["end"] for item in schedule if item["job_id"] == jid)
        if jid in hd_map and comp > hd_map[jid]:
            return None
        tard = max(0, comp - j["due_date"])
        weighted_tardiness += j["weight"] * tard
        job_metrics.append({
            "job_id": jid, "name": j["name"], "urgent": j["urgent"],
            "due_date": j["due_date"], "completion": comp, "tardiness": tard, "weight": j["weight"],
        })

    obj_cfg = state.get("objective", {})
    if obj_cfg.get("mode") == "EPSILON_CONSTRAINT" and obj_cfg.get("makespan_ub") is not None:
        if makespan > int(obj_cfg["makespan_ub"]):
            return None

    batch_usage = {rid: {b["batch_id"]: 0 for b in m_info["batches"]} for rid, m_info in materials.items()}
    for item in schedule:
        for a in item["allocations"]:
            batch_usage[a["material_id"]][a["batch_id"]] += a["qty"]

    sorted_sched = sorted(schedule, key=lambda x: (x["start"], x["machine"]))
    return {
        "makespan": makespan,
        "weighted_tardiness": weighted_tardiness,
        "schedule": sorted_sched,
        "job_metrics": job_metrics,
        "batch_usage": batch_usage,
        "audit": audit_schedule(state, sorted_sched, enable_kitting=enable_kitting),
    }


def _solve_with_builtin(
    state: Dict[str, Any], enable_kitting: bool = True
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    obj_cfg = state.get("objective", {})
    alpha = int(obj_cfg.get("alpha", 1))
    beta = int(obj_cfg.get("beta", 2))

    best = None
    best_val = None
    for mode in (0, 1, 2):
        res = _try_schedule_builtin(state, seed_mode=mode, enable_kitting=enable_kitting)
        if res is not None:
            val = (
                res["weighted_tardiness"]
                if obj_cfg.get("mode") == "EPSILON_CONSTRAINT"
                else alpha * res["makespan"] + beta * res["weighted_tardiness"]
            )
            if best is None or val < best_val:
                best = res
                best_val = val

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    if best is not None:
        return {
            "status": "FEASIBLE",
            "engine": "builtin_fallback",
            "solve_time_ms": elapsed_ms,
            "objective_value": float(best_val) if best_val is not None else None,
            "best_bound": None,
            "optimality_gap_pct": None,
            "num_variables": 0,
            "num_constraints": 0,
            **best,
            "conflict_core": [],
            "relaxation_options": [],
        }

    conflict_core = _diagnose_builtin_conflict(state)
    relaxation_options = _build_relaxation_options(state, conflict_core)
    return {
        "status": "INFEASIBLE",
        "engine": "builtin_fallback",
        "solve_time_ms": elapsed_ms,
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
        "conflict_core": conflict_core,
        "relaxation_options": relaxation_options,
        "audit": {"feasible": False, "violation_count": len(conflict_core), "violations": []},
    }


def _diagnose_builtin_conflict(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    tagged = []
    for kp in state.get("kitting_priorities", []):
        tagged.append(("kitting_priorities", kp["cid"], kp["desc"], "KITTING_PRIORITY_ALLOCATION"))
    for hd in state.get("hard_deadlines", []):
        tagged.append(("hard_deadlines", hd["cid"], hd["desc"], "HARD_DEADLINE"))
    for u in state.get("machine_unavailable", []):
        tagged.append(("machine_unavailable", u["cid"], u["desc"], "MACHINE_UNAVAILABLE"))
    for r in state.get("assignment_rules", []):
        tagged.append(("assignment_rules", r["cid"], r["desc"], "MACHINE_ASSIGNMENT_RULE"))
    if state.get("objective", {}).get("mode") == "EPSILON_CONSTRAINT" and state["objective"].get("makespan_ub") is not None:
        tagged.append(("epsilon", "EPS_CMAX", f"ε-约束: Cmax <= {state['objective']['makespan_ub']}", "EPSILON_CONSTRAINT"))

    core = []
    for key, cid, desc, kind in tagged:
        test_st = deepcopy(state)
        if key == "epsilon":
            test_st["objective"]["mode"] = "WEIGHTED_SUM"
            test_st["objective"]["makespan_ub"] = None
        else:
            test_st[key] = [x for x in test_st[key] if x["cid"] != cid]
        if _try_schedule_builtin(test_st, 0) is not None or _try_schedule_builtin(test_st, 1) is not None:
            core.append({"cid": cid, "desc": desc, "kind": kind})

    if not core:
        for _, cid, desc, kind in tagged[:3]:
            core.append({"cid": cid, "desc": desc, "kind": kind})
    return core


def _build_relaxation_options(state: Dict[str, Any], conflict_core: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    options = []
    seen = set()
    for item in conflict_core:
        kind = item["kind"]
        cid = item["cid"]
        if (kind, cid) in seen:
            continue
        seen.add((kind, cid))
        if kind == "HARD_DEADLINE":
            options.append({
                "action_id": f"RELAX_HD_{cid}",
                "label": f"松弛 {cid}（硬交期转为软交期计入拖期）",
                "type": "DROP_HARD_DEADLINE",
                "cid": cid,
            })
        elif kind == "KITTING_PRIORITY_ALLOCATION":
            options.append({
                "action_id": f"RELAX_KP_{cid}",
                "label": f"释放 {cid} 现货锁定，由求解器自动分配批次",
                "type": "DROP_KITTING_PRIORITY",
                "cid": cid,
            })
        elif kind == "EPSILON_CONSTRAINT":
            ub = state["objective"].get("makespan_ub") or 40
            options.append({
                "action_id": "RELAX_EPS",
                "label": f"将完工时间上限放宽至 {ub + 10}",
                "type": "RAISE_EPSILON",
                "new_ub": ub + 10,
            })
        elif kind == "MACHINE_UNAVAILABLE":
            options.append({
                "action_id": f"RELAX_MU_{cid}",
                "label": f"延后/取消检修窗口 {cid}",
                "type": "DROP_MACHINE_UNAVAILABLE",
                "cid": cid,
            })
        elif kind == "MACHINE_ASSIGNMENT_RULE":
            options.append({
                "action_id": f"RELAX_AR_{cid}",
                "label": f"撤销设备指派规则 {cid}",
                "type": "DROP_ASSIGNMENT_RULE",
                "cid": cid,
            })
    if not options:
        options.append({
            "action_id": "RESET_DYNAMIC",
            "label": "回退本轮冲突约束并恢复可行基线",
            "type": "DROP_ALL_DYNAMIC",
        })
    return options


def solve_fjsp_kitting(
    state: Dict[str, Any],
    time_limit_s: Optional[float] = None,
    time_limit_sec: Optional[float] = None,
    warm_start_solution: Optional[Dict[str, Any]] = None,
    enable_kitting: bool = True,
    use_valid_inequalities: bool = True,
) -> Dict[str, Any]:
    effective_limit = (
        float(time_limit_sec)
        if time_limit_sec is not None
        else (float(time_limit_s) if time_limit_s is not None else 10.0)
    )
    if HAS_ORTOOLS:
        return _solve_with_ortools(
            state,
            time_limit_s=effective_limit,
            warm_start_solution=warm_start_solution,
            enable_kitting=enable_kitting,
            use_valid_inequalities=use_valid_inequalities,
        )
    return _solve_with_builtin(state, enable_kitting=enable_kitting)
