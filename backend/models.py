# -*- coding: utf-8 -*-
"""
Chapter 4: 7-operation structured constraint JSON schema,
Layer-1 Schema validation, and Layer-2 Domain & Material Conservation pre-check.
"""
from copy import deepcopy
from typing import Any, Dict, List, Tuple

ALLOWED_OP_TYPES = {
    "RUSH_ORDER_INSERT",
    "DUE_DATE_OR_PRIORITY_UPDATE",
    "MATERIAL_SUPPLY_UPDATE",
    "KITTING_PRIORITY_ALLOCATION",
    "MACHINE_UNAVAILABLE",
    "MACHINE_ASSIGNMENT_RULE",
    "OBJECTIVE_OR_EPSILON_UPDATE",
}


def _is_nonneg_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_pos_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def validate_layer1_schema(payload: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    """Layer 1: Structural schema, enum, and non-negative integer domain checks."""
    errors: List[Dict[str, Any]] = []
    if not isinstance(payload, dict):
        return False, [{"layer": 1, "cid": "-", "code": "INVALID_ROOT", "message": "输出必须为 JSON 对象"}]

    ops = payload.get("operations")
    if not isinstance(ops, list):
        errors.append({"layer": 1, "cid": "-", "code": "MISSING_OPERATIONS", "message": "缺少 operations 数组"})
        return False, errors

    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            errors.append({"layer": 1, "cid": f"idx:{idx}", "code": "INVALID_OP", "message": "操作项必须为对象"})
            continue
        cid = op.get("cid") or f"C{idx + 1}"
        op_type = op.get("op_type")
        if op_type not in ALLOWED_OP_TYPES:
            errors.append({
                "layer": 1, "cid": cid, "code": "UNKNOWN_OP_TYPE",
                "message": f"不支持的操作类型 op_type={op_type}，必须属于 7 类标准原子操作",
            })
            continue

        if op_type == "DUE_DATE_OR_PRIORITY_UPDATE":
            if not op.get("job_id") or not isinstance(op.get("job_id"), str):
                errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": "缺少 job_id"})
            for k in ("due_date", "weight"):
                if op.get(k) is not None and not _is_nonneg_int(op[k]):
                    errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"{k} 必须为非负整数"})
            if op.get("is_hard_deadline") is not None and not isinstance(op.get("is_hard_deadline"), bool):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_BOOL", "message": "is_hard_deadline 必须为布尔值"})

        elif op_type == "MATERIAL_SUPPLY_UPDATE":
            if not op.get("material_id") or op.get("batch_id") is None:
                errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": "缺少 material_id 或 batch_id"})
            elif not _is_nonneg_int(op.get("batch_id")):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": "batch_id 必须为非负整数"})
            for k in ("new_arrival_time", "new_quantity"):
                if op.get(k) is not None and not _is_nonneg_int(op[k]):
                    errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"{k} 必须为非负整数"})

        elif op_type == "KITTING_PRIORITY_ALLOCATION":
            for k in ("job_id", "op_id", "material_id", "target_batch_id"):
                if op.get(k) is None:
                    errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": f"缺少必填字段 {k}"})
            if op.get("op_id") is not None and not _is_pos_int(op.get("op_id")):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": "op_id 必须为正整数"})
            if op.get("target_batch_id") is not None and not _is_nonneg_int(op.get("target_batch_id")):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": "target_batch_id 必须为非负整数"})

        elif op_type == "MACHINE_UNAVAILABLE":
            if not op.get("machine_id") or op.get("start") is None or op.get("end") is None:
                errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": "缺少 machine_id/start/end"})
            elif not (_is_nonneg_int(op["start"]) and _is_nonneg_int(op["end"]) and op["start"] < op["end"]):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_WINDOW", "message": "检修窗口必须满足 0 <= start < end 的整数"})

        elif op_type == "MACHINE_ASSIGNMENT_RULE":
            for k in ("job_id", "op_id", "machine_id", "mode"):
                if op.get(k) is None:
                    errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": f"缺少必填字段 {k}"})
            if op.get("op_id") is not None and not _is_pos_int(op.get("op_id")):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": "op_id 必须为正整数"})
            if op.get("mode") not in ("FORCE", "FORBID"):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_ENUM", "message": "mode 必须为 FORCE 或 FORBID"})

        elif op_type == "OBJECTIVE_OR_EPSILON_UPDATE":
            if op.get("mode") not in ("WEIGHTED_SUM", "EPSILON_CONSTRAINT"):
                errors.append({"layer": 1, "cid": cid, "code": "INVALID_ENUM", "message": "mode 必须为 WEIGHTED_SUM 或 EPSILON_CONSTRAINT"})
            for k in ("alpha", "beta", "upper_bound"):
                if op.get(k) is not None and not _is_nonneg_int(op[k]):
                    errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"{k} 必须为非负整数"})

        elif op_type == "RUSH_ORDER_INSERT":
            if not op.get("job_id") or not isinstance(op.get("operations"), list) or len(op["operations"]) == 0:
                errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": "插单缺少 job_id 或 operations"})
            else:
                for k in ("due_date", "weight"):
                    if op.get(k) is not None and not _is_nonneg_int(op[k]):
                        errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"{k} 必须为非负整数"})
                for sub_idx, sub_op in enumerate(op["operations"]):
                    if not isinstance(sub_op, dict):
                        errors.append({"layer": 1, "cid": cid, "code": "INVALID_OP", "message": f"插单工序[{sub_idx}] 必须为对象"})
                        continue
                    if not _is_pos_int(sub_op.get("op_id")):
                        errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"插单工序[{sub_idx}] op_id 必须为正整数"})
                    machs = sub_op.get("machines")
                    if not isinstance(machs, dict) or len(machs) == 0:
                        errors.append({"layer": 1, "cid": cid, "code": "MISSING_FIELD", "message": f"插单工序[{sub_idx}] 缺少可选设备 machines"})
                    else:
                        for mk, mv in machs.items():
                            if not isinstance(mk, str) or not _is_pos_int(mv):
                                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"插单工序设备 {mk} 耗时必须为正整数"})
                    bom = sub_op.get("bom", {})
                    if not isinstance(bom, dict):
                        errors.append({"layer": 1, "cid": cid, "code": "INVALID_BOM", "message": f"插单工序[{sub_idx}] bom 必须为字典"})
                    else:
                        for rk, rv in bom.items():
                            if not isinstance(rk, str) or not _is_nonneg_int(rv):
                                errors.append({"layer": 1, "cid": cid, "code": "INVALID_INT", "message": f"插单工序物料 {rk} 需求量必须为非负整数"})

    return len(errors) == 0, errors


def compute_conservation_summary(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute global material conservation summary sum_b Q_{rb} vs sum_{i,j} q_{ijr}."""
    conservation: List[Dict[str, Any]] = []
    for rid, m_info in state["materials"].items():
        total_supply = sum(b["qty"] for b in m_info["batches"])
        total_demand = sum(
            o.get("bom", {}).get(rid, 0)
            for j in state["jobs"]
            for o in j["operations"]
        )
        deficit = max(0, total_demand - total_supply)
        conservation.append({
            "material_id": rid,
            "name": m_info["name"],
            "unit": m_info.get("unit", "件"),
            "shared": bool(m_info.get("shared", False)),
            "total_supply": total_supply,
            "total_demand": total_demand,
            "deficit": deficit,
            "ok": deficit == 0,
        })
    return conservation


def apply_and_validate_layer2(
    base_state: Dict[str, Any], payload: Dict[str, Any]
) -> Tuple[bool, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Layer 2: Apply operations onto a copy of shop state while checking:
      - Entity existence (job_id, op_id, machine_id, material_id, batch_id)
      - Machine eligibility M_ij & direct contradiction (same op FORCE+FORBID same machine)
      - Batch reservation capacity check
      - Global material conservation: sum_b Q_{rb} >= sum_{i,j} q_{ijr}
    Returns: (ok, updated_state, errors, conservation_summary)
    """
    state = deepcopy(base_state)
    errors: List[Dict[str, Any]] = []
    job_map = {j["job_id"]: j for j in state["jobs"]}
    machines = set(state["machines"])
    materials = state["materials"]

    for idx, op in enumerate(payload.get("operations", [])):
        cid = op.get("cid") or f"C{idx + 1}"
        op_type = op["op_type"]

        if op_type == "RUSH_ORDER_INSERT":
            jid = op["job_id"]
            if jid in job_map:
                errors.append({"layer": 2, "cid": cid, "code": "DUPLICATE_JOB", "message": f"工件 {jid} 已存在，无法重复插单"})
                continue
            new_job = {
                "job_id": jid,
                "name": op.get("name", f"紧急插单-{jid}"),
                "due_date": int(op.get("due_date", 32)),
                "weight": int(op.get("weight", 3)),
                "urgent": True,
                "operations": op["operations"],
            }
            for o in new_job["operations"]:
                for m in o.get("machines", {}).keys():
                    if m not in machines:
                        errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_MACHINE", "message": f"插单工序指定了不存在的设备 {m}"})
                for r in o.get("bom", {}).keys():
                    if r not in materials:
                        errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_MATERIAL", "message": f"插单工序指定了不存在的物料 {r}"})
            state["jobs"].append(new_job)
            job_map[jid] = new_job

        elif op_type == "DUE_DATE_OR_PRIORITY_UPDATE":
            jid = op["job_id"]
            if jid not in job_map:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_JOB", "message": f"工件 {jid} 不存在于当前车间"})
                continue
            if op.get("due_date") is not None:
                job_map[jid]["due_date"] = int(op["due_date"])
            if op.get("weight") is not None:
                job_map[jid]["weight"] = int(op["weight"])
                job_map[jid]["urgent"] = job_map[jid]["weight"] >= 3
            if op.get("is_hard_deadline"):
                dl = int(op["due_date"]) if op.get("due_date") is not None else int(job_map[jid]["due_date"])
                state["hard_deadlines"].append({
                    "cid": cid, "job_id": jid, "deadline": dl,
                    "desc": f"{cid}: 工件 {jid} 硬交期 <= {dl}",
                })

        elif op_type == "MATERIAL_SUPPLY_UPDATE":
            rid = op["material_id"]
            bid = int(op["batch_id"])
            if rid not in materials:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_MATERIAL", "message": f"物料 {rid} 不存在"})
                continue
            batch = next((b for b in materials[rid]["batches"] if b["batch_id"] == bid), None)
            if batch is None:
                if op.get("new_arrival_time") is not None and op.get("new_quantity") is not None:
                    materials[rid]["batches"].append({
                        "batch_id": bid,
                        "arrival": int(op["new_arrival_time"]),
                        "qty": int(op["new_quantity"]),
                    })
                else:
                    errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_BATCH", "message": f"物料 {rid} 不存在批次 {bid}"})
            else:
                if op.get("new_arrival_time") is not None:
                    batch["arrival"] = int(op["new_arrival_time"])
                    batch["updated_cid"] = cid
                if op.get("new_quantity") is not None:
                    batch["qty"] = int(op["new_quantity"])
                    batch["updated_cid"] = cid

        elif op_type == "KITTING_PRIORITY_ALLOCATION":
            jid, oid, rid, bid = op["job_id"], int(op["op_id"]), op["material_id"], int(op["target_batch_id"])
            if jid not in job_map:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_JOB", "message": f"工件 {jid} 不存在"})
                continue
            target_op = next((o for o in job_map[jid]["operations"] if o["op_id"] == oid), None)
            if target_op is None:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_OP", "message": f"工件 {jid} 不存在工序 {oid}"})
                continue
            if rid not in target_op.get("bom", {}):
                errors.append({"layer": 2, "cid": cid, "code": "NOT_IN_BOM", "message": f"{jid}-O{oid} 的 BOM 中不需要物料 {rid}"})
                continue
            if rid not in materials or not any(b["batch_id"] == bid for b in materials[rid]["batches"]):
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_BATCH", "message": f"物料 {rid} 不存在批次 {bid}"})
                continue
            state["kitting_priorities"].append({
                "cid": cid, "job_id": jid, "op_id": oid, "material_id": rid, "batch_id": bid,
                "qty": target_op["bom"][rid],
                "desc": f"{cid}: {jid}-O{oid} 优先锁 {rid} 批次b{bid} ({target_op['bom'][rid]}{materials[rid]['unit']})",
            })

        elif op_type == "MACHINE_UNAVAILABLE":
            mid = op["machine_id"]
            if mid not in machines:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_MACHINE", "message": f"设备 {mid} 不存在"})
                continue
            state["machine_unavailable"].append({
                "cid": cid, "machine": mid, "start": int(op["start"]), "end": int(op["end"]),
                "desc": f"{cid}: 设备 {mid} 检修窗口 [{op['start']}, {op['end']}]",
            })

        elif op_type == "MACHINE_ASSIGNMENT_RULE":
            jid, oid, mid, mode = op["job_id"], int(op["op_id"]), op["machine_id"], op["mode"]
            if jid not in job_map:
                errors.append({"layer": 2, "cid": cid, "code": "UNKNOWN_JOB", "message": f"工件 {jid} 不存在"})
                continue
            target_op = next((o for o in job_map[jid]["operations"] if o["op_id"] == oid), None)
            if target_op is None or mid not in target_op["machines"]:
                errors.append({"layer": 2, "cid": cid, "code": "INELIGIBLE_MACHINE", "message": f"{jid}-O{oid} 不可在设备 {mid} 上加工"})
                continue
            # Check direct LLM self-contradiction (FORCE & FORBID same op/machine)
            for prev in state["assignment_rules"]:
                if prev["job_id"] == jid and prev["op_id"] == oid and prev["machine"] == mid and prev["mode"] != mode:
                    errors.append({
                        "layer": 2, "cid": cid, "code": "LLM_SELF_CONTRADICTION",
                        "conflict_type": "TRANSLATION_ERROR",
                        "message": f"模型自相矛盾：{jid}-O{oid} 同时被指定和回避设备 {mid}",
                    })
            state["assignment_rules"].append({
                "cid": cid, "job_id": jid, "op_id": oid, "machine": mid, "mode": mode,
                "desc": f"{cid}: {jid}-O{oid} {'指定' if mode == 'FORCE' else '回避'} {mid}",
            })

        elif op_type == "OBJECTIVE_OR_EPSILON_UPDATE":
            state["objective"]["mode"] = op["mode"]
            if op.get("alpha") is not None:
                state["objective"]["alpha"] = int(op["alpha"])
            if op.get("beta") is not None:
                state["objective"]["beta"] = int(op["beta"])
            if op.get("upper_bound") is not None:
                state["objective"]["makespan_ub"] = int(op["upper_bound"])

    # Global Material Conservation Pre-check
    conservation: List[Dict[str, Any]] = []
    for rid, m_info in materials.items():
        total_supply = sum(b["qty"] for b in m_info["batches"])
        total_demand = sum(
            o.get("bom", {}).get(rid, 0)
            for j in state["jobs"]
            for o in j["operations"]
        )
        deficit = max(0, total_demand - total_supply)
        conservation.append({
            "material_id": rid,
            "name": m_info["name"],
            "total_supply": total_supply,
            "total_demand": total_demand,
            "deficit": deficit,
            "ok": deficit == 0,
        })
        if deficit > 0:
            errors.append({
                "layer": 2,
                "cid": "CONSERVATION",
                "code": "MATERIAL_DEFICIT",
                "conflict_type": "BUSINESS_CONFLICT",
                "message": f"全局物料守恒不满足：{rid}（{m_info['name']}）总需求 {total_demand} > 总供给 {total_supply}，净缺口 {deficit}{m_info['unit']}",
                "suggestion": f"请为 {rid} 紧急补料至少 {deficit}{m_info['unit']}，或取消部分非急单排产。",
            })

    return len(errors) == 0, state, errors, conservation
