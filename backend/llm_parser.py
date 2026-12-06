# -*- coding: utf-8 -*-
"""
Chapter 4: Natural-language demand -> 7-operation structured JSON parser,
multi-round self-correction repair engine (LLM API + offline rule repair),
and human-readable schedule/conflict explainer.
"""
from copy import deepcopy
import json
import os
import re
import ssl
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import certifi
except ImportError:
    certifi = None


RETRYABLE_L2_CODES = {
    "UNKNOWN_JOB",
    "UNKNOWN_OP",
    "UNKNOWN_MACHINE",
    "INELIGIBLE_MACHINE",
    "NOT_IN_BOM",
    "LLM_SELF_CONTRADICTION",
    "UNKNOWN_MATERIAL",
    "UNKNOWN_BATCH",
}


SYSTEM_PROMPT = """你是一名柔性作业车间调度与物料齐套建模助手。请将调度员的自然语言需求严格转换为符合以下 JSON Schema 的对象，不要输出任何额外解释或 Markdown 围栏：
{
  "request_id": "REQ-xxx",
  "intent_summary": "一句话总结意图",
  "clarification_needed": [],
  "operations": [
    // 每个元素包含 "cid": "C1", "op_type": 7类之一:
    // 1. RUSH_ORDER_INSERT: {cid, op_type, job_id, name, due_date, weight, operations:[{op_id, name, machines:{M1:5,...}, bom:{R1:2,...}}]}
    // 2. DUE_DATE_OR_PRIORITY_UPDATE: {cid, op_type, job_id, due_date, weight, is_hard_deadline}
    // 3. MATERIAL_SUPPLY_UPDATE: {cid, op_type, material_id, batch_id, new_arrival_time, new_quantity}
    // 4. KITTING_PRIORITY_ALLOCATION: {cid, op_type, job_id, op_id, material_id, target_batch_id, mode:"RESERVE_FULL"}
    // 5. MACHINE_UNAVAILABLE: {cid, op_type, machine_id, start, end}
    // 6. MACHINE_ASSIGNMENT_RULE: {cid, op_type, job_id, op_id, machine_id, mode:"FORCE"|"FORBID"}
    // 7. OBJECTIVE_OR_EPSILON_UPDATE: {cid, op_type, mode:"WEIGHTED_SUM"|"EPSILON_CONSTRAINT", alpha, beta, upper_bound}
  ]
}
若需求含糊缺少关键编号，请把澄清问题写入 clarification_needed 数组。"""


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    if os.path.exists("/etc/ssl/cert.pem"):
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


def _ensure_unique_cids(
    payload: Dict[str, Any], cid_start: int = 1, existing_cids: Optional[Set[str]] = None
) -> Dict[str, Any]:
    used = set(existing_cids or set())
    idx = max(1, cid_start)
    for op in payload.get("operations", []):
        if not isinstance(op, dict):
            continue
        cid = op.get("cid")
        if not cid or cid in used:
            while f"C{idx}" in used:
                idx += 1
            cid = f"C{idx}"
            op["cid"] = cid
            idx += 1
        used.add(cid)
    return payload


def _build_context_brief(state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "jobs": [
            {
                "job_id": j["job_id"],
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
            r: [
                {"batch_id": b["batch_id"], "arrival": b["arrival"], "qty": b["qty"]}
                for b in m["batches"]
            ]
            for r, m in state["materials"].items()
        },
    }


def _post_chat(
    messages: List[Dict[str, str]], llm_cfg: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    api_key = (
        llm_cfg.get("api_key")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        return None, None

    base_url = (
        llm_cfg.get("base_url")
        or os.environ.get("LLM_BASE_URL")
        or "https://api.deepseek.com/v1"
    ).rstrip("/")
    model = (llm_cfg.get("model") or os.environ.get("LLM_MODEL") or "deepseek-chat").strip()

    body = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "messages": messages,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        ctx = _build_ssl_context()
        with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        return json.loads(content), None
    except Exception as e:
        return None, f"LLM API 调用失败，已自动回退离线解析器（{e}）"


def _call_llm_api(
    text: str, state: Dict[str, Any], llm_cfg: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    context_brief = _build_context_brief(state)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"当前车间状态摘要：{json.dumps(context_brief, ensure_ascii=False)}\n\n调度员需求：{text}",
        },
    ]
    return _post_chat(messages, llm_cfg)


def _parse_offline_rules(
    text: str,
    state: Dict[str, Any],
    req_counter: int,
    cid_start: int = 1,
    existing_cids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Deterministic Chinese NL -> 7-op JSON parser for offline demo & testing."""
    ops: List[Dict[str, Any]] = []
    clarifications: List[str] = []
    used_cids = set(existing_cids or set())
    cid_idx = max(1, cid_start)

    def next_cid() -> str:
        nonlocal cid_idx
        while f"C{cid_idx}" in used_cids:
            cid_idx += 1
        c = f"C{cid_idx}"
        used_cids.add(c)
        cid_idx += 1
        return c

    clauses = [c.strip() for c in re.split(r"[，,。；;！!\n]+", text) if c.strip()]

    # 1. Machine unavailability: "设备 M3 在 12 到 22 期间故障检修"
    for m in re.finditer(r"(M\d+)[^\d]{0,12}(\d+)\s*(?:到|至|-|~|—)\s*(\d+)[^\n，,。；;]*(?:故障|检修|维护|停机|不可用)", text, re.I):
        ops.append({
            "cid": next_cid(),
            "op_type": "MACHINE_UNAVAILABLE",
            "machine_id": m.group(1).upper(),
            "start": int(m.group(2)),
            "end": int(m.group(3)),
        })

    # 2. Material supply update (delay arrival / cut or replenish quantity)
    last_mat = None
    for cl in clauses:
        mat_m = re.search(r"(R\d+)", cl, re.I)
        if mat_m:
            last_mat = mat_m.group(1).upper()
        if any(k in cl for k in ("延误", "晚到", "推迟", "到货", "削减", "减量", "减少", "供应量", "补料", "恢复", "调为", "改为")):
            rid = mat_m.group(1).upper() if mat_m else last_mat
            bid_m = re.search(r"(?:第|批次|b)\s*(\d+)", cl, re.I)
            if not rid or not bid_m:
                if "料" in cl:
                    clarifications.append(f"子句「{cl}」未明确物料编号（如 R1–R4）或批次号（如 第1批）")
                continue
            bid = int(bid_m.group(1))
            new_arr = None
            new_qty = None
            if any(k in cl for k in ("延误", "晚到", "推迟", "到货")):
                arr_m = re.search(r"(?:延误|晚到|推迟|到货)[^0-9]{0,8}(?:到|至|为|改到)?\s*(?:时刻)?\s*(\d+)", cl)
                if arr_m:
                    new_arr = int(arr_m.group(1))
            if any(k in cl for k in ("削减", "减量", "减少", "供应量", "数量", "补料", "恢复", "增加")):
                qty_m = re.search(r"(?:削减到|减到|降到|补料到|补到|增加到|恢复到|供应量(?:改为|调为|为|到)?|数量(?:改为|调为|为|到)?|改为|调为|到|为)\s*(\d+)", cl)
                if qty_m:
                    new_qty = int(qty_m.group(1))
            if new_arr is not None or new_qty is not None:
                ops.append({
                    "cid": next_cid(),
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": rid,
                    "batch_id": bid,
                    "new_arrival_time": new_arr,
                    "new_quantity": new_qty,
                })

    # 3. Kitting priority allocation: "J5 工序2 优先使用/锁 R2 现货批次0"
    for m in re.finditer(r"(J\d+)\s*(?:工序|O)\s*(\d+)[^，,。；;]{0,12}(?:优先|锁|保留|占用)[^，,。；;]{0,8}(R\d+)[^，,。；;]{0,10}(?:批次|b)\s*(\d+)", text, re.I):
        ops.append({
            "cid": next_cid(),
            "op_type": "KITTING_PRIORITY_ALLOCATION",
            "job_id": m.group(1).upper(),
            "op_id": int(m.group(2)),
            "material_id": m.group(3).upper(),
            "target_batch_id": int(m.group(4)),
            "mode": "RESERVE_FULL",
        })

    # 4. Rush order insert: "插入急单 J7 ..."
    if any(k in text for k in ("插单", "插入急单", "新增急单", "新增订单")):
        jm = re.search(r"(?:插单|急单|订单)\s*(J\d+)", text, re.I)
        jid = jm.group(1).upper() if jm else f"J{len(state['jobs']) + 1}"
        due_m = re.search(r"交期[^\d]{0,6}(\d+)", text)
        wt_m = re.search(r"权重[^\d]{0,6}(\d+)", text)
        bom = {}
        for bm in re.finditer(r"(R\d+)\s*(\d+)\s*(?:件|套|个)?", text, re.I):
            bom[bm.group(1).upper()] = int(bm.group(2))
        if not bom:
            bom = {"R1": 2, "R3": 2}
        ops.append({
            "cid": next_cid(),
            "op_type": "RUSH_ORDER_INSERT",
            "job_id": jid,
            "name": f"紧急插单-{jid}",
            "due_date": int(due_m.group(1)) if due_m else 32,
            "weight": int(wt_m.group(1)) if wt_m else 3,
            "operations": [
                {"op_id": 1, "name": "急单粗加工", "machines": {"M1": 5, "M2": 6}, "bom": bom},
                {"op_id": 2, "name": "急单精装", "machines": {"M4": 5, "M5": 5}, "bom": {}},
            ],
        })

    # 5. Due date / priority / hard deadline update (skip newly inserted job)
    inserted_jids = {o["job_id"] for o in ops if o["op_type"] == "RUSH_ORDER_INSERT"}
    for cl in clauses:
        if any(k in cl for k in ("插单", "插入急单", "新增急单")):
            continue
        jm = re.search(r"(J\d+)", cl, re.I)
        if jm and any(k in cl for k in ("交期", "硬交期", "权重", "必须", "按期", "前完工")):
            jid = jm.group(1).upper()
            if jid in inserted_jids:
                continue
            due_m = re.search(r"(?:交期(?:提前|改|调)?(?:到|至|为)?|在)\s*(\d+)", cl)
            wt_m = re.search(r"权重(?:提高|改|调)?(?:到|至|为)?\s*(\d+)", cl)
            is_hard = any(k in cl for k in ("硬交期", "必须", "不得晚于", "强制按期"))
            if due_m or wt_m or is_hard:
                ops.append({
                    "cid": next_cid(),
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": int(due_m.group(1)) if due_m else None,
                    "weight": int(wt_m.group(1)) if wt_m else None,
                    "is_hard_deadline": is_hard,
                })

    # 6. Machine assignment rule: "J1 工序2 指定/回避 M3"
    for m in re.finditer(r"(J\d+)\s*(?:工序|O)\s*(\d+)[^，,。；;]{0,6}(指定|固定|必须用|回避|禁用|不用)\s*(M\d+)", text, re.I):
        mode = "FORCE" if m.group(3) in ("指定", "固定", "必须用") else "FORBID"
        ops.append({
            "cid": next_cid(),
            "op_type": "MACHINE_ASSIGNMENT_RULE",
            "job_id": m.group(1).upper(),
            "op_id": int(m.group(2)),
            "machine_id": m.group(4).upper(),
            "mode": mode,
        })

    # 7. Objective or epsilon constraint
    eps_m = re.search(r"(?:完工时间|Cmax)[^，,。；;\d]{0,12}(?:上限|不超过|放宽(?:上限)?(?:设为|到|至)?|<=)\s*(\d+)", text, re.I)
    if eps_m:
        ops.append({
            "cid": next_cid(),
            "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
            "mode": "EPSILON_CONSTRAINT",
            "upper_bound": int(eps_m.group(1)),
            "primary_minimize": "weighted_tardiness",
        })

    if not ops and not clarifications:
        clarifications.append("未能识别具体约束目标，请指明工件（如 J1–J6）、物料批次（如 R2 第1批）或设备（如 M1–M5）及数值。")

    return {
        "request_id": f"REQ-{req_counter:03d}",
        "intent_summary": text[:64] + ("..." if len(text) > 64 else ""),
        "clarification_needed": clarifications,
        "operations": ops,
    }


def parse_natural_language(
    text: str,
    state: Dict[str, Any],
    req_counter: int,
    llm_cfg: Optional[Dict[str, Any]] = None,
    cid_start: int = 1,
    existing_cids: Optional[Set[str]] = None,
    allow_llm_api: bool = True,
) -> Tuple[Dict[str, Any], str, Optional[str]]:
    llm_cfg = llm_cfg or {}
    if allow_llm_api:
        parsed, warn = _call_llm_api(text, state, llm_cfg)
        if parsed is not None:
            _ensure_unique_cids(parsed, cid_start=cid_start, existing_cids=existing_cids)
            return parsed, "llm_api", None
    else:
        warn = None

    parsed_offline = _parse_offline_rules(
        text, state, req_counter, cid_start=cid_start, existing_cids=existing_cids
    )
    mode_tag = "direct_rule_baseline" if not allow_llm_api else "offline_rule_parser"
    return parsed_offline, mode_tag, warn


def repair_payload_offline(
    payload: Dict[str, Any],
    errors: List[Dict[str, Any]],
    state: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Deterministic translation/schema error repair for Layer 1 & Layer 2 translation errors.
    Never alters business deficit / Layer 3 infeasible requirements.
    """
    repaired = deepcopy(payload) if isinstance(payload, dict) else {"operations": [], "clarification_needed": []}
    if not isinstance(repaired.get("operations"), list):
        repaired["operations"] = []
    if not isinstance(repaired.get("clarification_needed"), list):
        repaired["clarification_needed"] = []

    ops: List[Dict[str, Any]] = repaired["operations"]
    job_map = {j["job_id"]: j for j in state.get("jobs", [])}
    op_by_cid: Dict[str, int] = {}
    for idx, op in enumerate(ops):
        if isinstance(op, dict):
            cid = op.get("cid") or f"C{idx + 1}"
            op_by_cid[cid] = idx

    to_delete: Set[int] = set()
    fixes: List[str] = []

    def _try_int_fields(target_op: Dict[str, Any], keys: Tuple[str, ...]) -> bool:
        changed = False
        for k in keys:
            v = target_op.get(k)
            if isinstance(v, str) and v.strip().isdigit():
                target_op[k] = int(v.strip())
                changed = True
        return changed

    for err in errors:
        cid = err.get("cid", "-")
        code = err.get("code", "")
        if cid == "CONSERVATION" or code == "MATERIAL_DEFICIT":
            continue

        idx = op_by_cid.get(cid)
        if idx is None or idx in to_delete:
            continue
        op = ops[idx]
        if not isinstance(op, dict):
            to_delete.add(idx)
            fixes.append(f"{cid}: 移除非对象操作项")
            continue

        if code == "INVALID_INT":
            fixed_int = _try_int_fields(
                op,
                ("due_date", "weight", "batch_id", "new_arrival_time", "new_quantity",
                 "op_id", "target_batch_id", "start", "end", "alpha", "beta", "upper_bound"),
            )
            if op.get("op_type") == "RUSH_ORDER_INSERT" and isinstance(op.get("operations"), list):
                for sub_op in op["operations"]:
                    if isinstance(sub_op, dict):
                        if _try_int_fields(sub_op, ("op_id",)):
                            fixed_int = True
                        for sub_dict_key in ("machines", "bom"):
                            sd = sub_op.get(sub_dict_key)
                            if isinstance(sd, dict):
                                for dk, dv in list(sd.items()):
                                    if isinstance(dv, str) and dv.strip().isdigit():
                                        sd[dk] = int(dv.strip())
                                        fixed_int = True
            if fixed_int:
                fixes.append(f"{cid}: 将数字字符串字段规范化为非负整数")
            else:
                to_delete.add(idx)
                repaired["clarification_needed"].append(f"{cid} 存在无法自动修复的整数值域错误，已移除")
                fixes.append(f"{cid}: 整数值域无法自动修复，已移除该操作")

        elif code == "INVALID_WINDOW":
            st, en = op.get("start"), op.get("end")
            if isinstance(st, int) and not isinstance(st, bool) and isinstance(en, int) and not isinstance(en, bool) and st > en >= 0:
                op["start"], op["end"] = en, st
                fixes.append(f"{cid}: 对调倒置检修窗口 [{st}, {en}] → [{en}, {st}]")
            else:
                to_delete.add(idx)
                repaired["clarification_needed"].append(f"{cid} 检修窗口不合法，已移除")
                fixes.append(f"{cid}: 检修窗口不合法，已移除")

        elif code in ("UNKNOWN_OP_TYPE", "MISSING_FIELD", "INVALID_OP", "INVALID_BOOL", "INVALID_ENUM", "INVALID_BOM"):
            to_delete.add(idx)
            repaired["clarification_needed"].append(f"{cid} ({code}) 字段缺失或枚举不合法，已移除")
            fixes.append(f"{cid}: 移除 Schema 错误项 ({code})")

        elif code in ("NOT_IN_BOM", "UNKNOWN_OP") and op.get("op_type") == "KITTING_PRIORITY_ALLOCATION":
            jid = op.get("job_id")
            rid = op.get("material_id")
            old_oid = op.get("op_id")
            job = job_map.get(jid)
            matched = None
            if job:
                for cand in sorted(job["operations"], key=lambda o: o["op_id"]):
                    if cand.get("bom", {}).get(rid, 0) > 0:
                        matched = cand
                        break
            if matched is not None:
                op["op_id"] = matched["op_id"]
                need_q = matched["bom"][rid]
                fixes.append(
                    f"{cid}: {jid}-O{old_oid} → {jid}-O{matched['op_id']}"
                    f"（{jid}-O{old_oid} BOM 不含 {rid}，{jid}-O{matched['op_id']} 需 {rid}×{need_q}）"
                )
            else:
                to_delete.add(idx)
                repaired["clarification_needed"].append(f"{cid}: 工件 {jid} 无需要物料 {rid} 的工序")
                fixes.append(f"{cid}: 工件 {jid} 找不到消耗 {rid} 的工序，已移除")

        elif code in ("INELIGIBLE_MACHINE", "UNKNOWN_OP") and op.get("op_type") == "MACHINE_ASSIGNMENT_RULE":
            jid = op.get("job_id")
            mid = op.get("machine_id")
            old_oid = op.get("op_id")
            job = job_map.get(jid)
            matched = None
            if job:
                for cand in sorted(job["operations"], key=lambda o: o["op_id"]):
                    if mid in cand.get("machines", {}):
                        matched = cand
                        break
            if matched is not None:
                op["op_id"] = matched["op_id"]
                fixes.append(f"{cid}: {jid}-O{old_oid} → {jid}-O{matched['op_id']}（改派至支持设备 {mid} 的工序）")
            else:
                to_delete.add(idx)
                repaired["clarification_needed"].append(f"{cid}: 工件 {jid} 无可在 {mid} 加工的工序")
                fixes.append(f"{cid}: 工件 {jid} 无匹配设备 {mid} 的工序，已移除")

        elif code == "LLM_SELF_CONTRADICTION":
            to_delete.add(idx)
            fixes.append(f"{cid}: 移除与前序规则自相矛盾的设备指派约束")

        elif code in ("UNKNOWN_JOB", "UNKNOWN_MACHINE", "UNKNOWN_MATERIAL", "UNKNOWN_BATCH", "DUPLICATE_JOB"):
            to_delete.add(idx)
            repaired["clarification_needed"].append(f"{cid}: {err.get('message', code)}")
            fixes.append(f"{cid}: 移除无效实体引用 ({code})")

    if to_delete:
        repaired["operations"] = [op for i, op in enumerate(ops) if i not in to_delete]

    return repaired, fixes


def repair_payload_with_llm(
    text: str,
    prev_payload: Dict[str, Any],
    errors: List[Dict[str, Any]],
    state: Dict[str, Any],
    llm_cfg: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    context_brief = _build_context_brief(state)
    user_prompt = (
        f"当前车间状态摘要：{json.dumps(context_brief, ensure_ascii=False)}\n\n"
        f"调度员原始需求：{text}\n\n"
        f"上一轮生成的结构化 JSON：{json.dumps(prev_payload, ensure_ascii=False)}\n\n"
        f"校验报错列表：{json.dumps(errors, ensure_ascii=False)}\n\n"
        "请只修正报错涉及的字段，严禁改动交期、数量、时间窗等业务意图，输出完整 JSON（不要包含 Markdown 围栏）。"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return _post_chat(messages, llm_cfg)


def repair_payload(
    text: str,
    prev_payload: Dict[str, Any],
    errors: List[Dict[str, Any]],
    state: Dict[str, Any],
    llm_cfg: Optional[Dict[str, Any]] = None,
    allow_llm_api: bool = True,
) -> Tuple[Dict[str, Any], str, List[str]]:
    llm_cfg = llm_cfg or {}
    if allow_llm_api:
        llm_repaired, _ = repair_payload_with_llm(text, prev_payload, errors, state, llm_cfg)
        if isinstance(llm_repaired, dict) and isinstance(llm_repaired.get("operations"), list):
            return llm_repaired, "llm_api", ["LLM 根据校验报错重新输出修正后的结构化 JSON"]

    repaired_offline, fixes = repair_payload_offline(prev_payload, errors, state)
    return repaired_offline, "offline_rule_repair", fixes


def build_explanation(
    baseline_sol: Optional[Dict[str, Any]],
    new_sol: Dict[str, Any],
    parsed_json: Dict[str, Any],
    layer2_errors: List[Dict[str, Any]],
    layer1_errors: Optional[List[Dict[str, Any]]] = None,
    collab_mode: str = "human_in_loop",
    state: Optional[Dict[str, Any]] = None,
    retry_trace: Optional[List[Dict[str, Any]]] = None,
) -> str:
    if layer1_errors:
        lines = ["【第 1 层 Schema 校验拦截】结构化 JSON 字段或值域不合法，未进入建模："]
        for e in layer1_errors:
            lines.append(f"- [{e.get('cid', '-')}] {e['message']}")
        return "\n".join(lines)

    if parsed_json.get("clarification_needed") and not parsed_json.get("operations"):
        return "需要您进一步澄清需求：" + "；".join(parsed_json["clarification_needed"])

    if layer2_errors:
        lines = ["【第 2 层校验拦截】检测到前置实体冲突或全局物料守恒缺口，已阻断无解求解："]
        for e in layer2_errors:
            lines.append(f"- {e['message']}")
            if e.get("suggestion"):
                lines.append(f"  建议：{e['suggestion']}")
        return "\n".join(lines)

    if new_sol["status"] == "UNVERIFIED_HEURISTIC" or collab_mode == "pure_llm":
        audit = new_sol.get("audit") or {}
        v_cnt = audit.get("violation_count", 0)
        violations = audit.get("violations", [])
        top_v = "；".join(v["message"] for v in violations[:3])
        extra = f"（另有 {v_cnt - 3} 项违规）" if v_cnt > 3 else ""
        return (
            f"【纯大模型对照模拟 · 未校验启发式排程】输出 Cmax = {new_sol.get('makespan')}，加权总拖期 = {new_sol.get('weighted_tardiness')}。"
            f"经数学约束审计器复核，共发现 {v_cnt} 项物理/齐套违规"
            + (f"：{top_v}{extra}。" if v_cnt > 0 else "。")
            + "建议切换回「人机协同」模式启用三层校验与 CP-SAT 精确排程。"
        )

    if new_sol["status"] == "INFEASIBLE":
        core_str = "、".join(f"[{c['cid']}] {c['desc']}" for c in new_sol.get("conflict_core", [])) or "动态约束组合冲突"
        delayed_notes = []
        if state:
            for rid, m_info in state.get("materials", {}).items():
                for b in m_info.get("batches", []):
                    if b.get("updated_cid"):
                        delayed_notes.append(f"[{b['updated_cid']}] {rid}-b{b['batch_id']} 到货时刻 t={b['arrival']}")
        bg = f"\n关联物料供应变化：{'；'.join(delayed_notes)}。" if delayed_notes else ""
        return (
            f"【第 3 层冲突定位：物理无解（业务冲突）】\n"
            f"CP-SAT Assumptions 提取的最小冲突核心为：{core_str}。{bg}\n"
            f"为防止模型擅自篡改您的意图，系统已暂停排程并保留原始需求；请点击下方一键松弛按钮或调整车间沙盘后重新求解。"
        )

    cmax = new_sol["makespan"]
    wt = new_sol["weighted_tardiness"]
    delta_txt = ""
    if baseline_sol and baseline_sol.get("makespan") is not None:
        dc = cmax - baseline_sol["makespan"]
        dw = wt - baseline_sol["weighted_tardiness"]
        delta_txt = f"（较基线 ΔCmax = {'+' if dc > 0 else ''}{dc}，Δ加权总拖期 = {'+' if dw > 0 else ''}{dw}）"

    delayed_ops = [s for s in new_sol.get("schedule", []) if s["kit_ready"] > 0]
    kit_note = ""
    if delayed_ops:
        top_wait = max(delayed_ops, key=lambda x: x["kit_ready"])
        wait_gap = top_wait["start"] - top_wait["kit_ready"]
        kit_note = (
            f" 最关键齐套节点：{top_wait['job_id']}-O{top_wait['op_id']}（{top_wait['op_name']}）"
            f"受后续批次到达约束，齐套就绪 t={top_wait['kit_ready']}，实际开工 t={top_wait['start']}"
            + (f"（齐套后等待 {wait_gap}）。" if wait_gap > 0 else "（齐套即刻开工）。")
        )

    repair_note = ""
    if retry_trace and len(retry_trace) >= 2:
        repair_rounds = [
            t for t in retry_trace
            if t.get("round", 0) >= 2 and not str(t.get("status", "")).startswith(("SOLVED_", "HANDOFF_"))
        ]
        if repair_rounds:
            first_errs = retry_trace[0].get("errors", [])
            err_codes = "、".join(sorted({e.get("code", "ERR") for e in first_errs})) or "SCHEMA_OR_ENTITY"
            summaries = "；".join(r.get("fixed_summary", "") for r in repair_rounds if r.get("fixed_summary"))
            repair_note = (
                f"经 {len(repair_rounds)} 轮自动自纠错（{err_codes}→已修正）后通过三层校验。"
                + (f"（{summaries}）\n" if summaries else "\n")
            )

    mode_prefix = "纯求解器金标准" if collab_mode == "pure_solver" else "人机协同闭环"
    op_cnt = len(parsed_json.get("operations", []))
    return (
        f"{repair_note}"
        f"【{mode_prefix} · {new_sol['status']}】生效 {op_cnt} 条结构化操作，"
        f"Cmax = {cmax}，加权总拖期 = {wt}{delta_txt}，求解耗时 {new_sol['solve_time_ms']} ms。{kit_note}"
    )
