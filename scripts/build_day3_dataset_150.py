# -*- coding: utf-8 -*-
"""
Day 3 Chapter 4 Evaluation Dataset Builder:
Constructs a deterministic 150-case Chinese shop-floor NL-to-7-op-JSON gold dataset
anchored across 4 base shop instances (MK01-Kit-6x5, MK01, MK02, MK04) plus
12 hidden perturbed shop instances (3 variants per base instance) to prevent
overfitting and test solver consistency.

Outputs:
  - eval/hidden_states.json
  - eval/dataset_150_gold.jsonl
  - eval/dataset_150_summary.md
"""
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.benchmark_loader import load_benchmark_instance  # noqa: E402
from backend.models import ALLOWED_OP_TYPES, compute_conservation_summary  # noqa: E402
from backend.sample_data import get_base_instance  # noqa: E402

EVAL_DIR = PROJECT_ROOT / "eval"
ANCHOR_IDS = ["MK01-Kit-6x5", "MK01", "MK02", "MK04"]
SEED = 2026

# Safe slack-respecting epsilon upper bounds per anchor instance
SAFE_EPS_UBS: Dict[str, List[int]] = {
    "MK01-Kit-6x5": [48, 52, 56, 60],
    "MK01": [68, 72, 76, 80],
    "MK02": [52, 56, 60, 65],
    "MK04": [110, 118, 125, 132],
}


def load_anchor_states() -> Dict[str, Dict[str, Any]]:
    return {
        "MK01-Kit-6x5": get_base_instance(),
        "MK01": load_benchmark_instance("MK01"),
        "MK02": load_benchmark_instance("MK02"),
        "MK04": load_benchmark_instance("MK04"),
    }


def _active_machines(state: Dict[str, Any]) -> List[str]:
    used = {
        m
        for j in state["jobs"]
        for o in j["operations"]
        for m in o["machines"].keys()
    }
    return [m for m in state["machines"] if m in used]


def build_hidden_states(anchors: Dict[str, Dict[str, Any]], seed: int = SEED) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Create 3 deterministic hidden variants (__H1, __H2, __H3) per anchor instance."""
    rng = random.Random(seed + 101)
    states: Dict[str, Dict[str, Any]] = {}
    metadata: Dict[str, Dict[str, Any]] = {}

    for base_id, base_state in anchors.items():
        for h_idx, h_mode in enumerate(("H1", "H2", "H3"), start=1):
            hid = f"{base_id}__{h_mode}"
            st = deepcopy(base_state)
            st["name"] = f"{base_state['name']} [{h_mode}-隐藏评测实例]"
            proc_changed = 0
            arrival_changed = 0
            due_changed = 0

            if h_mode == "H1":
                # Perturb ~35% of (op, machine) processing times by +/-1 (min 1)
                for j in st["jobs"]:
                    for o in j["operations"]:
                        for m, dur in list(o["machines"].items()):
                            if rng.random() < 0.35:
                                delta = rng.choice([-1, 1])
                                o["machines"][m] = max(1, int(dur) + delta)
                                proc_changed += 1
                desc = "设备工时轻度微调 (±1, 约35%工序-机台对)"
            elif h_mode == "H2":
                # Perturb non-spot batch arrival times (+1..+3) & ~20% processing times
                for m_info in st["materials"].values():
                    batches = sorted(m_info["batches"], key=lambda b: b["batch_id"])
                    prev_arr = 0
                    for b in batches:
                        if b["batch_id"] == 0:
                            prev_arr = int(b["arrival"])
                            continue
                        new_arr = max(prev_arr + 2, int(b["arrival"]) + rng.randint(1, 3))
                        b["arrival"] = new_arr
                        prev_arr = new_arr
                        arrival_changed += 1
                for j in st["jobs"]:
                    for o in j["operations"]:
                        for m, dur in list(o["machines"].items()):
                            if rng.random() < 0.20:
                                o["machines"][m] = max(1, int(dur) + rng.choice([-1, 1]))
                                proc_changed += 1
                desc = "非现货批次到货时刻微调 (+1~+3) + 约20%工时微调 (±1)"
            else:
                # H3: Combined mild perturbation (proc +-1, arrival -1/+2, non-urgent due +-2)
                for j in st["jobs"]:
                    min_work = sum(min(o["machines"].values()) for o in j["operations"])
                    if not j["urgent"] and rng.random() < 0.50:
                        j["due_date"] = max(min_work, int(j["due_date"]) + rng.choice([-2, -1, 1, 2]))
                        due_changed += 1
                    for o in j["operations"]:
                        for m, dur in list(o["machines"].items()):
                            if rng.random() < 0.25:
                                o["machines"][m] = max(1, int(dur) + rng.choice([-1, 1]))
                                proc_changed += 1
                for m_info in st["materials"].values():
                    batches = sorted(m_info["batches"], key=lambda b: b["batch_id"])
                    prev_arr = 0
                    for b in batches:
                        if b["batch_id"] == 0:
                            prev_arr = int(b["arrival"])
                            continue
                        new_arr = max(prev_arr + 2, int(b["arrival"]) + rng.choice([-1, 1, 2]))
                        b["arrival"] = new_arr
                        prev_arr = new_arr
                        arrival_changed += 1
                desc = "工时(±1)、非现货到货(-1/+2)与常规交期(±2)综合微调"

            states[hid] = st
            metadata[hid] = {
                "base_instance_id": base_id,
                "variant": h_mode,
                "description": desc,
                "proc_changed": proc_changed,
                "arrival_changed": arrival_changed,
                "due_changed": due_changed,
            }
    return metadata, states


def _job_min_work(job: Dict[str, Any]) -> int:
    return sum(min(o["machines"].values()) for o in job["operations"])


def _safe_hard_deadline(state: Dict[str, Any], job: Dict[str, Any], base_id: str) -> int:
    """Choose a comfortably achievable hard deadline for feasible SINGLE/COMPOSITE cases."""
    c_floor = {
        "MK01-Kit-6x5": 46,
        "MK01": 62,
        "MK02": 50,
        "MK04": 102,
    }[base_id]
    min_w = _job_min_work(job)
    return max(int(job["due_date"]) + 12, min_w + 20, c_floor)


def _find_kitting_ops(state: Dict[str, Any], prefer_shared: Optional[bool] = None) -> List[Tuple[str, int, str, int]]:
    """Return list of (job_id, op_id, material_id, qty) sorted deterministically."""
    res: List[Tuple[str, int, str, int]] = []
    for j in state["jobs"]:
        for o in j["operations"]:
            for rid, q in o.get("bom", {}).items():
                if q <= 0:
                    continue
                is_sh = bool(state["materials"][rid].get("shared", False))
                if prefer_shared is not None and is_sh != prefer_shared:
                    continue
                res.append((j["job_id"], int(o["op_id"]), rid, int(q)))
    return res


def _find_multi_machine_ops(state: Dict[str, Any]) -> List[Tuple[str, int, List[str]]]:
    res = []
    for j in state["jobs"]:
        for o in j["operations"]:
            ms = list(o["machines"].keys())
            if len(ms) >= 2:
                res.append((j["job_id"], int(o["op_id"]), ms))
    return res


def _material_slack(state: Dict[str, Any], rid: str) -> int:
    supply = sum(int(b["qty"]) for b in state["materials"][rid]["batches"])
    demand = sum(int(o.get("bom", {}).get(rid, 0)) for j in state["jobs"] for o in j["operations"])
    return supply - demand


def _make_gold(
    ops: List[Dict[str, Any]],
    clarification_needed: bool = False,
    clarification_questions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "clarification_needed": clarification_needed,
        "clarification_questions": list(clarification_questions or []),
        "operations": ops,
    }


def _make_rush_insert_op(
    cid: str,
    state: Dict[str, Any],
    base_id: str,
    rng: random.Random,
    new_jid: str,
    due_date: int,
    weight: int,
    bom_op1: Dict[str, int],
) -> Tuple[Dict[str, Any], str]:
    """Construct a valid 2-op RUSH_ORDER_INSERT operation and natural Chinese spec text."""
    act_m = _active_machines(state)
    m1_a, m1_b = act_m[0], act_m[1]
    m2_a, m2_b = act_m[min(2, len(act_m) - 1)], act_m[min(3, len(act_m) - 1)]
    if m2_a == m2_b and len(act_m) >= 2:
        m2_b = act_m[0]

    d1a, d1b = rng.randint(3, 6), rng.randint(4, 7)
    d2a, d2b = rng.randint(3, 6), rng.randint(4, 7)

    op_dict = {
        "cid": cid,
        "op_type": "RUSH_ORDER_INSERT",
        "job_id": new_jid,
        "name": f"紧急插单-{new_jid}",
        "due_date": due_date,
        "weight": weight,
        "operations": [
            {
                "op_id": 1,
                "name": "急单首序加工",
                "machines": {m1_a: d1a, m1_b: d1b} if m1_a != m1_b else {m1_a: d1a},
                "bom": dict(bom_op1),
            },
            {
                "op_id": 2,
                "name": "急单精装交付",
                "machines": {m2_a: d2a, m2_b: d2b} if m2_a != m2_b else {m2_a: d2a},
                "bom": {},
            },
        ],
    }

    bom_parts = [f"{rid} {q}{state['materials'][rid]['unit']}" for rid, q in bom_op1.items()]
    bom_txt = "、".join(bom_parts)
    m1_txt = f"{m1_a}需{d1a}、{m1_b}需{d1b}" if m1_a != m1_b else f"{m1_a}需{d1a}"
    m2_txt = f"{m2_a}需{d2a}、{m2_b}需{d2b}" if m2_a != m2_b else f"{m2_a}需{d2a}"
    desc = (
        f"新增紧急插单 {new_jid}，交期 {due_date}、权重 {weight}；"
        f"工序1（{m1_txt}）需领料 {bom_txt}，工序2（{m2_txt}）无新增耗料"
    )
    return op_dict, desc


def build_all_cases(anchors: Dict[str, Dict[str, Any]], seed: int = SEED) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []
    hidden_cycle = {aid: 0 for aid in ANCHOR_IDS}

    def next_hidden(base_id: str) -> str:
        idx = hidden_cycle[base_id] % 3 + 1
        hidden_cycle[base_id] += 1
        return f"{base_id}__H{idx}"

    def add_case(
        case_num: int,
        category: str,
        subtype: str,
        base_id: str,
        utterance: str,
        gold_json: Dict[str, Any],
        expected_l1_pass: bool,
        expected_l2_pass: bool,
        expected_l3_status: str,
        is_kitting_related: bool,
        with_hidden: bool = True,
    ) -> None:
        cases.append({
            "case_id": f"CASE_{case_num:03d}",
            "category": category,
            "subtype": subtype,
            "base_instance_id": base_id,
            "hidden_instance_id": next_hidden(base_id) if with_hidden else None,
            "user_utterance": utterance,
            "gold_json": gold_json,
            "expected_l1_pass": expected_l1_pass,
            "expected_l2_pass": expected_l2_pass,
            "expected_l3_status": expected_l3_status,
            "is_kitting_related": is_kitting_related,
        })

    # =========================================================================
    # CATEGORY A: SINGLE (CASE_001 - CASE_060) — 60 cases across 7 op types
    # Balanced across 4 anchors (15 each)
    # Counts per op type: 9, 9, 9, 9, 8, 8, 8 -> sum = 60
    # =========================================================================
    single_plan: List[str] = (
        ["DUE_DATE_OR_PRIORITY_UPDATE"] * 9
        + ["MATERIAL_SUPPLY_UPDATE"] * 9
        + ["KITTING_PRIORITY_ALLOCATION"] * 9
        + ["MACHINE_UNAVAILABLE"] * 9
        + ["MACHINE_ASSIGNMENT_RULE"] * 8
        + ["OBJECTIVE_OR_EPSILON_UPDATE"] * 8
        + ["RUSH_ORDER_INSERT"] * 8
    )
    assert len(single_plan) == 60

    # Distribute 4 anchors evenly (15 per anchor) across the 60 SINGLE cases
    single_anchors = [ANCHOR_IDS[i % 4] for i in range(60)]

    due_templates = [
        "把客户急单 {jid} 的交期往前挪到 {due}，另外把它的优先级权重调高到 {wt}。",
        "销售来催单了，{jid} 交期改成 {due}，权重提至 {wt}，软交期就行。",
        "订单 {jid} 客户要求加急，交付时间压缩到 {due}，权重设为 {wt}。",
        "将 {jid} 的权重上调为 {wt}，同时把交期调整到 {due}。",
        "{jid} 这批货必须硬交期保交付，不能晚于 {hard_due} 完工。",
        "老板点名 {jid} 设为硬交期，死线卡在 {hard_due}，权重同步拉到 {wt}。",
        "请把 {jid} 的交期放宽到 {due}，权重下调回 {wt} 给急单让路。",
        "把 {jid} 的权重设为 {wt}，按普通软交期 {due} 排程即可。",
        "车间通知 {jid} 最迟不得晚于时刻 {hard_due} 完工（硬交期约束）。",
    ]
    mat_templates_delay = [
        "采购刚发通知，物料 {rid} 第{bid}批到货晚了，推迟到时刻 {arr} 才进厂。",
        "供应商反馈 {rid} 的第{bid}批物流延误，预计到货时间改成 {arr}。",
        "{rid} 批次b{bid}运输受阻，实际齐套入库时刻要拖到 {arr}。",
    ]
    mat_templates_qty = [
        "仓库紧急调拨了一批货，物料 {rid} 第{bid}批供应量补充增加到 {qty}。",
        "今天库房盘点后确认 {rid} 第{bid}批数量调整为 {qty}，请更新齐套账面。",
        "由于外协让步接收，{rid} 第{bid}批可用数量下调为 {qty}。",
    ]
    mat_templates_both = [
        "物料 {rid} 第{bid}批不但晚到至 {arr}，到货数量也同步调整成 {qty}。",
        "供应商更新了 {rid} 批次b{bid}交付计划：时刻 {arr} 入库，实到数量 {qty}。",
        "{rid} 第{bid}批改在 {arr} 到货，并且供货总量变更到 {qty}。",
    ]
    kit_templates = [
        "请给 {jid} 工序{oid} 优先锁住物料 {rid} 第{bid}批，先紧着它用。",
        "{jid} 的第{oid}道工序急着开工，物料 {rid} 批次b{bid} 全额预留给它。",
        "车间调度指令：{jid}-O{oid} 保料锁定 {rid} 的第{bid}批库存，别被别家抢走。",
        "把 {rid} 批次b{bid} 优先配给 {jid} 工序{oid} 领用，确保按时齐套。",
        "为防断料，{jid} 工序{oid} 所需 {rid} 指定从第{bid}批现货/在途批中专款预留。",
    ]
    maint_templates = [
        "设备 {mid} 在 {st} 到 {en} 这段时间安排计划保养，期间不可用。",
        "机修组报备：{mid} 将于时刻 {st} 至 {en} 停机检修，排产请避开。",
        "{mid} 主轴精度校准，{st}–{en} 窗口内封机停工。",
        "临时故障抢修：设备 {mid} 在 {st} 到 {en} 之间无法安排任何工序。",
        "预防性点检通知，{mid} 需在时刻 {st} 到 {en} 停机维护。",
    ]
    assign_force_templates = [
        "工艺要求 {jid} 工序{oid} 必须固定在设备 {mid} 上加工，不能换机台。",
        "为了保证同轴度，{jid}-O{oid} 强制指定使用 {mid} 加工。",
        "班组长确认：{jid} 第{oid}道工序直接锁定 {mid} 机台生产。",
        "{jid} 工序{oid} 只能上 {mid}，请添加强制指派约束。",
    ]
    assign_forbid_templates = [
        "质量科要求 {jid} 工序{oid} 严禁使用设备 {mid}，请回避该机台。",
        "{jid}-O{oid} 刀具与 {mid} 夹具不匹配，工序{oid}禁用 {mid}。",
        "别把 {jid} 工序{oid} 排到 {mid} 上，该机台当前精度不达标需回避。",
        "设备工艺回避：{jid} 第{oid}序禁止分配给 {mid}。",
    ]
    obj_ws_templates = [
        "这轮排产优先压交期拖期，目标切换为加权和模式（alpha={a}, beta={b}）。",
        "管理层调整考核口径：完工期权重 alpha={a}、加权拖期权重 beta={b}，按加权和求解。",
        "请把优化目标改成加权和模式，alpha 取 {a}、beta 取 {b}。",
        "按均衡策略排产，使用加权和目标 alpha={a}、beta={b}。",
    ]
    obj_eps_templates = [
        "启用 ε-约束模式，在保证最大完工时间 Cmax 不超过 {ub} 的前提下尽量压低加权总拖期。",
        "总交期红线卡在 {ub}（Cmax 上限设为 {ub}），在此约束下优先最小化加权拖期。",
        "切换为 ε-约束优化：完工期上限放宽到 {ub}，重点压降急单拖期。",
        "把最大完工时间上限设为 {ub}，走 ε-约束模式优先保交期。",
    ]
    rush_templates = [
        "客户临时插急单，{spec}。",
        "营销部刚下达加急插单，{spec}。",
        "产线紧急追加一笔订单，{spec}。",
        "车间临时增补急单排产，{spec}。",
    ]

    type_counters: Dict[str, int] = {t: 0 for t in ALLOWED_OP_TYPES}

    for i, op_type in enumerate(single_plan):
        case_num = i + 1
        base_id = single_anchors[i]
        state = anchors[base_id]
        k_idx = type_counters[op_type]
        type_counters[op_type] += 1

        if op_type == "DUE_DATE_OR_PRIORITY_UPDATE":
            job = state["jobs"][k_idx % len(state["jobs"])]
            jid = job["job_id"]
            min_w = _job_min_work(job)
            tmpl = due_templates[k_idx % len(due_templates)]
            is_hard = k_idx in (4, 5, 8)
            if is_hard:
                hard_due = _safe_hard_deadline(state, job, base_id)
                wt = 3 if k_idx == 5 else None
                utt = tmpl.format(jid=jid, hard_due=hard_due, wt=wt)
                op = {
                    "cid": "C1",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": hard_due,
                    "weight": wt,
                    "is_hard_deadline": True,
                }
            elif k_idx == 6:
                due = max(min_w + 6, int(job["due_date"]) + 6)
                wt = 1
                utt = tmpl.format(jid=jid, due=due, wt=wt)
                op = {
                    "cid": "C1",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": due,
                    "weight": wt,
                    "is_hard_deadline": False,
                }
            else:
                due = max(min_w + 2, int(job["due_date"]) - rng.randint(2, 5))
                wt = 4 if k_idx % 2 == 0 else 3
                utt = tmpl.format(jid=jid, due=due, wt=wt)
                op = {
                    "cid": "C1",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": due,
                    "weight": wt,
                    "is_hard_deadline": False,
                }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", False)

        elif op_type == "MATERIAL_SUPPLY_UPDATE":
            mat_keys = list(state["materials"].keys())
            rid = mat_keys[k_idx % len(mat_keys)]
            m_info = state["materials"][rid]
            batches = sorted(m_info["batches"], key=lambda b: b["batch_id"])
            slack = _material_slack(state, rid)
            if k_idx % 3 == 0:
                b = batches[min(1, len(batches) - 1)]
                new_arr = int(b["arrival"]) + rng.randint(3, 6)
                new_qty = None
                utt = mat_templates_delay[(k_idx // 3) % len(mat_templates_delay)].format(
                    rid=rid, bid=b["batch_id"], arr=new_arr
                )
            elif k_idx % 3 == 1:
                b = batches[-1]
                new_arr = None
                if k_idx == 7 and slack >= 2:
                    new_qty = int(b["qty"]) - 1
                else:
                    new_qty = int(b["qty"]) + rng.randint(2, 4)
                utt = mat_templates_qty[(k_idx // 3) % len(mat_templates_qty)].format(
                    rid=rid, bid=b["batch_id"], qty=new_qty
                )
            else:
                b = batches[min(1, len(batches) - 1)]
                new_arr = int(b["arrival"]) + rng.randint(2, 5)
                new_qty = int(b["qty"]) + 2
                utt = mat_templates_both[(k_idx // 3) % len(mat_templates_both)].format(
                    rid=rid, bid=b["batch_id"], arr=new_arr, qty=new_qty
                )
            op = {
                "cid": "C1",
                "op_type": "MATERIAL_SUPPLY_UPDATE",
                "material_id": rid,
                "batch_id": int(b["batch_id"]),
                "new_arrival_time": new_arr,
                "new_quantity": new_qty,
            }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", True)

        elif op_type == "KITTING_PRIORITY_ALLOCATION":
            kit_ops = _find_kitting_ops(state)
            # Pick distinct op whose qty <= batch qty
            valid_choices = []
            for jid, oid, rid, q in kit_ops:
                for b in state["materials"][rid]["batches"]:
                    if q <= int(b["qty"]):
                        valid_choices.append((jid, oid, rid, int(b["batch_id"])))
            jid, oid, rid, bid = valid_choices[(k_idx * 3 + 1) % len(valid_choices)]
            utt = kit_templates[k_idx % len(kit_templates)].format(jid=jid, oid=oid, rid=rid, bid=bid)
            op = {
                "cid": "C1",
                "op_type": "KITTING_PRIORITY_ALLOCATION",
                "job_id": jid,
                "op_id": oid,
                "material_id": rid,
                "target_batch_id": bid,
                "mode": "RESERVE_FULL",
            }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", True)

        elif op_type == "MACHINE_UNAVAILABLE":
            act_m = _active_machines(state)
            mid = act_m[k_idx % len(act_m)]
            st_win = 6 + (k_idx % 4) * 4
            en_win = st_win + rng.randint(5, 8)
            utt = maint_templates[k_idx % len(maint_templates)].format(mid=mid, st=st_win, en=en_win)
            op = {
                "cid": "C1",
                "op_type": "MACHINE_UNAVAILABLE",
                "machine_id": mid,
                "start": st_win,
                "end": en_win,
            }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", False)

        elif op_type == "MACHINE_ASSIGNMENT_RULE":
            mm_ops = _find_multi_machine_ops(state)
            jid, oid, ms = mm_ops[(k_idx * 5 + 2) % len(mm_ops)]
            mode = "FORCE" if k_idx % 2 == 0 else "FORBID"
            mid = ms[0] if mode == "FORCE" else ms[-1]
            if mode == "FORCE":
                utt = assign_force_templates[(k_idx // 2) % len(assign_force_templates)].format(jid=jid, oid=oid, mid=mid)
            else:
                utt = assign_forbid_templates[(k_idx // 2) % len(assign_forbid_templates)].format(jid=jid, oid=oid, mid=mid)
            op = {
                "cid": "C1",
                "op_type": "MACHINE_ASSIGNMENT_RULE",
                "job_id": jid,
                "op_id": oid,
                "machine_id": mid,
                "mode": mode,
            }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", False)

        elif op_type == "OBJECTIVE_OR_EPSILON_UPDATE":
            if k_idx % 2 == 0:
                ws_pairs = [(1, 3), (2, 1), (1, 4), (3, 2)]
                a, b = ws_pairs[(k_idx // 2) % len(ws_pairs)]
                utt = obj_ws_templates[(k_idx // 2) % len(obj_ws_templates)].format(a=a, b=b)
                op = {
                    "cid": "C1",
                    "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                    "mode": "WEIGHTED_SUM",
                    "alpha": a,
                    "beta": b,
                    "upper_bound": None,
                }
            else:
                ub = SAFE_EPS_UBS[base_id][(k_idx // 2) % len(SAFE_EPS_UBS[base_id])]
                utt = obj_eps_templates[(k_idx // 2) % len(obj_eps_templates)].format(ub=ub)
                op = {
                    "cid": "C1",
                    "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                    "mode": "EPSILON_CONSTRAINT",
                    "alpha": 1,
                    "beta": 2,
                    "upper_bound": ub,
                }
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", False)

        elif op_type == "RUSH_ORDER_INSERT":
            new_jid = f"J{len(state['jobs']) + 1}"
            mat_keys = list(state["materials"].keys())
            r1 = mat_keys[k_idx % len(mat_keys)]
            r2 = mat_keys[(k_idx + 1) % len(mat_keys)]
            q1 = min(2, max(1, _material_slack(state, r1)))
            q2 = min(1, max(1, _material_slack(state, r2))) if r2 != r1 else 0
            bom = {r1: q1}
            if q2 > 0 and k_idx % 2 == 1:
                bom[r2] = q2
            due_base = {"MK01-Kit-6x5": 28, "MK01": 34, "MK02": 26, "MK04": 54}[base_id]
            due_val = due_base + (k_idx % 3) * 2
            wt_val = 3 if k_idx % 2 == 0 else 4
            op, spec = _make_rush_insert_op("C1", state, base_id, rng, new_jid, due_val, wt_val, bom)
            utt = rush_templates[k_idx % len(rush_templates)].format(spec=spec)
            add_case(case_num, "SINGLE", op_type, base_id, utt, _make_gold([op]), True, True, "OPTIMAL_OR_FEASIBLE", True)

    # =========================================================================
    # CATEGORY B: COMPOSITE (CASE_061 - CASE_120) — 60 cases (5 subtypes x 12)
    # Balanced across 4 anchors (15 each)
    # =========================================================================
    b_subtypes = [
        "B1_RUSH_AND_KITTING",
        "B2_DELAY_AND_OBJECTIVE",
        "B3_MAINT_AND_ASSIGNMENT",
        "B4_SHARED_SPOT_CONTENTION",
        "B5_CROSS_MODULE_TRIPLE",
    ]
    for b_idx in range(60):
        case_num = 61 + b_idx
        sub_idx = b_idx // 12
        local_idx = b_idx % 12
        subtype = b_subtypes[sub_idx]
        base_id = ANCHOR_IDS[b_idx % 4]
        state = anchors[base_id]
        act_m = _active_machines(state)

        if subtype == "B1_RUSH_AND_KITTING":
            # Rush order insert + kitting priority lock (on existing job or inserted job) + optional due update
            new_jid = f"J{len(state['jobs']) + 1}"
            shared_mats = [r for r, m in state["materials"].items() if m["shared"]]
            r_rush = shared_mats[local_idx % len(shared_mats)]
            q_rush = min(2, max(1, _material_slack(state, r_rush)))
            due_base = {"MK01-Kit-6x5": 30, "MK01": 36, "MK02": 28, "MK04": 56}[base_id]
            op_rush, spec = _make_rush_insert_op(
                "C1", state, base_id, rng, new_jid, due_base + (local_idx % 3) * 2, 3 + (local_idx % 2), {r_rush: q_rush}
            )
            kit_ops = _find_kitting_ops(state, prefer_shared=True)
            k_jid, k_oid, k_rid, k_q = kit_ops[(local_idx * 2) % len(kit_ops)]
            # Prefer locking existing job if local_idx even, or new rush job if odd
            if local_idx % 2 == 0:
                op_kit = {
                    "cid": "C2",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": k_jid,
                    "op_id": k_oid,
                    "material_id": k_rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                }
                kit_txt = f"同时把 {k_jid} 工序{k_oid} 所需的 {k_rid} 优先锁在现货批次0上"
            else:
                op_kit = {
                    "cid": "C2",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": new_jid,
                    "op_id": 1,
                    "material_id": r_rush,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                }
                kit_txt = f"并且为新插单 {new_jid} 工序1 优先锁定 {r_rush} 现货批次0"

            ops = [op_rush, op_kit]
            b1_openers_triple = [
                "急件协调，",
                "早班调度通知：",
                "客户刚来电催货，",
                "生管紧急加派：",
            ]
            b1_openers_pair = [
                "现场插单保料：",
                "产线协调：",
                "中班临时变阵：",
                "加急排产指令：",
                "销售与仓库联合确认：",
                "车间急单上线：",
                "主计划临时增补：",
                "调度台直发指令：",
            ]
            if local_idx % 3 == 0:
                other_job = next(j for j in state["jobs"] if j["job_id"] != k_jid)
                new_due = max(_job_min_work(other_job) + 2, int(other_job["due_date"]) - 3)
                ops.append({
                    "cid": "C3",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": other_job["job_id"],
                    "due_date": new_due,
                    "weight": 3,
                    "is_hard_deadline": False,
                })
                opener = b1_openers_triple[(local_idx // 3) % len(b1_openers_triple)]
                utt = f"{opener}{spec}；{kit_txt}；另外老订单 {other_job['job_id']} 交期提前到 {new_due}、权重提到 3。"
            else:
                opener = b1_openers_pair[local_idx % len(b1_openers_pair)]
                utt = f"{opener}{spec}，{kit_txt}。"
            add_case(case_num, "COMPOSITE", subtype, base_id, utt, _make_gold(ops), True, True, "OPTIMAL_OR_FEASIBLE", True)

        elif subtype == "B2_DELAY_AND_OBJECTIVE":
            # Material batch delay + epsilon/objective switch + optional priority/kitting
            mat_keys = list(state["materials"].keys())
            rid = mat_keys[local_idx % len(mat_keys)]
            b1 = sorted(state["materials"][rid]["batches"], key=lambda b: b["batch_id"])[1]
            new_arr = int(b1["arrival"]) + rng.randint(4, 7)
            ub = SAFE_EPS_UBS[base_id][local_idx % len(SAFE_EPS_UBS[base_id])]
            op_mat = {
                "cid": "C1",
                "op_type": "MATERIAL_SUPPLY_UPDATE",
                "material_id": rid,
                "batch_id": 1,
                "new_arrival_time": new_arr,
                "new_quantity": None,
            }
            if local_idx % 3 != 2:
                op_obj = {
                    "cid": "C2",
                    "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                    "mode": "EPSILON_CONSTRAINT",
                    "alpha": 1,
                    "beta": 2,
                    "upper_bound": ub,
                }
                obj_txt = f"把最大完工时间 Cmax 上限放宽到 {ub}，走 ε-约束优先压低加权总拖期"
            else:
                op_obj = {
                    "cid": "C2",
                    "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                    "mode": "WEIGHTED_SUM",
                    "alpha": 1,
                    "beta": 4,
                    "upper_bound": None,
                }
                obj_txt = "将目标切换为重拖期惩罚的加权和模式（alpha=1, beta=4）"

            ops = [op_mat, op_obj]
            b2_openers_kit = [
                "采购和生管联动调整：",
                "仓库刚同步来料延误：",
                "早班物料预警：",
                "采购部最新反馈：",
                "供应协同通知：",
                "在途跟单提示：",
            ]
            b2_openers_plain = [
                "因供应商",
                "物控核对到货后确认",
                "物流延迟导致",
                "供应链更新进度：",
                "来料排程同步：",
                "采购台账修订：",
            ]
            if local_idx % 2 == 0:
                kit_ops = [x for x in _find_kitting_ops(state) if x[2] == rid]
                k_jid, k_oid, _, _ = kit_ops[local_idx % len(kit_ops)]
                ops.append({
                    "cid": "C3",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": k_jid,
                    "op_id": k_oid,
                    "material_id": rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                })
                opener = b2_openers_kit[(local_idx // 2) % len(b2_openers_kit)]
                utt = (
                    f"{opener}物料 {rid} 第1批到货延误到时刻 {new_arr}，"
                    f"请{obj_txt}，同时给 {k_jid} 工序{k_oid} 优先锁死 {rid} 现货批次0。"
                )
            else:
                opener = b2_openers_plain[(local_idx // 2) % len(b2_openers_plain)]
                utt = f"{opener} {rid} 第1批延迟至 {new_arr} 入库，请{obj_txt}。"
            add_case(case_num, "COMPOSITE", subtype, base_id, utt, _make_gold(ops), True, True, "OPTIMAL_OR_FEASIBLE", True)

        elif subtype == "B3_MAINT_AND_ASSIGNMENT":
            # Machine maintenance + machine assignment rule (+ optional due date or kitting)
            mm_ops = _find_multi_machine_ops(state)
            jid, oid, ms = mm_ops[(local_idx * 4 + 1) % len(mm_ops)]
            maint_m = ms[0]
            alt_m = ms[1]
            st_win = 8 + (local_idx % 4) * 3
            en_win = st_win + rng.randint(5, 8)
            op_maint = {
                "cid": "C1",
                "op_type": "MACHINE_UNAVAILABLE",
                "machine_id": maint_m,
                "start": st_win,
                "end": en_win,
            }
            if local_idx % 2 == 0:
                op_assign = {
                    "cid": "C2",
                    "op_type": "MACHINE_ASSIGNMENT_RULE",
                    "job_id": jid,
                    "op_id": oid,
                    "machine_id": alt_m,
                    "mode": "FORCE",
                }
                assign_txt = f"并强制把 {jid} 工序{oid} 改派到 {alt_m} 加工"
            else:
                op_assign = {
                    "cid": "C2",
                    "op_type": "MACHINE_ASSIGNMENT_RULE",
                    "job_id": jid,
                    "op_id": oid,
                    "machine_id": maint_m,
                    "mode": "FORBID",
                }
                assign_txt = f"并明确要求 {jid} 工序{oid} 全程回避 {maint_m}"

            ops = [op_maint, op_assign]
            kitting_flag = False
            if local_idx % 3 == 0:
                job_obj = next(j for j in state["jobs"] if j["job_id"] == jid)
                new_due = max(_job_min_work(job_obj) + 3, int(job_obj["due_date"]) + 3)
                ops.append({
                    "cid": "C3",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": new_due,
                    "weight": 3,
                    "is_hard_deadline": False,
                })
                utt = f"设备 {maint_m} 在 {st_win} 到 {en_win} 期间停机检修，{assign_txt}，同时将 {jid} 权重提到 3、交期延至 {new_due}。"
            elif local_idx % 3 == 1:
                kit_ops = _find_kitting_ops(state)
                k_jid, k_oid, k_rid, _ = kit_ops[(local_idx + 2) % len(kit_ops)]
                ops.append({
                    "cid": "C3",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": k_jid,
                    "op_id": k_oid,
                    "material_id": k_rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                })
                kitting_flag = True
                utt = f"{maint_m} 将于 {st_win}–{en_win} 做点检维护，{assign_txt}，且 {k_jid}-O{k_oid} 优先锁 {k_rid} 批次0现货。"
            else:
                b3_openers = [
                    "计划科通知",
                    "工艺与设备联合通知：",
                    "机修班组报备，",
                    "车间设备科安排",
                ]
                opener = b3_openers[(local_idx // 3) % len(b3_openers)]
                utt = f"{opener} {maint_m} 机台在时刻 {st_win} 至 {en_win} 故障维护，{assign_txt}。"

            add_case(case_num, "COMPOSITE", subtype, base_id, utt, _make_gold(ops), True, True, "OPTIMAL_OR_FEASIBLE", kitting_flag)

        elif subtype == "B4_SHARED_SPOT_CONTENTION":
            # Two distinct jobs competing for same shared material spot batch 0 (sum <= batch0 qty)
            shared_mats = [r for r, m in state["materials"].items() if m["shared"]]
            chosen_pair = None
            for shift_r in range(len(shared_mats)):
                rid = shared_mats[(local_idx + shift_r) % len(shared_mats)]
                b0_qty = int(next(b["qty"] for b in state["materials"][rid]["batches"] if b["batch_id"] == 0))
                cand_ops = _find_kitting_ops(state, prefer_shared=True)
                cand_r = [x for x in cand_ops if x[2] == rid]
                for i1 in range(len(cand_r)):
                    for i2 in range(i1 + 1, len(cand_r)):
                        if cand_r[i1][0] != cand_r[i2][0] and cand_r[i1][3] + cand_r[i2][3] <= b0_qty:
                            chosen_pair = (rid, cand_r[i1], cand_r[i2])
                            break
                    if chosen_pair:
                        break
                if chosen_pair:
                    break
            assert chosen_pair is not None, f"No valid shared spot pair in {base_id}"
            rid, (j1, o1, _, _), (j2, o2, _, _) = chosen_pair
            op1 = {
                "cid": "C1",
                "op_type": "KITTING_PRIORITY_ALLOCATION",
                "job_id": j1,
                "op_id": o1,
                "material_id": rid,
                "target_batch_id": 0,
                "mode": "RESERVE_FULL",
            }
            op2 = {
                "cid": "C2",
                "op_type": "KITTING_PRIORITY_ALLOCATION",
                "job_id": j2,
                "op_id": o2,
                "material_id": rid,
                "target_batch_id": 0,
                "mode": "RESERVE_FULL",
            }
            ops = [op1, op2]
            b4_openers_a = [
                "共享料现货抢单，",
                "早班抢料协调：",
                "齐套科急报，",
                "重点订单齐套保障：",
                "中班共享料调配：",
                "库存预警下优先锁料，",
            ]
            b4_openers_b = [
                "请协调共享物料现货库存，",
                "仓库反馈现货紧俏，",
                "为防抢料冲突，",
                "主计划锁料指令：",
                "装配线协同预留：",
                "现货专款专用，",
            ]
            if local_idx % 2 == 0:
                job1 = next(j for j in state["jobs"] if j["job_id"] == j1)
                new_due = max(_job_min_work(job1) + 2, int(job1["due_date"]) - 2)
                ops.append({
                    "cid": "C3",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": j1,
                    "due_date": new_due,
                    "weight": 4,
                    "is_hard_deadline": False,
                })
                opener = b4_openers_a[(local_idx // 2) % len(b4_openers_a)]
                utt = (
                    f"{opener}{j1} 工序{o1} 与 {j2} 工序{o2} "
                    f"都要优先锁 {rid} 现货批次0，另外 {j1} 交期提前到 {new_due} 且权重升至 4。"
                )
            else:
                opener = b4_openers_b[(local_idx // 2) % len(b4_openers_b)]
                utt = (
                    f"{opener}同时给 {j1}-O{o1} 和 "
                    f"{j2}-O{o2} 预留 {rid} 第0批现货。"
                )
            add_case(case_num, "COMPOSITE", subtype, base_id, utt, _make_gold(ops), True, True, "OPTIMAL_OR_FEASIBLE", True)

        else:
            # B5_CROSS_MODULE_TRIPLE: 3-way coordination (due/weight + kitting/supply + maint/assign)
            kit_ops = _find_kitting_ops(state)
            k_jid, k_oid, k_rid, _ = kit_ops[(local_idx * 3) % len(kit_ops)]
            job_obj = next(j for j in state["jobs"] if j["job_id"] == k_jid)
            new_due = max(_job_min_work(job_obj) + 3, int(job_obj["due_date"]) - 2)
            b1 = sorted(state["materials"][k_rid]["batches"], key=lambda b: b["batch_id"])[1]
            new_arr = int(b1["arrival"]) + 3

            op1 = {
                "cid": "C1",
                "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                "job_id": k_jid,
                "due_date": new_due,
                "weight": 4,
                "is_hard_deadline": False,
            }
            if local_idx % 2 == 0:
                op2 = {
                    "cid": "C2",
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": k_rid,
                    "batch_id": 1,
                    "new_arrival_time": new_arr,
                    "new_quantity": int(b1["qty"]) + 1,
                }
                mid_txt = f"{k_rid} 第1批延迟到 {new_arr} 入库但数量补足到 {int(b1['qty']) + 1}"
            else:
                op2 = {
                    "cid": "C2",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": k_jid,
                    "op_id": k_oid,
                    "material_id": k_rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                }
                mid_txt = f"{k_jid} 工序{k_oid} 优先锁死 {k_rid} 批次0现货"

            mm_ops = _find_multi_machine_ops(state)
            a_jid, a_oid, a_ms = mm_ops[(local_idx * 2 + 3) % len(mm_ops)]
            if local_idx % 3 == 0:
                maint_m = act_m[(local_idx + 1) % len(act_m)]
                st_w, en_w = 10 + (local_idx % 3) * 2, 16 + (local_idx % 3) * 2
                op3 = {
                    "cid": "C3",
                    "op_type": "MACHINE_UNAVAILABLE",
                    "machine_id": maint_m,
                    "start": st_w,
                    "end": en_w,
                }
                tail_txt = f"设备 {maint_m} 在 {st_w} 至 {en_w} 检修停机"
            else:
                op3 = {
                    "cid": "C3",
                    "op_type": "MACHINE_ASSIGNMENT_RULE",
                    "job_id": a_jid,
                    "op_id": a_oid,
                    "machine_id": a_ms[0],
                    "mode": "FORCE",
                }
                tail_txt = f"{a_jid} 工序{a_oid} 强制指定在 {a_ms[0]} 加工"

            b5_openers = [
                "多条件协同调度：",
                "早班生管与设备联合指令：",
                "产供销联动变阵：",
                "中班排产综合调整：",
                "跨部门调度通知：",
                "关键订单保交付指令：",
                "车间多约束重排：",
                "客户催单叠加资源变更：",
                "今日调度台统筹要求：",
                "生管紧急重排通知：",
                "齐套与机台协同指令：",
                "重点工单三方联动：",
            ]
            utt = (
                f"{b5_openers[local_idx]}急单 {k_jid} 交期提前到 {new_due}、权重提至 4；"
                f"同时 {mid_txt}；此外 {tail_txt}。"
            )
            add_case(case_num, "COMPOSITE", subtype, base_id, utt, _make_gold([op1, op2, op3]), True, True, "OPTIMAL_OR_FEASIBLE", True)

    # =========================================================================
    # CATEGORY C: BOUNDARY / DEFICIT / CONFLICT / AMBIGUOUS (CASE_121 - CASE_150)
    # =========================================================================

    # C1: L2 MATERIAL_DEFICIT (10 cases: CASE_121 - CASE_130)
    for idx in range(10):
        case_num = 121 + idx
        base_id = ANCHOR_IDS[idx % 4]
        state = anchors[base_id]
        mat_keys = list(state["materials"].keys())
        rid = mat_keys[idx % len(mat_keys)]
        batches = sorted(state["materials"][rid]["batches"], key=lambda b: b["batch_id"])

        if idx < 4:
            # Rotate material search starting at idx % len(mat_keys) so all 4 anchors pick distinct materials
            rotated = [mat_keys[(idx + s) % len(mat_keys)] for s in range(len(mat_keys))]
            rid_pick = next(
                (
                    r
                    for r in rotated
                    if sorted(state["materials"][r]["batches"], key=lambda b: b["batch_id"])[-1]["qty"]
                    > _material_slack(state, r)
                ),
                rid,
            )
            b_last = sorted(state["materials"][rid_pick]["batches"], key=lambda b: b["batch_id"])[-1]
            op = {
                "cid": "C1",
                "op_type": "MATERIAL_SUPPLY_UPDATE",
                "material_id": rid_pick,
                "batch_id": int(b_last["batch_id"]),
                "new_arrival_time": None,
                "new_quantity": 0,
            }
            c1_cancel_openers = [
                "供应商临时通知，",
                "物流与采购确认，",
                "采购台账紧急变更：",
                "来料异常通报，",
            ]
            utt = f"{c1_cancel_openers[idx]}物料 {rid_pick} 第{b_last['batch_id']}批整批取消，供货量削减到 0。"
            ops = [op]
        elif idx < 7:
            # Cut both batch 1 and batch 2 to 1
            op1 = {
                "cid": "C1",
                "op_type": "MATERIAL_SUPPLY_UPDATE",
                "material_id": rid,
                "batch_id": 1,
                "new_arrival_time": None,
                "new_quantity": 1,
            }
            op2 = {
                "cid": "C2",
                "op_type": "MATERIAL_SUPPLY_UPDATE",
                "material_id": rid,
                "batch_id": 2,
                "new_arrival_time": None,
                "new_quantity": 1,
            }
            c1_cut_openers = ["上游断供预警：", "采购紧急通知：", "供应商削减产能："]
            utt = f"{c1_cut_openers[idx - 4]}物料 {rid} 第1批和第2批供应量双双削减到 1。"
            ops = [op1, op2]
        else:
            # Huge rush order BOM exceeding total material slack
            new_jid = f"J{len(state['jobs']) + 1}"
            slack = _material_slack(state, rid)
            over_qty = slack + 6 + (idx - 7) * 2
            op_rush, spec = _make_rush_insert_op(
                "C1", state, base_id, rng, new_jid, 36, 4, {rid: over_qty}
            )
            c1_over_openers = ["超大备料需求插单：", "大批量加急插单：", "客户追加大单："]
            utt = f"{c1_over_openers[idx - 7]}{spec}，请立刻按现有库存安排。"
            ops = [op_rush]

        add_case(case_num, "DEFICIT", "C1_L2_MATERIAL_DEFICIT", base_id, utt, _make_gold(ops), True, False, "SKIPPED", True, with_hidden=False)

    # C2: L3 PHYSICAL CONFLICT / INFEASIBLE (10 cases: CASE_131 - CASE_140)
    for idx in range(10):
        case_num = 131 + idx
        base_id = ANCHOR_IDS[idx % 4]
        state = anchors[base_id]
        act_m = _active_machines(state)

        if idx < 3:
            # Type 1: Over-reserving spot batch 0 across 3-4 distinct ops (sum > batch0_qty)
            shared_mats = [r for r, m in state["materials"].items() if m["shared"]]
            rid = shared_mats[idx % len(shared_mats)]
            b0_qty = int(next(b["qty"] for b in state["materials"][rid]["batches"] if b["batch_id"] == 0))
            cand_r = [x for x in _find_kitting_ops(state, prefer_shared=True) if x[2] == rid]
            picked = []
            acc = 0
            for x in cand_r:
                picked.append(x)
                acc += x[3]
                if acc > b0_qty and len(picked) >= 2:
                    break
            assert acc > b0_qty
            ops = [
                {
                    "cid": f"C{k + 1}",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": jid,
                    "op_id": oid,
                    "material_id": rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                }
                for k, (jid, oid, _, _) in enumerate(picked)
            ]
            locks_txt = "、".join(f"{jid}-O{oid}" for jid, oid, _, _ in picked)
            c2_openers = [
                "这几个订单同时争抢现货：",
                "多工单同步抢料：",
                "早班装配线同时申请锁料：",
            ]
            utt = f"{c2_openers[idx]}请给 {locks_txt} 全部优先锁死 {rid} 第0批现货。"
            kitting_rel = True

        elif idx < 6:
            # Type 2: Delayed batch 1 & 2 + spot locked by another job + impossible hard deadline on target job
            kit_ops = _find_kitting_ops(state, prefer_shared=True)
            rid = kit_ops[idx % len(kit_ops)][2]
            same_mat = [x for x in kit_ops if x[2] == rid]
            target_jid, target_oid, _, _ = same_mat[0]
            blocker_ops = same_mat[1:]
            b0_qty = int(next(b["qty"] for b in state["materials"][rid]["batches"] if b["batch_id"] == 0))
            # Pick blockers that leave < target_q in batch 0
            target_q = same_mat[0][3]
            chosen_blockers = []
            used_b0 = 0
            for x in blocker_ops:
                chosen_blockers.append(x)
                used_b0 += x[3]
                if b0_qty - used_b0 < target_q:
                    break
            assert b0_qty - used_b0 < target_q
            ops = [
                {
                    "cid": "C1",
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": rid,
                    "batch_id": 1,
                    "new_arrival_time": 90,
                    "new_quantity": None,
                },
                {
                    "cid": "C2",
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": rid,
                    "batch_id": 2,
                    "new_arrival_time": 120,
                    "new_quantity": None,
                },
                {
                    "cid": "C3",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": target_jid,
                    "due_date": 25,
                    "weight": None,
                    "is_hard_deadline": True,
                },
            ]
            for k, (bj, bo, _, _) in enumerate(chosen_blockers, start=4):
                ops.append({
                    "cid": f"C{k}",
                    "op_type": "KITTING_PRIORITY_ALLOCATION",
                    "job_id": bj,
                    "op_id": bo,
                    "material_id": rid,
                    "target_batch_id": 0,
                    "mode": "RESERVE_FULL",
                })
            blk_txt = "、".join(f"{bj}-O{bo}" for bj, bo, _, _ in chosen_blockers)
            utt = (
                f"物料 {rid} 第1批晚到至 90、第2批晚到至 120，并且要求 {target_jid} 必须在 25 前硬交期完工，"
                f"同时 {blk_txt} 优先锁死 {rid} 现货批次0。"
            )
            kitting_rel = True

        elif idx < 8:
            # Type 3: Impossible epsilon upper bound (< single job min work) + delayed material
            max_min_job = max(state["jobs"], key=_job_min_work)
            impossible_ub = max(4, _job_min_work(max_min_job) - 5)
            rid = list(state["materials"].keys())[0]
            ops = [
                {
                    "cid": "C1",
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": rid,
                    "batch_id": 1,
                    "new_arrival_time": 80,
                    "new_quantity": None,
                },
                {
                    "cid": "C2",
                    "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                    "mode": "EPSILON_CONSTRAINT",
                    "alpha": 1,
                    "beta": 2,
                    "upper_bound": impossible_ub,
                },
            ]
            utt = (
                f"物料 {rid} 第1批推迟到时刻 80 到货，同时老板要求启用 ε-约束，"
                f"把全部订单最大完工时间 Cmax 上限死卡在 {impossible_ub} 以内。"
            )
            kitting_rel = True

        else:
            # Type 4: Machine unavailable [0, 60] + FORCE machine + hard deadline 20 (non-kitting physical conflict)
            mm_ops = _find_multi_machine_ops(state)
            jid, oid, ms = mm_ops[idx % len(mm_ops)]
            mid = ms[0]
            ops = [
                {
                    "cid": "C1",
                    "op_type": "MACHINE_UNAVAILABLE",
                    "machine_id": mid,
                    "start": 0,
                    "end": 60,
                },
                {
                    "cid": "C2",
                    "op_type": "MACHINE_ASSIGNMENT_RULE",
                    "job_id": jid,
                    "op_id": oid,
                    "machine_id": mid,
                    "mode": "FORCE",
                },
                {
                    "cid": "C3",
                    "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
                    "job_id": jid,
                    "due_date": 20,
                    "weight": None,
                    "is_hard_deadline": True,
                },
            ]
            utt = (
                f"设备 {mid} 在 0 到 60 期间全线大修停机，但工艺规定 {jid} 工序{oid} 必须固定在 {mid} 上加工，"
                f"且客户要求 {jid} 必须在时刻 20 前硬交期完工。"
            )
            kitting_rel = False

        add_case(case_num, "CONFLICT", "C2_L3_PHYSICAL_CONFLICT", base_id, utt, _make_gold(ops), True, True, "INFEASIBLE", kitting_rel, with_hidden=False)

    # C3: AMBIGUOUS / CLARIFICATION NEEDED (10 cases: CASE_141 - CASE_150)
    ambiguous_specs = [
        (
            "MK01-Kit-6x5",
            "把那个急单的交期往前提一点，权重也帮我调高一些。",
            ["请明确需要调整交期和权重的具体工件编号（如 J2 或 J5）。", "请提供明确的目标交期数值和权重数值（正整数）。"],
            False,
        ),
        (
            "MK01",
            "听说 R2 物料在途那批又要晚到了，先按新时间重新排一下。",
            ["请明确 R2 具体是哪一个批次（如 第1批 或 第2批）。", "请提供调整后的确切到货时刻（非负整数）。"],
            True,
        ),
        (
            "MK02",
            "有台机床上午要停机保养一会儿，排产的时候记得绕开。",
            ["请指明需要停机保养的具体设备编号（如 M1–M6）。", "请提供检修窗口的起止时刻 [start, end]。"],
            False,
        ),
        (
            "MK04",
            "把几道装配关键工序的现货先紧着重点订单锁住，免得后面抢料。",
            ["请指明需要优先锁料的工件编号及具体工序号（如 J7 工序1）。", "请明确要锁定的物料编号（如 R1–R5）和目标批次号。"],
            True,
        ),
        (
            "MK01-Kit-6x5",
            "客户刚发来一个紧急插单，挺急的，尽快插进今天排程里吧。",
            ["请提供插单工件编号、目标交期和权重。", "请补全插单各道工序的可选设备耗时及 BOM 物料需求清单。"],
            True,
        ),
        (
            "MK01",
            "把那道老出错的工序从那台旧机床上挪走，别再排过去了。",
            ["请明确具体是哪一个工件的哪一道工序（job_id 与 op_id）。", "请指明需要回避的具体设备编号（如 M1–M6）。"],
            False,
        ),
        (
            "MK02",
            "这批货最近齐套不太稳，把目标切到压低拖期为主，完工时间稍微放宽点就行。",
            ["请确认采用加权和模式（并给出 alpha/beta）还是 ε-约束模式。", "若使用 ε-约束模式，请明确最大完工时间上限 upper_bound 的具体数值。"],
            True,
        ),
        (
            "MK04",
            "仓库说有种共享物料最近供应量要削减不少，你先按少算的排一版看看。",
            ["请指明被削减供应量的具体物料编号（如 R1–R3）和批次号。", "请提供削减后的确切可用数量（非负整数）。"],
            True,
        ),
        (
            "MK01-Kit-6x5",
            "把普通订单的交期都适当松一松，硬交期卡太死排不开。",
            ["请指明具体要放宽交期的工件编号列表。", "请给出每个工件调整后的具体交期数值及是否仍保留硬交期。"],
            False,
        ),
        (
            "MK04",
            "把 J9 某道关键序固定到最快的那台设备上跑，顺便权重也拉高。",
            ["请指明 J9 具体哪一道工序需要固定设备（op_id）以及目标设备编号。", "请给出权重上调后的具体正整数值。"],
            False,
        ),
    ]
    for idx, (base_id, utt, qs, k_rel) in enumerate(ambiguous_specs):
        case_num = 141 + idx
        gold = _make_gold([], clarification_needed=True, clarification_questions=qs)
        add_case(case_num, "AMBIGUOUS", "C3_AMBIGUOUS_CLARIFICATION", base_id, utt, gold, True, True, "SKIPPED", k_rel, with_hidden=False)

    assert len(cases) == 150, f"Expected 150 cases, got {len(cases)}"
    return cases


def write_summary_md(cases: List[Dict[str, Any]], meta: Dict[str, Any], out_path: Path) -> None:
    cat_counts: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    anchor_counts: Dict[str, int] = {}
    op_type_counts: Dict[str, int] = {t: 0 for t in ALLOWED_OP_TYPES}
    single_op_counts: Dict[str, int] = {t: 0 for t in ALLOWED_OP_TYPES}
    kitting_count = sum(1 for c in cases if c["is_kitting_related"])

    for c in cases:
        cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1
        sub_counts[c["subtype"]] = sub_counts.get(c["subtype"], 0) + 1
        anchor_counts[c["base_instance_id"]] = anchor_counts.get(c["base_instance_id"], 0) + 1
        for op in c["gold_json"]["operations"]:
            t = op["op_type"]
            op_type_counts[t] = op_type_counts.get(t, 0) + 1
            if c["category"] == "SINGLE":
                single_op_counts[t] = single_op_counts.get(t, 0) + 1

    lines = [
        "# Day 3：150 条自然语言调度需求金标准测试集统计报告",
        "",
        f"- 总样本数：**{len(cases)}** 条（去重后自然语言文本数：**{len({c['user_utterance'] for c in cases})}**）",
        f"- 齐套相关样本数：**{kitting_count}** 条 / 非齐套样本数：**{len(cases) - kitting_count}** 条",
        f"- 隐藏状态变体数：**{len(meta)}** 个（4 个锚定实例 × 3 种扰动 `__H1/__H2/__H3`）",
        "",
        "## 1. 类别与子类分布",
        "",
        "| 主类别 (`category`) | 子类 (`subtype`) | 样本数 | 预期 L1 | 预期 L2 | 预期 L3 |",
        "| :--- | :--- | ---: | :---: | :---: | :--- |",
    ]
    seen_sub = []
    for c in cases:
        key = (c["category"], c["subtype"], c["expected_l1_pass"], c["expected_l2_pass"], c["expected_l3_status"])
        if key not in seen_sub:
            seen_sub.append(key)
    for cat, sub, l1, l2, l3 in seen_sub:
        lines.append(f"| {cat} | {sub} | {sub_counts[sub]} | {'PASS' if l1 else 'FAIL'} | {'PASS' if l2 else 'FAIL'} | {l3} |")

    lines.extend([
        "",
        "## 2. 7 类原子操作 (`ALLOWED_OP_TYPES`) 覆盖统计",
        "",
        "| 原子操作类型 (`op_type`) | A 类单约束条数 | 全集总出现次数 |",
        "| :--- | ---: | ---: |",
    ])
    for t in sorted(ALLOWED_OP_TYPES):
        lines.append(f"| `{t}` | {single_op_counts[t]} | {op_type_counts[t]} |")

    lines.extend([
        "",
        "## 3. 锚定实例与隐藏变体覆盖",
        "",
        "| 锚定基础实例 (`base_instance_id`) | 样本数 | 对应隐藏变体 ID |",
        "| :--- | ---: | :--- |",
    ])
    for aid in ANCHOR_IDS:
        hids = ", ".join(f"`{aid}__H{i}`" for i in (1, 2, 3))
        lines.append(f"| `{aid}` | {anchor_counts.get(aid, 0)} | {hids} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    anchors = load_anchor_states()
    # Sanity check conservation on all 4 anchors
    for aid, st in anchors.items():
        cons = compute_conservation_summary(st)
        assert all(c["ok"] for c in cons), f"Anchor {aid} failed conservation"

    meta, hidden_states = build_hidden_states(anchors, seed=SEED)
    hidden_path = EVAL_DIR / "hidden_states.json"
    hidden_path.write_text(
        json.dumps({"metadata": meta, "states": hidden_states}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cases = build_all_cases(anchors, seed=SEED)
    jsonl_path = EVAL_DIR / "dataset_150_gold.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary_path = EVAL_DIR / "dataset_150_summary.md"
    write_summary_md(cases, meta, summary_path)

    print(f"Built {len(cases)} gold cases -> {jsonl_path}")
    print(f"Built {len(hidden_states)} hidden states -> {hidden_path}")
    print(f"Built summary -> {summary_path}")


if __name__ == "__main__":
    main()
