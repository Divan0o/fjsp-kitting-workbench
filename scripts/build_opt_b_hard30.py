"""Build and verify the 30-case high-noise hard Chinese scheduling benchmark (`eval/dataset_30_hard.jsonl`).

Distribution:
- H1 (HARD_001..HARD_008, 8 cases): Chinese material aliases & colloquial batch references
- H2 (HARD_009..HARD_018, 10 cases): Inverted long multi-op workshop compound sentences (3-4 ops)
- H3 (HARD_019..HARD_025, 7 cases): Soft/hard deadline mix, objective/epsilon switch, relative op ids
- H4 (HARD_026..HARD_030, 5 cases): 3 subtle kitting/deadline conflicts + 2 ambiguous preference traps

Verifies every case end-to-end against L1 schema, L2 conservation/semantics, and L3 CP-SAT
across BOTH base_state and hidden_state (`eval/hidden_states.json`).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.eval_metrics import load_base_state_by_id, normalize_clarification_flag
from backend.models import apply_and_validate_layer2, validate_layer1_schema
from backend.solver import audit_schedule, solve_fjsp_kitting


def _op_due(cid: str, job_id: str, due: Any, weight: Any, hard: bool) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "DUE_DATE_OR_PRIORITY_UPDATE",
        "job_id": job_id,
        "due_date": due,
        "weight": weight,
        "is_hard_deadline": hard,
    }


def _op_mat(cid: str, rid: str, bid: int, arr: Any, qty: Any) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "MATERIAL_SUPPLY_UPDATE",
        "material_id": rid,
        "batch_id": bid,
        "new_arrival_time": arr,
        "new_quantity": qty,
    }


def _op_kp(cid: str, job_id: str, op_id: int, rid: str, bid: int) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "KITTING_PRIORITY_ALLOCATION",
        "job_id": job_id,
        "op_id": op_id,
        "material_id": rid,
        "target_batch_id": bid,
        "mode": "RESERVE_FULL",
    }


def _op_unavail(cid: str, mid: str, st: int, en: int) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "MACHINE_UNAVAILABLE",
        "machine_id": mid,
        "start": st,
        "end": en,
    }


def _op_rule(cid: str, job_id: str, op_id: int, mid: str, mode: str) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "MACHINE_ASSIGNMENT_RULE",
        "job_id": job_id,
        "op_id": op_id,
        "machine_id": mid,
        "mode": mode,
    }


def _op_obj(cid: str, mode: str, alpha: Any, beta: Any, ub: Any) -> Dict[str, Any]:
    return {
        "cid": cid,
        "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
        "mode": mode,
        "alpha": alpha,
        "beta": beta,
        "upper_bound": ub,
    }


def _payload(ops: List[Dict[str, Any]], clar: bool = False, questions: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "clarification_needed": clar,
        "clarification_questions": questions or [],
        "operations": ops,
    }


def build_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = [
        # ================= H1: Chinese material aliases + colloquial batch refs (8 cases) =================
        {
            "case_id": "HARD_001",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H1",
            "is_kitting_related": True,
            "user_utterance": "老王刚说主壳体铸件第二批货卡车堵路，进厂得拖到20点了；这批料齐不齐太关键，手头老库存先死锁给J2首道工序。",
            "gold_json": _payload([
                _op_mat("C1", "R1", 1, 20, None),
                _op_kp("C2", "J2", 1, "R1", 0),
            ]),
        },
        {
            "case_id": "HARD_002",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H2",
            "is_kitting_related": True,
            "user_utterance": "精密主轴组件的第三批尾货厂家加紧赶出来了，28点就能入库，数量保持不变；顺便把专用密封套件的老库存优先留给J1第1道工序。",
            "gold_json": _payload([
                _op_mat("C1", "R2", 2, 28, None),
                _op_kp("C2", "J1", 1, "R4", 0),
            ]),
        },
        {
            "case_id": "HARD_003",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H1",
            "is_kitting_related": True,
            "user_utterance": "刚盘完库，伺服控制模块二批货到厂后加量到10件，但到货时间推后到15；另外J6第1道工序先把这模块的现货锁定用上。",
            "gold_json": _payload([
                _op_mat("C1", "R3", 1, 15, 10),
                _op_kp("C2", "J6", 1, "R3", 0),
            ]),
        },
        {
            "case_id": "HARD_004",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H2",
            "is_kitting_related": True,
            "user_utterance": "液压阀组模块第三批改在21点到库且扩充到9件；车间这边让J2第1道先锁住手头现货的液压阀组，别被别的单拆走。",
            "gold_json": _payload([
                _op_mat("C1", "R4", 2, 21, 9),
                _op_kp("C2", "J2", 1, "R4", 0),
            ]),
        },
        {
            "case_id": "HARD_005",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H1",
            "is_kitting_related": True,
            "user_utterance": "精密主轴组件现货库里刚紧急调回3套，总数量涨到10件；把这批老库存给J1首道和J4首道各自全额保料锁上。",
            "gold_json": _payload([
                _op_mat("C1", "R2", 0, None, 10),
                _op_kp("C2", "J1", 1, "R2", 0),
                _op_kp("C3", "J4", 1, "R2", 0),
            ]),
        },
        {
            "case_id": "HARD_006",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H3",
            "is_kitting_related": True,
            "user_utterance": "主壳体铸件二批货晚到至12点但多送了2件变成9件，J5头道工序优先吃这第二批主壳体铸件，J6头道工序先把现货里的主壳体铸件锁掉。",
            "gold_json": _payload([
                _op_mat("C1", "R1", 1, 12, 9),
                _op_kp("C2", "J5", 1, "R1", 1),
                _op_kp("C3", "J6", 1, "R1", 0),
            ]),
        },
        {
            "case_id": "HARD_007",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H1",
            "is_kitting_related": True,
            "user_utterance": "专用密封套件那批老库存刚好4件，J1和J13的首道工序都要用，先把这两道的首道工序都绑定吃现货，同时第二批专用密封套件提前到15点入库。",
            "gold_json": _payload([
                _op_kp("C1", "J1", 1, "R5", 0),
                _op_kp("C2", "J13", 1, "R5", 0),
                _op_mat("C3", "R5", 1, 15, None),
            ]),
        },
        {
            "case_id": "HARD_008",
            "category": "COMPOSITE",
            "subtype": "H1_ALIAS_COLLOQUIAL",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H2",
            "is_kitting_related": True,
            "user_utterance": "伺服控制模块尾批（第3批）数量补充成16件、时间微调到40点；液压阀组模块第二批延误到26点；让J7头道优先拿液压阀组模块现货。",
            "gold_json": _payload([
                _op_mat("C1", "R3", 2, 40, 16),
                _op_mat("C2", "R4", 1, 26, None),
                _op_kp("C3", "J7", 1, "R4", 0),
            ]),
        },

        # ================= H2: Inverted 3-4 cross-type workshop sentences (10 cases) =================
        {
            "case_id": "HARD_009",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H3",
            "is_kitting_related": True,
            "user_utterance": "只要别把J1第1道放去M2就行，本来那台M1早上4点到8点还要检修；对了对了，主壳体铸件第二批延至18点才到，而且J5交期顺便往前压到22、权重保持3（还是软交期）。",
            "gold_json": _payload([
                _op_rule("C1", "J1", 1, "M2", "FORBID"),
                _op_unavail("C2", "M1", 4, 8),
                _op_mat("C3", "R1", 1, 18, None),
                _op_due("C4", "J5", 22, 3, False),
            ]),
        },
        {
            "case_id": "HARD_010",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H1",
            "is_kitting_related": True,
            "user_utterance": "这轮调度目标是完工期和拖期1比3加权最小化；不过得记住M4在10到15点要停机保养，J3第2道改死绑M3去干，顺便给J3第2道把R4现货锁定留好。",
            "gold_json": _payload([
                _op_obj("C1", "WEIGHTED_SUM", 1, 3, None),
                _op_unavail("C2", "M4", 10, 15),
                _op_rule("C3", "J3", 2, "M3", "FORCE"),
                _op_kp("C4", "J3", 2, "R4", 0),
            ]),
        },
        {
            "case_id": "HARD_011",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H3",
            "is_kitting_related": True,
            "user_utterance": "先把M3在6到12点腾出来做换模停机，然后J1首道不能去M3只能走另外的；同时客户催J4交期卡死在38点前硬交付、权重改成4，R1批次1推迟到14点到。",
            "gold_json": _payload([
                _op_unavail("C1", "M3", 6, 12),
                _op_rule("C2", "J1", 1, "M3", "FORBID"),
                _op_due("C3", "J4", 38, 4, True),
                _op_mat("C4", "R1", 1, 14, None),
            ]),
        },
        {
            "case_id": "HARD_012",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H1",
            "is_kitting_related": True,
            "user_utterance": "R2第1批数量加到10件、时间照旧；别让J3第2道上M6了，强制它走M3；另外J3交期改到30（权重调成2，软约束），并且J3第2道先吃R2批次0的现货。",
            "gold_json": _payload([
                _op_mat("C1", "R2", 1, None, 10),
                _op_rule("C2", "J3", 2, "M3", "FORCE"),
                _op_due("C3", "J3", 30, 2, False),
                _op_kp("C4", "J3", 2, "R2", 0),
            ]),
        },
        {
            "case_id": "HARD_013",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H2",
            "is_kitting_related": True,
            "user_utterance": "本来J1第1道机台很多，这回禁用M3且M2在0到5点维修；与此同时，伺服控制模块第2批延到11点、J3首道锁伺服控制模块现货0批，J3交期压到24（软交期、权重2）。",
            "gold_json": _payload([
                _op_rule("C1", "J1", 1, "M3", "FORBID"),
                _op_unavail("C2", "M2", 0, 5),
                _op_mat("C3", "R3", 1, 11, None),
                _op_kp("C4", "J3", 1, "R3", 0),
                _op_due("C5", "J3", 24, 2, False),
            ]),
        },
        {
            "case_id": "HARD_014",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H1",
            "is_kitting_related": True,
            "user_utterance": "J8首道直接指派给M2，因为M5从8点到14点要大修；不过J8首道所需的主壳体铸件得锁定批次0现货，另外把R4批次1增供到7件、到货改在10点。",
            "gold_json": _payload([
                _op_rule("C1", "J8", 1, "M2", "FORCE"),
                _op_unavail("C2", "M5", 8, 14),
                _op_kp("C3", "J8", 1, "R1", 0),
                _op_mat("C4", "R4", 1, 10, 7),
            ]),
        },
        {
            "case_id": "HARD_015",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H3",
            "is_kitting_related": True,
            "user_utterance": "注意M4在12到18点断电停机；同时J10第4道回避M4，J5第3道则固定在M3；外加主壳体铸件二批货推迟到25点，J10交期改成52权重提为3（软交期）。",
            "gold_json": _payload([
                _op_unavail("C1", "M4", 12, 18),
                _op_rule("C2", "J10", 4, "M4", "FORBID"),
                _op_rule("C3", "J5", 3, "M3", "FORCE"),
                _op_mat("C4", "R1", 1, 25, None),
                _op_due("C5", "J10", 52, 3, False),
            ]),
        },
        {
            "case_id": "HARD_016",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H1",
            "is_kitting_related": True,
            "user_utterance": "客户对J11下了死命令，交期设到58点前硬完工且权重给到4；因此J11第1道别用M8改强制走M1，还要把R4现货批次0锁给J11首道，M7顺便在5到10点检修。",
            "gold_json": _payload([
                _op_due("C1", "J11", 58, 4, True),
                _op_rule("C2", "J11", 1, "M1", "FORCE"),
                _op_kp("C3", "J11", 1, "R4", 0),
                _op_unavail("C4", "M7", 5, 10),
            ]),
        },
        {
            "case_id": "HARD_017",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H2",
            "is_kitting_related": True,
            "user_utterance": "先说插单：新加急单J7，交期36、权重3，两道工序，首序M1耗时4或M2耗时6（耗主壳体铸件2件），次序M4耗时5或M5耗时4（无BOM）；另外M3在16到20点保养，R3二批到货拖到20点。",
            "gold_json": _payload([
                {
                    "cid": "C1",
                    "op_type": "RUSH_ORDER_INSERT",
                    "job_id": "J7",
                    "name": "紧急插单-J7",
                    "due_date": 36,
                    "weight": 3,
                    "operations": [
                        {"op_id": 1, "name": "急单首序加工", "machines": {"M1": 4, "M2": 6}, "bom": {"R1": 2}},
                        {"op_id": 2, "name": "急单次序装配", "machines": {"M4": 5, "M5": 4}, "bom": {}},
                    ],
                },
                _op_unavail("C2", "M3", 16, 20),
                _op_mat("C3", "R3", 1, 20, None),
            ]),
        },
        {
            "case_id": "HARD_018",
            "category": "COMPOSITE",
            "subtype": "H2_INVERTED_MULTI_OP",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H2",
            "is_kitting_related": True,
            "user_utterance": "先把目标切换成Cmax不超过48下的拖期最小化（epsilon模式）；另外J7首道锁死伺服控制模块现货b0，J8首道避开M6，且M5在18到24点停机检修。",
            "gold_json": _payload([
                _op_obj("C1", "EPSILON_CONSTRAINT", 1, 2, 48),
                _op_kp("C2", "J7", 1, "R3", 0),
                _op_rule("C3", "J8", 1, "M6", "FORBID"),
                _op_unavail("C4", "M5", 18, 24),
            ]),
        },

        # ================= H3: Soft/hard deadline mix, objective switches, relative ops (7 cases) =================
        {
            "case_id": "HARD_019",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": "MK01-Kit-6x5__H1",
            "is_kitting_related": False,
            "user_utterance": "记住区分：J2这次客户只催交期提到18、权重还是3，算软交期扣罚；而J4虽然交期放宽到42、权重降成1，却必须是硬交期绝对不能晚！",
            "gold_json": _payload([
                _op_due("C1", "J2", 18, 3, False),
                _op_due("C2", "J4", 42, 1, True),
            ]),
        },
        {
            "case_id": "HARD_020",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H3",
            "is_kitting_related": True,
            "user_utterance": "J1最后一道工序（不是倒数第二道）强制安排到M4做，并把那道末序所需的精密主轴组件锁定使用第二批（b1）；顺便将本轮目标改为双目标加权 alpha=2、beta=1。",
            "gold_json": _payload([
                _op_rule("C1", "J1", 6, "M4", "FORCE"),
                _op_kp("C2", "J1", 6, "R2", 1),
                _op_obj("C3", "WEIGHTED_SUM", 2, 1, None),
            ]),
        },
        {
            "case_id": "HARD_021",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK01",
            "hidden_instance_id": "MK01__H2",
            "is_kitting_related": True,
            "user_utterance": "看准J6共有6道工序：倒数第二道（第5道）优先锁伺服控制模块第2批（批次1），并且禁止去M2干；同时目标开启ε-约束把最大完工时间压在50以内。",
            "gold_json": _payload([
                _op_kp("C1", "J6", 5, "R3", 1),
                _op_rule("C2", "J6", 5, "M2", "FORBID"),
                _op_obj("C3", "EPSILON_CONSTRAINT", 1, 2, 50),
            ]),
        },
        {
            "case_id": "HARD_022",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H2",
            "is_kitting_related": True,
            "user_utterance": "J10总共6道工序，把它的倒数第二道工序固定死在M5上加工，而且那道工序要用到液压阀组模块就先锁第三批（b2）；另外J10交期改成34、权重升为3、软交期就行。",
            "gold_json": _payload([
                _op_rule("C1", "J10", 5, "M5", "FORCE"),
                _op_kp("C2", "J10", 5, "R4", 2),
                _op_due("C3", "J10", 34, 3, False),
            ]),
        },
        {
            "case_id": "HARD_023",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK02",
            "hidden_instance_id": "MK02__H3",
            "is_kitting_related": True,
            "user_utterance": "注意J3末序（最后一道）既有主壳体铸件也有伺服控制模块，但只把末序的主壳体铸件锁住第1批现货（b0），伺服控制模块不锁；同时末序回避M6，整体采用Cmax<=40的ε-约束。",
            "gold_json": _payload([
                _op_kp("C1", "J3", 6, "R1", 0),
                _op_rule("C2", "J3", 6, "M6", "FORBID"),
                _op_obj("C3", "EPSILON_CONSTRAINT", 1, 2, 40),
            ]),
        },
        {
            "case_id": "HARD_024",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H2",
            "is_kitting_related": True,
            "user_utterance": "J6共有9道工序，请给J6最后一道工序（第9道）锁定液压阀组模块第二批（b1），并且强制指派M7；而J5末序（第7道）回避M4，J5交期设为62（软交期、权重2）。",
            "gold_json": _payload([
                _op_kp("C1", "J6", 9, "R4", 1),
                _op_rule("C2", "J6", 9, "M7", "FORCE"),
                _op_rule("C3", "J5", 7, "M4", "FORBID"),
                _op_due("C4", "J5", 62, 2, False),
            ]),
        },
        {
            "case_id": "HARD_025",
            "category": "COMPOSITE",
            "subtype": "H3_PROCESS_OBJ_TRAP",
            "base_instance_id": "MK04",
            "hidden_instance_id": "MK04__H3",
            "is_kitting_related": False,
            "user_utterance": "先把之前可能改过的目标统一恢复成加权和模式（alpha=1, beta=4）；再把J7第2道死绑M3、J12第1道禁止用M4；最后给J12一个72点的硬交期、权重保持1。",
            "gold_json": _payload([
                _op_obj("C1", "WEIGHTED_SUM", 1, 4, None),
                _op_rule("C2", "J7", 2, "M3", "FORCE"),
                _op_rule("C3", "J12", 1, "M4", "FORBID"),
                _op_due("C4", "J12", 72, 1, True),
            ]),
        },

        # ================= H4: Subtle multi-job conflicts (3) + Ambiguous clarification (2) =================
        {
            "case_id": "HARD_026",
            "category": "CONFLICT",
            "subtype": "H4_HIDDEN_CONFLICT",
            "base_instance_id": "MK01-Kit-6x5",
            "hidden_instance_id": None,
            "is_kitting_related": True,
            "user_utterance": "主壳体铸件二批货晚到至32点，同时让J2首道和J3首道各自把主壳体铸件老库存（b0）全包了；另一边客户要求J1死活必须在26点前硬交期完工（权重保持不变）。",
            "gold_json": _payload([
                _op_mat("C1", "R1", 1, 32, None),
                _op_kp("C2", "J2", 1, "R1", 0),
                _op_kp("C3", "J3", 1, "R1", 0),
                _op_due("C4", "J1", 26, None, True),
            ]),
        },
        {
            "case_id": "HARD_027",
            "category": "CONFLICT",
            "subtype": "H4_HIDDEN_CONFLICT",
            "base_instance_id": "MK01",
            "hidden_instance_id": None,
            "is_kitting_related": True,
            "user_utterance": "精密主轴组件现货（b0共7件）先给J1最后一道（占3件）和J4首道（占3件）锁定留用，而且R2二批货拖延到40点才进场、尾批保持25点？不对，第三批也改到40点才到；同时要求J3在24点前必须硬完工。",
            # Verify J3 consumes R2 across op1,2,5 (total 3 > remaining 1 spot!)
            "gold_json": _payload([
                _op_kp("C1", "J1", 6, "R2", 0),
                _op_kp("C2", "J4", 1, "R2", 0),
                _op_mat("C3", "R2", 1, 40, None),
                _op_mat("C4", "R2", 2, 40, None),
                _op_due("C5", "J3", 24, None, True),
            ]),
        },
        {
            "case_id": "HARD_028",
            "category": "CONFLICT",
            "subtype": "H4_HIDDEN_CONFLICT",
            "base_instance_id": "MK04",
            "hidden_instance_id": None,
            "is_kitting_related": True,
            "user_utterance": "专用密封套件b0现货全留给J1首道和J6第7道（正好占满4件），而且R5第二批、第三批都延到55点入库；同时J13急单要求必须35点前硬交期出厂。",
            "gold_json": _payload([
                _op_kp("C1", "J1", 1, "R5", 0),
                _op_kp("C2", "J6", 7, "R5", 0),
                _op_mat("C3", "R5", 1, 55, None),
                _op_mat("C4", "R5", 2, 55, None),
                _op_due("C5", "J13", 35, None, True),
            ]),
        },
        {
            "case_id": "HARD_029",
            "category": "AMBIGUOUS",
            "subtype": "H4_AMBIGUOUS_PREF",
            "base_instance_id": "MK01",
            "hidden_instance_id": None,
            "is_kitting_related": True,
            "user_utterance": "听说主壳体铸件后面那批货可能要稍微晚几天进厂，顺便把几条急单的交期也适当往前提一点、权重酌情调高些，免得卡齐套。",
            "gold_json": _payload([], clar=True, questions=[
                "请明确主壳体铸件（R1）具体涉及哪个批次（batch_id）以及准确的新到货时刻/数量？",
                "请明确需要提前交期并调高权重的具体工件编号（job_id）、目标交期数值与权重值？",
            ]),
        },
        {
            "case_id": "HARD_030",
            "category": "AMBIGUOUS",
            "subtype": "H4_AMBIGUOUS_PREF",
            "base_instance_id": "MK04",
            "hidden_instance_id": None,
            "is_kitting_related": False,
            "user_utterance": "这批单子老板觉得完工期和拖期比重不太合适，想改一下综合目标权重，顺便让某台最近异响的机床上午歇几个小时检一下，具体你看着办。",
            "gold_json": _payload([], clar=True, questions=[
                "请明确目标函数新权重（alpha、beta 或 ε-约束上限 makespan_ub）的具体数值？",
                "请明确具体哪台设备（machine_id）需要停机检修以及准确的起止时刻 [start, end]？",
            ]),
        },
    ]
    return cases


def verify_and_write() -> int:
    cases = build_cases()
    assert len(cases) == 30, f"Expected 30, got {len(cases)}"

    with open(PROJECT_ROOT / "eval/dataset_150_gold.jsonl", "r", encoding="utf-8") as f:
        existing_utts = {json.loads(line)["user_utterance"] for line in f if line.strip()}
    with open(PROJECT_ROOT / "eval/hidden_states.json", "r", encoding="utf-8") as f:
        hidden_states = json.load(f)["states"]

    seen_ids = set()
    seen_utts = set()
    counts_by_sub: Dict[str, int] = {}

    for c in cases:
        cid = c["case_id"]
        utt = c["user_utterance"]
        assert cid not in seen_ids, f"Duplicate id: {cid}"
        assert utt not in seen_utts, f"Duplicate utt: {cid}"
        assert utt not in existing_utts, f"Overlap with 150 set: {cid}"
        seen_ids.add(cid)
        seen_utts.add(utt)
        counts_by_sub[c["subtype"]] = counts_by_sub.get(c["subtype"], 0) + 1

        gold = c["gold_json"]
        cat = c["category"]
        bs = load_base_state_by_id(c["base_instance_id"])

        if cat == "AMBIGUOUS":
            assert normalize_clarification_flag(gold) is True
            assert len(gold.get("clarification_questions", [])) >= 1
            assert len(gold.get("operations", [])) == 0
            c["expected_l1_pass"] = True
            c["expected_l2_pass"] = True
            c["expected_l3_status"] = "SKIPPED"
            print(f"[OK] {cid} ({c['subtype']}) -> AMBIGUOUS clarification")
            continue

        l1_ok, l1_errs = validate_layer1_schema(gold)
        assert l1_ok, f"{cid} L1 fail: {l1_errs}"
        l2_ok, next_bs, l2_errs, _ = apply_and_validate_layer2(copy.deepcopy(bs), gold)
        assert l2_ok, f"{cid} L2 fail: {l2_errs}"
        sol_bs = solve_fjsp_kitting(next_bs, time_limit_sec=5.0, enable_kitting=True)

        if cat == "CONFLICT":
            assert sol_bs["status"] == "INFEASIBLE", f"{cid} expected INFEASIBLE, got {sol_bs['status']}"
            assert len(sol_bs.get("conflict_core") or []) > 0, f"{cid} empty conflict_core"
            c["expected_l1_pass"] = True
            c["expected_l2_pass"] = True
            c["expected_l3_status"] = "INFEASIBLE"
            core_cids = [x["cid"] for x in sol_bs["conflict_core"]]
            print(f"[OK] {cid} ({c['subtype']}) -> INFEASIBLE core={core_cids}")
        else:
            assert sol_bs["status"] in {"OPTIMAL", "FEASIBLE"}, f"{cid} base status={sol_bs['status']}"
            aud_b = audit_schedule(next_bs, sol_bs["schedule"], enable_kitting=True)
            assert aud_b["feasible"] and aud_b["violation_count"] == 0, f"{cid} base audit fail: {aud_b}"

            hid = c["hidden_instance_id"]
            assert hid in hidden_states, f"{cid} missing hidden state {hid}"
            hs = hidden_states[hid]
            l2_hok, next_hs, l2_herrs, _ = apply_and_validate_layer2(copy.deepcopy(hs), gold)
            assert l2_hok, f"{cid} hidden L2 fail: {l2_herrs}"
            sol_hs = solve_fjsp_kitting(next_hs, time_limit_sec=5.0, enable_kitting=True)
            assert sol_hs["status"] in {"OPTIMAL", "FEASIBLE"}, f"{cid} hidden status={sol_hs['status']}"
            aud_h = audit_schedule(next_hs, sol_hs["schedule"], enable_kitting=True)
            assert aud_h["feasible"] and aud_h["violation_count"] == 0, f"{cid} hidden audit fail: {aud_h}"

            c["expected_l1_pass"] = True
            c["expected_l2_pass"] = True
            c["expected_l3_status"] = "OPTIMAL_OR_FEASIBLE"
            print(f"[OK] {cid} ({c['subtype']}) -> base={sol_bs['objective_value']:.0f}, hidden={sol_hs['objective_value']:.0f} (0 viols)")

    out_jsonl = PROJECT_ROOT / "eval/dataset_30_hard.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary_lines = [
        "# Hard 30 Benchmark Summary (`eval/dataset_30_hard.jsonl`)",
        "",
        "- Total cases: **30** (`HARD_001`–`HARD_030`)",
        f"- Subtype breakdown: `{json.dumps(counts_by_sub, ensure_ascii=False)}`",
        "- All 25 executable cases (`H1`+`H2`+`H3`) verified `OPTIMAL/FEASIBLE` with `0` audit violations on BOTH `base_state` and `hidden_state`.",
        "- All 3 `H4_HIDDEN_CONFLICT` cases verified L1+L2 pass and L3 CP-SAT `INFEASIBLE` with non-empty `conflict_core`.",
        "- All 2 `H4_AMBIGUOUS_PREF` cases verified `clarification_needed=True`.",
        "",
    ]
    (PROJECT_ROOT / "eval/dataset_30_hard_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print("ALL_30_HARD_CASES_VERIFIED_OK:", counts_by_sub)
    return 0


if __name__ == "__main__":
    raise SystemExit(verify_and_write())
