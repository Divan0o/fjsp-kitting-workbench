# -*- coding: utf-8 -*-
"""
FastAPI backend for the Human-LLM Collaborative FJSP with Material Kitting Workbench.
Hosts all REST endpoints (/api/state, /api/parse_and_solve, /api/relax, /api/epsilon,
/api/perturb, /api/pareto, /api/reset) and serves built React static assets from frontend/dist.
"""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .llm_parser import (
    RETRYABLE_L2_CODES,
    _ensure_unique_cids,
    build_explanation,
    parse_natural_language,
    repair_payload,
)
from .models import (
    apply_and_validate_layer2,
    compute_conservation_summary,
    validate_layer1_schema,
)
from .sample_data import SCENARIO_PRESETS, get_base_instance
from .solver import (
    HAS_ORTOOLS,
    compute_pareto_frontier,
    solve_fjsp_kitting,
    solve_pure_llm_contrast,
)


class ParseAndSolveRequest(BaseModel):
    text: str = ""
    llm_config: Optional[Dict[str, Any]] = None
    reset_first: bool = False
    mode: Optional[str] = None  # human_in_loop | pure_solver | pure_llm
    structured_payload: Optional[Dict[str, Any]] = None
    max_retries: int = 3


class RelaxRequest(BaseModel):
    action_id: Optional[str] = None
    type: str
    cid: Optional[str] = None
    new_ub: Optional[int] = None


class EpsilonRequest(BaseModel):
    mode: str = "EPSILON_CONSTRAINT"
    alpha: int = 1
    beta: int = 2
    makespan_ub: Optional[int] = None


class PerturbRequest(BaseModel):
    kind: str  # MACHINE_UNAVAILABLE_ADD | MACHINE_UNAVAILABLE_REMOVE | MATERIAL_BATCH_UPDATE
    machine_id: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    cid: Optional[str] = None
    material_id: Optional[str] = None
    batch_id: Optional[int] = None
    new_arrival_time: Optional[int] = None
    new_quantity: Optional[int] = None


def _brief_errors(errors: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [
        {
            "cid": str(e.get("cid", "-")),
            "code": str(e.get("code", "")),
            "message": str(e.get("message", "")),
        }
        for e in errors
    ]


class WorkbenchSession:
    def __init__(self) -> None:
        self._lock = RLock()
        self.engine_available = "ortools_cpsat" if HAS_ORTOOLS else "builtin_fallback"
        self.req_counter = 1
        self.cid_counter = 1
        self.collab_mode = "human_in_loop"
        self.max_retries = 3
        self.retry_trace: List[Dict[str, Any]] = []
        self.state = get_base_instance()
        self.baseline = solve_fjsp_kitting(self.state)
        self.solution = deepcopy(self.baseline)
        self.conservation = compute_conservation_summary(self.state)
        self.pareto_points = compute_pareto_frontier(self.state)
        self.parser_mode = "baseline"
        self.warning: Optional[str] = None
        self.last_json: Dict[str, Any] = {
            "request_id": "REQ-000",
            "intent_summary": "初始基线算例 MK01-Kit-6x5 精确排程",
            "clarification_needed": [],
            "operations": [],
        }
        self.validation: Dict[str, Any] = {
            "layer1": {"status": "pass", "errors": []},
            "layer2": {"status": "pass", "errors": []},
            "layer3": {"status": "pass", "conflict_core": [], "relaxation_options": []},
        }
        self.explanation = (
            f"【初始基线就绪 · {self.baseline['status']}】引擎 {self.engine_available} 已求得基线解："
            f"Cmax = {self.baseline['makespan']}，加权总拖期 = {self.baseline['weighted_tardiness']}，"
            f"耗时 {self.baseline['solve_time_ms']} ms。可输入自然语言指令、点击预设场景或直接在右侧 2D 车间沙盘上扰动。"
        )
        self.history: List[Dict[str, Any]] = []

    def _existing_cids(self) -> Set[str]:
        cids: Set[str] = set()
        for key in ("machine_unavailable", "hard_deadlines", "kitting_priorities", "assignment_rules"):
            for item in self.state.get(key, []):
                if item.get("cid"):
                    cids.add(item["cid"])
        for m_info in self.state.get("materials", {}).values():
            for b in m_info.get("batches", []):
                if b.get("updated_cid"):
                    cids.add(b["updated_cid"])
        return cids

    def _next_cid(self) -> str:
        used = self._existing_cids()
        while f"C{self.cid_counter}" in used:
            self.cid_counter += 1
        c = f"C{self.cid_counter}"
        self.cid_counter += 1
        return c

    def _next_req_id(self) -> str:
        rid = f"REQ-{self.req_counter:03d}"
        self.req_counter += 1
        return rid

    def _record_history(self, source: str, summary: str, status: str) -> None:
        self.history.insert(0, {
            "id": len(self.history) + 1,
            "time": datetime.now().strftime("%H:%M:%S"),
            "source": source,
            "summary": summary,
            "status": status,
            "makespan": self.solution.get("makespan"),
            "weighted_tardiness": self.solution.get("weighted_tardiness"),
        })
        self.history = self.history[:30]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "engine_available": self.engine_available,
                "collab_mode": self.collab_mode,
                "parser_mode": self.parser_mode,
                "max_retries": self.max_retries,
                "retry_trace": self.retry_trace,
                "state": self.state,
                "baseline": self.baseline,
                "solution": self.solution,
                "conservation": self.conservation,
                "last_json": self.last_json,
                "validation": self.validation,
                "explanation": self.explanation,
                "warning": self.warning,
                "presets": SCENARIO_PRESETS,
                "history": self.history,
                "pareto_points": self.pareto_points,
            }

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self.collab_mode = "human_in_loop"
            self.retry_trace = []
            self.state = get_base_instance()
            self.solution = deepcopy(self.baseline)
            self.conservation = compute_conservation_summary(self.state)
            self.pareto_points = compute_pareto_frontier(self.state)
            self.parser_mode = "baseline"
            self.warning = None
            self.cid_counter = 1
            self.last_json = {
                "request_id": self._next_req_id(),
                "intent_summary": "一键重置恢复初始基线排程",
                "clarification_needed": [],
                "operations": [],
            }
            self.validation = {
                "layer1": {"status": "pass", "errors": []},
                "layer2": {"status": "pass", "errors": []},
                "layer3": {"status": "pass", "conflict_core": [], "relaxation_options": []},
            }
            self.explanation = (
                f"【已重置基线 · {self.baseline['status']}】恢复 MK01-Kit-6x5 初始车间状态："
                f"Cmax = {self.baseline['makespan']}，加权总拖期 = {self.baseline['weighted_tardiness']}。"
            )
            self._record_history("重置", "恢复初始基线排程", self.solution["status"])
            return self.snapshot()

    def _precheck(self, payload: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        """Pure Layer 1 + Layer 2 pre-check without mutating self.state."""
        l1_ok, l1_errors = validate_layer1_schema(payload)
        if not l1_ok:
            return "FAIL_L1", l1_errors
        l2_ok, _, l2_errors, _ = apply_and_validate_layer2(self.state, payload)
        if not l2_ok:
            if any(e.get("code") in RETRYABLE_L2_CODES for e in l2_errors):
                return "FAIL_L2_TRANSLATION", l2_errors
            if all(e.get("code") == "MATERIAL_DEFICIT" for e in l2_errors):
                return "HANDOFF_L2_DEFICIT", l2_errors
            return "FAIL_L2_TRANSLATION", l2_errors
        return "PASS", []

    def _resolve_with_retries(
        self,
        text: str,
        payload: Dict[str, Any],
        initial_source: str,
        llm_cfg: Optional[Dict[str, Any]],
        allow_llm: bool,
        max_retries: int,
    ) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]]]:
        curr_payload = payload
        curr_source = initial_source
        status, errs = self._precheck(curr_payload)
        trace: List[Dict[str, Any]] = [
            {
                "round": 1,
                "source": initial_source,
                "status": status,
                "errors": _brief_errors(errs),
                "fixed_summary": "",
            }
        ]

        repairs_done = 0
        while status in ("FAIL_L1", "FAIL_L2_TRANSLATION") and repairs_done < max_retries:
            repairs_done += 1
            new_payload, rep_src, fixes = repair_payload(
                text,
                curr_payload,
                errs,
                self.state,
                llm_cfg=llm_cfg,
                allow_llm_api=allow_llm,
            )
            _ensure_unique_cids(
                new_payload,
                cid_start=self.cid_counter,
                existing_cids=self._existing_cids(),
            )
            prev_ops_sig = json.dumps(curr_payload.get("operations", []), sort_keys=True, ensure_ascii=False)
            new_ops_sig = json.dumps(new_payload.get("operations", []), sort_keys=True, ensure_ascii=False)
            if prev_ops_sig == new_ops_sig:
                break

            curr_payload = new_payload
            curr_source = rep_src
            status, errs = self._precheck(curr_payload)
            trace.append(
                {
                    "round": len(trace) + 1,
                    "source": rep_src,
                    "status": status,
                    "errors": _brief_errors(errs),
                    "fixed_summary": "；".join(fixes),
                }
            )

        return curr_payload, curr_source, trace

    def _run_pipeline_with_payload(
        self,
        payload: Dict[str, Any],
        source_label: str,
        parser_mode: str,
        warning: Optional[str] = None,
        retry_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        self.last_json = payload
        self.parser_mode = parser_mode
        self.warning = warning
        trace = list(retry_trace) if retry_trace is not None else []

        if payload.get("clarification_needed") and not payload.get("operations"):
            self.validation = {
                "layer1": {"status": "pending", "errors": []},
                "layer2": {"status": "skipped", "errors": []},
                "layer3": {"status": "skipped", "conflict_core": [], "relaxation_options": []},
            }
            self.retry_trace = trace
            self.explanation = build_explanation(
                self.baseline,
                self.solution,
                payload,
                [],
                collab_mode=self.collab_mode,
                state=self.state,
                retry_trace=trace,
            )
            return self.snapshot()

        if self.collab_mode == "pure_llm":
            try:
                _, next_state, _, _ = apply_and_validate_layer2(self.state, payload)
                self.state = next_state
            except Exception:
                # Malformed JSON must not corrupt current shop state
                pass
            self.conservation = compute_conservation_summary(self.state)
            self.solution = solve_pure_llm_contrast(self.state)
            self.validation = {
                "layer1": {"status": "bypassed", "errors": []},
                "layer2": {"status": "bypassed", "errors": []},
                "layer3": {"status": "bypassed", "conflict_core": [], "relaxation_options": []},
            }
            self.retry_trace = trace
            self.explanation = build_explanation(
                self.baseline,
                self.solution,
                payload,
                [],
                collab_mode="pure_llm",
                state=self.state,
                retry_trace=trace,
            )
            self._record_history(source_label, payload.get("intent_summary", source_label), self.solution["status"])
            return self.snapshot()

        # Layer 1: Schema check
        l1_ok, l1_errors = validate_layer1_schema(payload)
        if not l1_ok:
            self.validation = {
                "layer1": {"status": "fail", "errors": l1_errors},
                "layer2": {"status": "skipped", "errors": []},
                "layer3": {"status": "skipped", "conflict_core": [], "relaxation_options": []},
            }
            if retry_trace is not None:
                trace.append(
                    {
                        "round": len(trace) + 1,
                        "source": "layer1_gate",
                        "status": "HANDOFF_EXHAUSTED",
                        "errors": _brief_errors(l1_errors),
                        "fixed_summary": "Schema 校验未通过，交由人工修正",
                    }
                )
            self.retry_trace = trace
            self.explanation = build_explanation(
                self.baseline,
                self.solution,
                payload,
                [],
                layer1_errors=l1_errors,
                collab_mode=self.collab_mode,
                state=self.state,
                retry_trace=trace,
            )
            self._record_history(source_label, payload.get("intent_summary", source_label), "BLOCKED_LAYER1")
            return self.snapshot()

        # Layer 2: Entity & global material conservation check
        l2_ok, next_state, l2_errors, conservation = apply_and_validate_layer2(self.state, payload)
        if not l2_ok:
            only_deficit = all(e.get("code") == "MATERIAL_DEFICIT" for e in l2_errors)
            if only_deficit:
                self.state = next_state
                self.conservation = conservation
                self.solution = {
                    "status": "BLOCKED_LAYER2",
                    "engine": self.engine_available,
                    "solve_time_ms": 0.0,
                    "makespan": None,
                    "weighted_tardiness": None,
                    "schedule": [],
                    "job_metrics": [],
                    "batch_usage": {},
                    "conflict_core": [],
                    "relaxation_options": [],
                    "audit": {
                        "feasible": False,
                        "violation_count": len(l2_errors),
                        "violations": [{"type": e["code"], "message": e["message"]} for e in l2_errors],
                    },
                }
                self.pareto_points = []
            self.validation = {
                "layer1": {"status": "pass", "errors": []},
                "layer2": {"status": "fail", "errors": l2_errors},
                "layer3": {"status": "skipped", "conflict_core": [], "relaxation_options": []},
            }
            if retry_trace is not None:
                if only_deficit:
                    if not trace or trace[-1].get("status") != "HANDOFF_L2_DEFICIT":
                        trace.append(
                            {
                                "round": len(trace) + 1,
                                "source": "layer2_gate",
                                "status": "HANDOFF_L2_DEFICIT",
                                "errors": _brief_errors(l2_errors),
                                "fixed_summary": "全局物料守恒缺口，交由调度员补料或取消非急单",
                            }
                        )
                else:
                    trace.append(
                        {
                            "round": len(trace) + 1,
                            "source": "layer2_gate",
                            "status": "HANDOFF_EXHAUSTED",
                            "errors": _brief_errors(l2_errors),
                            "fixed_summary": "第 2 层领域实体校验未通过，交由人工修正",
                        }
                    )
            self.retry_trace = trace
            self.explanation = build_explanation(
                self.baseline,
                self.solution,
                payload,
                l2_errors,
                collab_mode=self.collab_mode,
                state=self.state,
                retry_trace=trace,
            )
            self._record_history(source_label, payload.get("intent_summary", source_label), "BLOCKED_LAYER2")
            return self.snapshot()

        # Layer 3: Exact CP-SAT optimization & Assumptions conflict localization
        self.state = next_state
        self.conservation = conservation
        sol = solve_fjsp_kitting(self.state)
        self.solution = sol
        if sol["status"] in ("OPTIMAL", "FEASIBLE"):
            self.validation = {
                "layer1": {"status": "pass", "errors": []},
                "layer2": {"status": "pass", "errors": []},
                "layer3": {"status": "pass", "conflict_core": [], "relaxation_options": []},
            }
            self.pareto_points = compute_pareto_frontier(self.state)
            if retry_trace is not None:
                trace.append(
                    {
                        "round": len(trace) + 1,
                        "source": "cp_sat_solver",
                        "status": f"SOLVED_{sol['status']}",
                        "errors": [],
                        "fixed_summary": f"Cmax={sol['makespan']}, WT={sol['weighted_tardiness']}",
                    }
                )
        else:
            self.validation = {
                "layer1": {"status": "pass", "errors": []},
                "layer2": {"status": "pass", "errors": []},
                "layer3": {
                    "status": "fail",
                    "conflict_core": sol.get("conflict_core", []),
                    "relaxation_options": sol.get("relaxation_options", []),
                },
            }
            self.pareto_points = []
            if retry_trace is not None:
                trace.append(
                    {
                        "round": len(trace) + 1,
                        "source": "cp_sat_assumptions",
                        "status": "HANDOFF_L3_INFEASIBLE",
                        "errors": [
                            {
                                "cid": str(c.get("cid", "-")),
                                "code": str(c.get("kind", "")),
                                "message": str(c.get("desc", "")),
                            }
                            for c in sol.get("conflict_core", [])
                        ],
                        "fixed_summary": "物理无解业务冲突，禁止模型改写需求，交调度员一键松弛",
                    }
                )

        self.retry_trace = trace
        self.explanation = build_explanation(
            self.baseline,
            sol,
            payload,
            [],
            collab_mode=self.collab_mode,
            state=self.state,
            retry_trace=trace,
        )
        self._record_history(source_label, payload.get("intent_summary", source_label), sol["status"])
        return self.snapshot()

    def parse_and_solve(self, req: ParseAndSolveRequest) -> Dict[str, Any]:
        with self._lock:
            eff_max_retries = max(1, min(5, int(req.max_retries or 3)))
            self.max_retries = eff_max_retries

            if req.reset_first:
                self.state = get_base_instance()
                self.cid_counter = 1
            if req.mode in ("human_in_loop", "pure_solver", "pure_llm"):
                self.collab_mode = req.mode

            text = (req.text or "").strip()
            if not text and req.structured_payload is None:
                self.retry_trace = []
                payload = {
                    "request_id": self._next_req_id(),
                    "intent_summary": f"切换求解模式为 {self.collab_mode}",
                    "clarification_needed": [],
                    "operations": [],
                }
                return self._run_pipeline_with_payload(payload, "模式切换", self.parser_mode)

            if req.structured_payload is not None:
                payload = deepcopy(req.structured_payload)
                payload.setdefault("request_id", self._next_req_id())
                payload.setdefault("intent_summary", "手工编辑结构化 JSON 提交")
                payload.setdefault("clarification_needed", [])
                _ensure_unique_cids(payload, cid_start=self.cid_counter, existing_cids=self._existing_cids())
                for op in payload.get("operations", []):
                    if isinstance(op, dict):
                        cid = str(op.get("cid", ""))
                        if cid.startswith("C") and cid[1:].isdigit():
                            self.cid_counter = max(self.cid_counter, int(cid[1:]) + 1)
                if self.collab_mode == "pure_llm":
                    manual_trace = [
                        {
                            "round": 1,
                            "source": "pure_llm_bypass",
                            "status": "BYPASSED",
                            "errors": [],
                            "fixed_summary": "纯大模型对照模式：跳过自纠错与三层校验",
                        }
                    ]
                else:
                    status, errs = self._precheck(payload)
                    manual_trace = [
                        {
                            "round": 1,
                            "source": "manual_json",
                            "status": status,
                            "errors": _brief_errors(errs),
                            "fixed_summary": "",
                        }
                    ]
                return self._run_pipeline_with_payload(
                    payload,
                    "手工JSON",
                    "manual_json",
                    retry_trace=manual_trace,
                )

            allow_llm = self.collab_mode != "pure_solver"
            existing = self._existing_cids()
            parsed, p_mode, warn = parse_natural_language(
                text,
                self.state,
                self.req_counter,
                llm_cfg=req.llm_config,
                cid_start=self.cid_counter,
                existing_cids=existing,
                allow_llm_api=allow_llm,
            )
            self.req_counter += 1

            if self.collab_mode == "pure_llm":
                trace = [
                    {
                        "round": 1,
                        "source": "pure_llm_bypass",
                        "status": "BYPASSED",
                        "errors": [],
                        "fixed_summary": "纯大模型对照模式：跳过自纠错与三层校验",
                    }
                ]
                final_payload, final_mode = parsed, p_mode
            else:
                final_payload, final_mode, trace = self._resolve_with_retries(
                    text,
                    parsed,
                    p_mode,
                    req.llm_config,
                    allow_llm,
                    eff_max_retries,
                )

            for op in final_payload.get("operations", []):
                if isinstance(op, dict):
                    cid = str(op.get("cid", ""))
                    if cid.startswith("C") and cid[1:].isdigit():
                        self.cid_counter = max(self.cid_counter, int(cid[1:]) + 1)

            source_label = (
                "纯求解器"
                if self.collab_mode == "pure_solver"
                else ("纯LLM对照" if self.collab_mode == "pure_llm" else "自然语言")
            )
            return self._run_pipeline_with_payload(
                final_payload,
                source_label,
                final_mode,
                warning=warn,
                retry_trace=trace,
            )

    def relax(self, req: RelaxRequest) -> Dict[str, Any]:
        with self._lock:
            self.retry_trace = []
            rtype = req.type
            cid = req.cid
            desc = ""
            if rtype == "DROP_HARD_DEADLINE":
                self.state["hard_deadlines"] = [x for x in self.state["hard_deadlines"] if x.get("cid") != cid]
                desc = f"松弛硬交期 {cid}（转为软交期计入加权拖期）"
            elif rtype == "DROP_KITTING_PRIORITY":
                self.state["kitting_priorities"] = [x for x in self.state["kitting_priorities"] if x.get("cid") != cid]
                desc = f"释放现货批次锁定 {cid}，改由 CP-SAT 自动分配"
            elif rtype == "DROP_MACHINE_UNAVAILABLE":
                self.state["machine_unavailable"] = [x for x in self.state["machine_unavailable"] if x.get("cid") != cid]
                desc = f"延后/取消设备检修窗口 {cid}"
            elif rtype == "DROP_ASSIGNMENT_RULE":
                self.state["assignment_rules"] = [x for x in self.state["assignment_rules"] if x.get("cid") != cid]
                desc = f"撤销设备指派规则 {cid}"
            elif rtype == "RAISE_EPSILON":
                old_ub = self.state["objective"].get("makespan_ub") or 40
                new_ub = int(req.new_ub if req.new_ub is not None else old_ub + 10)
                self.state["objective"]["makespan_ub"] = new_ub
                desc = f"放宽 ε-约束完工上限至 Cmax <= {new_ub}"
            elif rtype == "DROP_ALL_DYNAMIC":
                self.state["hard_deadlines"] = []
                self.state["kitting_priorities"] = []
                self.state["machine_unavailable"] = []
                self.state["assignment_rules"] = []
                self.state["objective"] = {"mode": "WEIGHTED_SUM", "alpha": 1, "beta": 2, "makespan_ub": None}
                desc = "清空全部动态冲突约束"
            else:
                raise HTTPException(status_code=400, detail=f"未知松弛操作类型: {rtype}")

            payload = {
                "request_id": self._next_req_id(),
                "intent_summary": f"人工松弛决策：{desc}",
                "clarification_needed": [],
                "operations": [],
                "relaxation_applied": {"type": rtype, "cid": cid, "new_ub": req.new_ub},
            }
            return self._run_pipeline_with_payload(payload, "冲突松弛", "human_relaxation")

    def update_epsilon(self, req: EpsilonRequest) -> Dict[str, Any]:
        with self._lock:
            self.retry_trace = []
            mode = req.mode if req.mode in ("WEIGHTED_SUM", "EPSILON_CONSTRAINT") else "WEIGHTED_SUM"
            op: Dict[str, Any] = {
                "cid": self._next_cid(),
                "op_type": "OBJECTIVE_OR_EPSILON_UPDATE",
                "mode": mode,
                "alpha": max(0, int(req.alpha)),
                "beta": max(0, int(req.beta)),
                "upper_bound": int(req.makespan_ub) if req.makespan_ub is not None else None,
            }
            if mode == "WEIGHTED_SUM":
                self.state["objective"]["makespan_ub"] = None
            summary = (
                f"ε-约束切换：Cmax ≤ {op['upper_bound']} 下最小化加权总拖期"
                if mode == "EPSILON_CONSTRAINT"
                else f"双目标加权和：α={op['alpha']}·Cmax + β={op['beta']}·ΣwᵢTᵢ"
            )
            payload = {
                "request_id": self._next_req_id(),
                "intent_summary": summary,
                "clarification_needed": [],
                "operations": [op],
            }
            return self._run_pipeline_with_payload(payload, "目标权衡", "interactive_control")

    def perturb(self, req: PerturbRequest) -> Dict[str, Any]:
        with self._lock:
            self.retry_trace = []
            if req.kind == "MACHINE_UNAVAILABLE_ADD":
                if not req.machine_id or req.start is None or req.end is None:
                    raise HTTPException(status_code=400, detail="缺少 machine_id/start/end")
                op = {
                    "cid": self._next_cid(),
                    "op_type": "MACHINE_UNAVAILABLE",
                    "machine_id": req.machine_id,
                    "start": int(req.start),
                    "end": int(req.end),
                }
                payload = {
                    "request_id": self._next_req_id(),
                    "intent_summary": f"沙盘交互：注入设备 {req.machine_id} 检修 [{req.start}, {req.end}]",
                    "clarification_needed": [],
                    "operations": [op],
                }
                return self._run_pipeline_with_payload(payload, "沙盘扰动", "sandbox_interaction")

            if req.kind == "MACHINE_UNAVAILABLE_REMOVE":
                if req.cid:
                    self.state["machine_unavailable"] = [
                        u for u in self.state["machine_unavailable"] if u.get("cid") != req.cid
                    ]
                    msg = f"沙盘交互：清除设备检修窗口 {req.cid}"
                elif req.machine_id:
                    self.state["machine_unavailable"] = [
                        u for u in self.state["machine_unavailable"] if u.get("machine") != req.machine_id
                    ]
                    msg = f"沙盘交互：清除设备 {req.machine_id} 全部检修窗口"
                else:
                    raise HTTPException(status_code=400, detail="缺少 cid 或 machine_id")
                payload = {
                    "request_id": self._next_req_id(),
                    "intent_summary": msg,
                    "clarification_needed": [],
                    "operations": [],
                }
                return self._run_pipeline_with_payload(payload, "沙盘恢复", "sandbox_interaction")

            if req.kind == "MATERIAL_BATCH_UPDATE":
                if not req.material_id or req.batch_id is None:
                    raise HTTPException(status_code=400, detail="缺少 material_id 或 batch_id")
                op = {
                    "cid": self._next_cid(),
                    "op_type": "MATERIAL_SUPPLY_UPDATE",
                    "material_id": req.material_id,
                    "batch_id": int(req.batch_id),
                    "new_arrival_time": int(req.new_arrival_time) if req.new_arrival_time is not None else None,
                    "new_quantity": int(req.new_quantity) if req.new_quantity is not None else None,
                }
                parts = []
                if op["new_arrival_time"] is not None:
                    parts.append(f"到货 t={op['new_arrival_time']}")
                if op["new_quantity"] is not None:
                    parts.append(f"数量={op['new_quantity']}")
                payload = {
                    "request_id": self._next_req_id(),
                    "intent_summary": f"沙盘交互：调整 {req.material_id}-b{req.batch_id}（{'，'.join(parts)}）",
                    "clarification_needed": [],
                    "operations": [op],
                }
                return self._run_pipeline_with_payload(payload, "沙盘调料", "sandbox_interaction")

            raise HTTPException(status_code=400, detail=f"不支持的扰动类型: {req.kind}")

    def get_pareto(self) -> List[Dict[str, Any]]:
        with self._lock:
            self.pareto_points = compute_pareto_frontier(self.state)
            return self.pareto_points


session = WorkbenchSession()

app = FastAPI(
    title="考虑物料齐套约束的大语言模型人机协同柔性作业车间调度工作台",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/state")
def api_get_state() -> JSONResponse:
    return JSONResponse(session.snapshot())


@app.post("/api/parse_and_solve")
def api_parse_and_solve(req: ParseAndSolveRequest) -> JSONResponse:
    return JSONResponse(session.parse_and_solve(req))


@app.post("/api/relax")
def api_relax(req: RelaxRequest) -> JSONResponse:
    return JSONResponse(session.relax(req))


@app.post("/api/epsilon")
def api_epsilon(req: EpsilonRequest) -> JSONResponse:
    return JSONResponse(session.update_epsilon(req))


@app.post("/api/perturb")
def api_perturb(req: PerturbRequest) -> JSONResponse:
    return JSONResponse(session.perturb(req))


@app.get("/api/pareto")
def api_pareto() -> JSONResponse:
    return JSONResponse({"points": session.get_pareto()})


@app.post("/api/reset")
def api_reset() -> JSONResponse:
    return JSONResponse(session.reset())


# Static frontend hosting (built React + Vite bundle)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(
        {
            "status": "backend_ready",
            "engine_available": session.engine_available,
            "message": "前端尚未构建，请运行 cd frontend && npm run build",
        }
    )


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    candidate = FRONTEND_DIST / full_path
    if candidate.is_file():
        return FileResponse(str(candidate))
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Frontend bundle not built")
