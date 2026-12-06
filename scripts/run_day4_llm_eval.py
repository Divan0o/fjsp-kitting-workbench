"""Day 4 Real-LLM & 3-Layer Guardrail Ablation Evaluation Runner.

Produces Thesis Chapter 4/5 outputs in `--output-dir` (default: experiments/day4_llm):
- table3_model_comparison.{csv,md}
- table4_guardrail_ablation.{csv,md}
- repair_convergence.json
- eval_summary.json

Supports:
- Any OpenAI-compatible chat completions endpoint via `--models-config` or CLI flags
- Disk caching under `{output_dir}/cache/{model_name}/{case_id}.json` + `_gold_solver_cache.json`
  for zero-duplicate-billing resume
- Deterministic `--mock-smoke` mode (15 stratified cases x 2 simulated models) with no API key
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import certifi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.eval_metrics import (
    aggregate_arm_metrics,
    compute_exact_match,
    compute_field_counts,
    evaluate_dual_state_consistency,
    load_base_state_by_id,
    normalize_clarification_flag,
    run_three_layer_guardrail_check,
)
from backend.llm_parser import _build_context_brief
from backend.models import apply_and_validate_layer2, validate_layer1_schema
from backend.solver import audit_schedule, solve_pure_llm_contrast

TRANSLATION_SYSTEM_PROMPT = """你是离散制造车间多物料齐套 FJSP 智能调度系统的“自然语言约束转译器”。
你的任务是将车间调度员的中文需求精确转译为严格符合 Schema 的 JSON 对象，严禁输出任何 Markdown 代码块以外的解释文本。

只允许返回以下顶层结构：
{
  "clarification_needed": false,
  "clarification_questions": [],
  "operations": [ ... ]
}

规则：
1. 若需求关键参数缺失、存在歧义或指代不明（如只说“提前一点”“某批晚到但没说物料/批次/时刻”“那台机器停一下”），不要猜测数值，必须设置：
   "clarification_needed": true，并在 "clarification_questions" 中给出具体追问列表，"operations": []。
2. 允许的 7 类原子操作 op_type 与精确字段定义（字段名必须一字不差）：
   - DUE_DATE_OR_PRIORITY_UPDATE:
     {"cid": "C1", "op_type": "DUE_DATE_OR_PRIORITY_UPDATE", "job_id": "J1", "due_date": 26, "weight": 4, "is_hard_deadline": false}
     （due_date 与 weight 为 int|null；is_hard_deadline 为必填 bool，默认 false，仅当明确要求“硬交期/死交期/绝不能晚于”时设为 true）
   - MATERIAL_SUPPLY_UPDATE:
     {"cid": "C1", "op_type": "MATERIAL_SUPPLY_UPDATE", "material_id": "R1", "batch_id": 1, "new_arrival_time": 16, "new_quantity": null}
     （batch_id 为 int；new_arrival_time 与 new_quantity 为 int|null，未提及则填 null）
   - KITTING_PRIORITY_ALLOCATION:
     {"cid": "C1", "op_type": "KITTING_PRIORITY_ALLOCATION", "job_id": "J1", "op_id": 1, "material_id": "R2", "target_batch_id": 1, "mode": "RESERVE_FULL"}
     （op_id、target_batch_id 为 int；mode 固定为 "RESERVE_FULL"）
   - MACHINE_UNAVAILABLE:
     {"cid": "C1", "op_type": "MACHINE_UNAVAILABLE", "machine_id": "M1", "start": 6, "end": 11}
     （start、end 为 int）
   - MACHINE_ASSIGNMENT_RULE:
     {"cid": "C1", "op_type": "MACHINE_ASSIGNMENT_RULE", "job_id": "J1", "op_id": 3, "machine_id": "M4", "mode": "FORCE"}
     （op_id 为 int；mode 仅允许 "FORCE" 或 "FORBID"）
   - OBJECTIVE_OR_EPSILON_UPDATE:
     {"cid": "C1", "op_type": "OBJECTIVE_OR_EPSILON_UPDATE", "mode": "WEIGHTED_SUM", "alpha": 1, "beta": 2, "upper_bound": null}
     （mode 仅允许 "WEIGHTED_SUM" 或 "EPSILON_CONSTRAINT"；alpha、beta、upper_bound 为 int|null；切换 EPSILON_CONSTRAINT 若未指定权重，保持 "alpha": 1, "beta": 2）
   - RUSH_ORDER_INSERT:
     {"cid": "C1", "op_type": "RUSH_ORDER_INSERT", "job_id": "J7", "name": "紧急插单-J7", "due_date": 28, "weight": 3, "operations": [{"op_id": 1, "name": "急单首序加工", "machines": {"M1": 5}, "bom": {"R1": 2}}]}
     （due_date、weight、op_id 为 int；machines 与 bom 映射值均为 int）
3. 每个原子操作必须带有唯一 cid（如 "C1", "C2"），不得引用上下文不存在的工件/设备/物料/批次。

输出示例（同时覆盖默认 is_hard_deadline 与 KITTING_PRIORITY_ALLOCATION 写法）：
{
  "clarification_needed": false,
  "clarification_questions": [],
  "operations": [
    {"cid": "C1", "op_type": "DUE_DATE_OR_PRIORITY_UPDATE", "job_id": "J1", "due_date": 26, "weight": 4, "is_hard_deadline": false},
    {"cid": "C2", "op_type": "KITTING_PRIORITY_ALLOCATION", "job_id": "J1", "op_id": 1, "material_id": "R2", "target_batch_id": 1, "mode": "RESERVE_FULL"}
  ]
}
"""

PURE_LLM_SYSTEM_PROMPT = """你是生产排程求解器。请直接根据车间当前完整 JSON 状态，计算满足：
(1) 工序顺序约束、(2) 同机无重叠及设备检修停机避让、(3) 多物料齐套时间与累计供需守恒
的可行排程，只输出 JSON（字段名必须严格一致，allocations 中的 material_id / batch_id / qty 与 machine 均不得缺失）：
{"schedule": [{"job_id": "J1", "op_id": 1, "machine": "M1", "start": 0, "end": 5, "allocations": [{"material_id": "R1", "batch_id": 0, "qty": 2}]}]}"""


def load_dotenv_if_present(env_path: Path) -> List[str]:
    """Load `KEY=VALUE` pairs from `.env` into `os.environ` if currently unset/empty.

    Returns loaded key names only; NEVER prints or logs secret values.
    """
    loaded_keys: List[str] = []
    if not env_path.exists() or not env_path.is_file():
        return loaded_keys
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        if not os.environ.get(key, "").strip():
            os.environ[key] = val
            loaded_keys.append(key)
    return loaded_keys


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def sanitize_pure_llm_schedule(raw_schedule: Any) -> Tuple[List[Dict[str, Any]], int]:
    """Validate and clean raw Pure-LLM schedule entries before calling `audit_schedule`."""
    if not isinstance(raw_schedule, list):
        return [], 1

    clean_schedule: List[Dict[str, Any]] = []
    format_violations = 0
    for item in raw_schedule:
        if not isinstance(item, dict):
            format_violations += 1
            continue
        job_id = item.get("job_id")
        op_id = item.get("op_id")
        machine = item.get("machine")
        start = item.get("start")
        end = item.get("end")
        if (
            not isinstance(job_id, str)
            or not job_id.strip()
            or not _is_strict_int(op_id)
            or not isinstance(machine, str)
            or not machine.strip()
            or not _is_strict_int(start)
            or not _is_strict_int(end)
        ):
            format_violations += 1
            continue

        raw_allocs = item.get("allocations")
        clean_allocs: List[Dict[str, Any]] = []
        if raw_allocs is None:
            clean_allocs = []
        elif not isinstance(raw_allocs, list):
            format_violations += 1
        else:
            for alloc in raw_allocs:
                if not isinstance(alloc, dict):
                    format_violations += 1
                    continue
                mat_id = alloc.get("material_id")
                batch_id = alloc.get("batch_id")
                qty = alloc.get("qty")
                if (
                    not isinstance(mat_id, str)
                    or not mat_id.strip()
                    or not _is_strict_int(batch_id)
                    or not _is_strict_int(qty)
                ):
                    format_violations += 1
                    continue
                clean_allocs.append(
                    {
                        "material_id": mat_id.strip(),
                        "batch_id": int(batch_id),
                        "qty": int(qty),
                    }
                )

        clean_schedule.append(
            {
                "job_id": job_id.strip(),
                "op_id": int(op_id),
                "machine": machine.strip(),
                "start": int(start),
                "end": int(end),
                "allocations": clean_allocs,
            }
        )
    return clean_schedule, format_violations


def _build_ssl_ctx() -> ssl.SSLContext:
    for ca in (certifi.where(), "/etc/ssl/cert.pem"):
        if ca and os.path.exists(ca):
            try:
                return ssl.create_default_context(cafile=ca)
            except Exception:
                pass
    return ssl.create_default_context()


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strip markdown fences and parse first JSON object from LLM text."""
    if not raw_text:
        return None
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        try:
            parsed = json.loads(text[first : last + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def call_openai_compatible(
    model_cfg: Dict[str, Any],
    messages: List[Dict[str, str]],
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Call an OpenAI-compatible `/chat/completions` endpoint with retry/backoff."""
    base_url = str(model_cfg["base_url"]).rstrip("/")
    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    api_key_env = str(model_cfg.get("api_key_env", ""))
    api_key = os.environ.get(api_key_env, "").strip() if api_key_env else ""
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")

    body = {
        "model": model_cfg["model_id"],
        "temperature": float(model_cfg.get("temperature", 0.0)),
        "messages": messages,
    }
    extra_body = model_cfg.get("extra_body")
    if isinstance(extra_body, dict):
        body.update(extra_body)
    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout_sec = float(model_cfg.get("timeout_sec", 60))
    ssl_ctx = _build_ssl_ctx()

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                resp_text = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            data = json.loads(resp_text)
            choice = (data.get("choices") or [{}])[0]
            content = ((choice.get("message") or {}).get("content")) or ""
            usage = data.get("usage") or {}
            return {
                "content": content,
                "latency_ms": elapsed_ms,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
                "from_api": True,
            }
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(f"HTTP {exc.code} calling {model_cfg['name']}: {err_body[:300]}") from exc
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Error calling {model_cfg['name']}: {exc}") from exc
    raise RuntimeError(f"Failed calling {model_cfg['name']}: {last_err}")


def inspect_l1_l2(
    state: Dict[str, Any], payload: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Run L1 schema + L2 semantic validation and classify error severity for repair loop."""
    if not isinstance(payload, dict):
        return {
            "l1_pass": False,
            "l2_pass": False,
            "error_count": 1,
            "has_deficit": False,
            "failed_cids": [],
            "errors": [{"cid": "ROOT", "code": "INVALID_JSON", "message": "Output is not a valid JSON object"}],
            "next_state": None,
        }
    if normalize_clarification_flag(payload):
        return {
            "l1_pass": True,
            "l2_pass": True,
            "error_count": 0,
            "has_deficit": False,
            "failed_cids": [],
            "errors": [],
            "next_state": copy.deepcopy(state),
        }

    l1_ok, l1_errors = validate_layer1_schema(payload)
    if not l1_ok:
        failed_cids = sorted({str(e.get("cid", "ROOT")) for e in l1_errors})
        return {
            "l1_pass": False,
            "l2_pass": False,
            "error_count": len(l1_errors),
            "has_deficit": False,
            "failed_cids": failed_cids,
            "errors": l1_errors,
            "next_state": None,
        }

    l2_ok, next_state, l2_errors, _ = apply_and_validate_layer2(copy.deepcopy(state), payload)
    has_deficit = any(e.get("code") == "MATERIAL_DEFICIT" for e in l2_errors)
    failed_cids = sorted({str(e.get("cid", "GLOBAL")) for e in l2_errors})
    return {
        "l1_pass": True,
        "l2_pass": l2_ok,
        "error_count": len(l2_errors),
        "has_deficit": has_deficit,
        "failed_cids": failed_cids,
        "errors": l2_errors,
        "next_state": next_state if l2_ok else None,
    }


def _mock_corrupt_payload(
    gold_payload: Dict[str, Any], mode: str
) -> Dict[str, Any]:
    """Deterministically inject controlled translation defects for --mock-smoke."""
    broken = copy.deepcopy(gold_payload)
    ops = broken.get("operations") or []
    if not ops or not isinstance(ops[0], dict):
        # For clarification or empty ops, corrupt clarification flag in weak mode.
        if mode == "miss_clarification":
            return {"clarification_needed": False, "clarification_questions": [], "operations": []}
        return broken

    op0 = ops[0]
    if mode == "bad_machine":
        if "machine_id" in op0:
            op0["machine_id"] = "M99"
        elif "job_id" in op0:
            op0["job_id"] = "J999"
        elif "material_id" in op0:
            op0["material_id"] = "R99"
        else:
            op0["op_type"] = "INVALID_OP_TYPE"
    elif mode == "bad_material":
        if "material_id" in op0:
            op0["material_id"] = "R99"
        elif "job_id" in op0:
            op0["job_id"] = "J999"
        elif "machine_id" in op0:
            op0["machine_id"] = "M99"
        else:
            op0["mode"] = "BAD_MODE"
    elif mode == "worsen_error":
        # Introduce 2 simultaneous errors for DRAGO rollback verification.
        broken["operations"] = [
            {"cid": "C1", "op_type": "MACHINE_UNAVAILABLE", "machine_id": "M99", "start": 20, "end": 5},
            {"cid": "C2", "op_type": "MATERIAL_SUPPLY_UPDATE", "material_id": "R99", "batch_id": 99, "arrival": -5},
        ]
    return broken


class MockLLMResponder:
    """Deterministic simulator for `--mock-smoke` testing L1/L2 repair + DRAGO rollback."""

    def __init__(self, model_name: str, rollback_case_id: str) -> None:
        self.model_name = model_name
        self.rollback_case_id = rollback_case_id
        self.calls_made = 0

    def initial_predict(self, case: Dict[str, Any], index: int) -> Dict[str, Any]:
        self.calls_made += 1
        gold = copy.deepcopy(case["gold_json"])
        cid = case["case_id"]
        if self.model_name == "mock-strong-llm":
            # Inject recoverable 1-round errors on every 4th A/B case + clean rollback demo on 1 case.
            if cid == self.rollback_case_id:
                pred = _mock_corrupt_payload(gold, "bad_machine")
                lat = 210.0
            elif case["category"] in {"SINGLE", "COMPOSITE"} and index % 4 == 1:
                pred = _mock_corrupt_payload(gold, "bad_material")
                lat = 195.0
            else:
                pred = gold
                lat = 180.0
        else:
            # mock-weak-llm: frequent errors, misses C3 clarification occasionally, partial multi-round fix
            if case["category"] == "AMBIGUOUS":
                pred = _mock_corrupt_payload(gold, "miss_clarification")
                lat = 165.0
            elif index % 2 == 0:
                pred = _mock_corrupt_payload(gold, "bad_machine")
                lat = 175.0
            elif index % 5 == 3:
                pred = _mock_corrupt_payload(gold, "bad_material")
                lat = 170.0
            else:
                pred = gold
                lat = 160.0
        return {
            "content": json.dumps(pred, ensure_ascii=False),
            "latency_ms": lat,
            "prompt_tokens": 320,
            "completion_tokens": 110,
            "total_tokens": 430,
            "from_api": True,
        }

    def repair_predict(self, case: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
        self.calls_made += 1
        gold = copy.deepcopy(case["gold_json"])
        cid = case["case_id"]
        if self.model_name == "mock-strong-llm":
            # On the designated rollback case: round 1 degrades (DRAGO triggers rollback),
            # or recovers on round 2 in closed-loop.
            if cid == self.rollback_case_id and round_idx == 1:
                pred = _mock_corrupt_payload(gold, "worsen_error")
            else:
                pred = gold
            lat = 190.0
        else:
            # mock-weak-llm fails to recover some bad_machine cases until round 3 or stays broken
            if round_idx == 1:
                pred = _mock_corrupt_payload(gold, "worsen_error") if cid == self.rollback_case_id else _mock_corrupt_payload(gold, "bad_material")
            elif round_idx == 2 and hash(cid) % 3 == 0:
                pred = _mock_corrupt_payload(gold, "bad_machine")
            else:
                pred = gold if hash(cid) % 4 != 1 else _mock_corrupt_payload(gold, "bad_machine")
            lat = 175.0
        return {
            "content": json.dumps(pred, ensure_ascii=False),
            "latency_ms": lat,
            "prompt_tokens": 410,
            "completion_tokens": 115,
            "total_tokens": 525,
            "from_api": True,
        }


def select_stratified_cases(
    cases: List[Dict[str, Any]],
    limit: Optional[int],
    mock_smoke: bool,
) -> List[Dict[str, Any]]:
    """Select all 150 cases, or a deterministic stratified subset."""
    if mock_smoke and limit is None:
        target_counts = {
            "SINGLE": 5,
            "COMPOSITE": 5,
            "DEFICIT": 2,
            "CONFLICT": 2,
            "AMBIGUOUS": 1,
        }
    elif limit is None or limit >= len(cases):
        return list(cases)
    else:
        # Proportional stratified allocation totaling `limit`.
        base_ratios = [
            ("SINGLE", 60),
            ("COMPOSITE", 60),
            ("DEFICIT", 10),
            ("CONFLICT", 10),
            ("AMBIGUOUS", 10),
        ]
        target_counts = {}
        allocated = 0
        for cat, weight in base_ratios:
            cnt = max(1, round(limit * weight / 150.0)) if limit >= 5 else 0
            target_counts[cat] = cnt
            allocated += cnt
        while allocated > limit:
            largest = max(target_counts, key=lambda k: target_counts[k])
            target_counts[largest] -= 1
            allocated -= 1
        while allocated < limit:
            target_counts["SINGLE"] += 1
            allocated += 1

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)

    picked: List[Dict[str, Any]] = []
    for cat in ("SINGLE", "COMPOSITE", "DEFICIT", "CONFLICT", "AMBIGUOUS"):
        pool = by_cat.get(cat, [])
        k = target_counts.get(cat, 0)
        if k <= 0:
            continue
        if k >= len(pool):
            picked.extend(pool)
        else:
            step = len(pool) / k
            for i in range(k):
                picked.append(pool[int(i * step)])
    return picked


def _build_initial_prompt(case: Dict[str, Any], base_state: Dict[str, Any]) -> List[Dict[str, str]]:
    brief = _build_context_brief(base_state)
    user_msg = (
        f"当前车间状态摘要 ({case['base_instance_id']}):\n"
        f"{json.dumps(brief, ensure_ascii=False)}\n\n"
        f"调度员口语需求：\n{case['user_utterance']}\n\n"
        "请只输出严格 JSON："
    )
    return [
        {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _build_repair_prompt(
    case: Dict[str, Any],
    base_state: Dict[str, Any],
    prev_payload: Optional[Dict[str, Any]],
    failed_cids: List[str],
    errors: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    brief = _build_context_brief(base_state)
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
        {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def run_case_with_cache(
    case: Dict[str, Any],
    idx: int,
    base_state: Dict[str, Any],
    model_cfg: Dict[str, Any],
    cache_dir: Path,
    max_repair_rounds: int,
    mock_responder: Optional[MockLLMResponder],
    api_failures: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], bool, int]:
    """Run (or load cached) initial + repair trajectory for one case and model."""
    cache_file = cache_dir / f"{case['case_id']}.json"
    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            return json.load(f), True, 0

    calls_here = 0
    # Round 0
    if mock_responder is not None:
        resp0 = mock_responder.initial_predict(case, idx)
        calls_here += 1
    else:
        try:
            resp0 = call_openai_compatible(model_cfg, _build_initial_prompt(case, base_state))
            calls_here += 1
        except Exception as exc:
            err_msg = str(exc)[:300]
            if api_failures is not None:
                api_failures.append(
                    {"model": model_cfg["name"], "case_id": case["case_id"], "stage": "translation_round_0", "error": err_msg}
                )
            empty_round = {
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
                "rounds_standard": [empty_round],
                "rounds_drago": [copy.deepcopy(empty_round)],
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

    # Unrolled repair loop for L1+L2 Repair Only (no DRAGO rollback)
    curr_std = pred0
    curr_std_check = check0
    # Unrolled repair loop for Full L1-L3 Closed-Loop (with DRAGO anti-degradation)
    best_drago = pred0
    best_drago_check = check0
    had_repair_api_failure = False

    for r_idx in range(1, max_repair_rounds + 1):
        need_std = (not curr_std_check["l1_pass"] or not curr_std_check["l2_pass"]) and not curr_std_check["has_deficit"]
        need_drago = (not best_drago_check["l1_pass"] or not best_drago_check["l2_pass"]) and not best_drago_check["has_deficit"]
        if not need_std and not need_drago:
            break

        # Reuse single LLM call when trajectories match on the error state
        target_payload = best_drago if need_drago else curr_std
        target_check = best_drago_check if need_drago else curr_std_check

        if mock_responder is not None:
            r_resp = mock_responder.repair_predict(case, r_idx)
            calls_here += 1
        else:
            try:
                r_resp = call_openai_compatible(
                    model_cfg,
                    _build_repair_prompt(
                        case, base_state, target_payload, target_check["failed_cids"], target_check["errors"]
                    ),
                )
                calls_here += 1
            except Exception as exc:
                had_repair_api_failure = True
                if api_failures is not None:
                    api_failures.append(
                        {"model": model_cfg["name"], "case_id": case["case_id"], "stage": f"translation_round_{r_idx}", "error": str(exc)[:300]}
                    )
                break
        cand_json = extract_json_object(r_resp["content"])
        cand_check = inspect_l1_l2(base_state, cand_json)

        if need_std:
            curr_std = cand_json
            curr_std_check = cand_check
            rounds_standard.append(
                {
                    "round": r_idx,
                    "raw_content": r_resp["content"],
                    "parsed_json": cand_json,
                    "l1_pass": cand_check["l1_pass"],
                    "l2_pass": cand_check["l2_pass"],
                    "error_count": cand_check["error_count"],
                    "has_deficit": cand_check["has_deficit"],
                    "failed_cids": cand_check["failed_cids"],
                    "errors": cand_check["errors"],
                    "latency_ms": r_resp["latency_ms"],
                    "total_tokens": r_resp["total_tokens"],
                    "accepted": True,
                    "rollback_triggered": False,
                }
            )

        if need_drago:
            # DRAGO anti-degradation guard: strictly fewer errors and no new deficit
            strict_better = cand_check["error_count"] < best_drago_check["error_count"]
            no_new_deficit = (not cand_check["has_deficit"]) or best_drago_check["has_deficit"]
            accepted = strict_better and no_new_deficit
            if accepted:
                best_drago = cand_json
                best_drago_check = cand_check
            rounds_drago.append(
                {
                    "round": r_idx,
                    "raw_content": r_resp["content"],
                    "parsed_json": best_drago,
                    "candidate_error_count": cand_check["error_count"],
                    "l1_pass": best_drago_check["l1_pass"],
                    "l2_pass": best_drago_check["l2_pass"],
                    "error_count": best_drago_check["error_count"],
                    "has_deficit": best_drago_check["has_deficit"],
                    "failed_cids": best_drago_check["failed_cids"],
                    "errors": best_drago_check["errors"],
                    "latency_ms": r_resp["latency_ms"],
                    "total_tokens": r_resp["total_tokens"],
                    "accepted": accepted,
                    "rollback_triggered": not accepted,
                }
            )

    record = {
        "case_id": case["case_id"],
        "model_name": model_cfg["name"],
        "rounds_standard": rounds_standard,
        "rounds_drago": rounds_drago,
        "pure_llm_direct": None,
    }
    if not had_repair_api_failure:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
    return record, False, calls_here


def run_pure_llm_for_case(
    case: Dict[str, Any],
    base_state: Dict[str, Any],
    model_cfg: Dict[str, Any],
    cached_record: Dict[str, Any],
    cache_file: Path,
    mock_responder: Optional[MockLLMResponder],
    api_failures: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], bool, int]:
    """Run or return cached Pure-LLM Direct schedule evaluation on gold modified state."""
    if cached_record.get("pure_llm_direct") is not None:
        return cached_record["pure_llm_direct"], True, 0

    l2_ok, target_state, _, _ = apply_and_validate_layer2(copy.deepcopy(base_state), case["gold_json"])
    if not l2_ok:
        target_state = copy.deepcopy(base_state)

    if mock_responder is not None:
        mock_responder.calls_made += 1
        t0 = time.perf_counter()
        res = solve_pure_llm_contrast(target_state)
        lat = round((time.perf_counter() - t0) * 1000.0 + 140.0, 2)
        audit = res.get("audit") or {"feasible": False, "violation_count": 1}
        pure_res = {
            "case_id": case["case_id"],
            "feasible": bool(audit.get("feasible", False)),
            "violation_count": int(audit.get("violation_count", 0)),
            "makespan": res.get("makespan"),
            "weighted_tardiness": res.get("weighted_tardiness"),
            "latency_ms": lat,
            "total_tokens": 980,
        }
    else:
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
            resp = call_openai_compatible(model_cfg, prompt)
        except Exception as exc:
            err_msg = str(exc)[:300]
            if api_failures is not None:
                api_failures.append(
                    {"model": model_cfg["name"], "case_id": case["case_id"], "stage": "pure_llm_direct", "error": err_msg}
                )
            fallback_viols = max(1, len(target_state.get("jobs", [])))
            return {
                "case_id": case["case_id"],
                "feasible": False,
                "violation_count": fallback_viols,
                "format_violations": fallback_viols,
                "makespan": None,
                "weighted_tardiness": None,
                "latency_ms": 0.0,
                "total_tokens": 0,
                "api_failed": True,
            }, False, 0

        parsed = extract_json_object(resp["content"]) or {}
        clean_schedule, format_violations = sanitize_pure_llm_schedule(parsed.get("schedule"))
        if clean_schedule:
            try:
                audit = audit_schedule(target_state, clean_schedule, enable_kitting=True)
            except Exception:
                audit = {
                    "feasible": False,
                    "violation_count": max(1, len(target_state.get("jobs", []))),
                }
            total_viols = int(audit.get("violation_count", 0)) + format_violations
        else:
            total_viols = max(1, len(target_state.get("jobs", []))) + format_violations
        pure_res = {
            "case_id": case["case_id"],
            "feasible": total_viols == 0 and len(clean_schedule) > 0,
            "violation_count": total_viols,
            "format_violations": format_violations,
            "makespan": None,
            "weighted_tardiness": None,
            "latency_ms": resp["latency_ms"],
            "total_tokens": resp["total_tokens"],
        }

    cached_record["pure_llm_direct"] = pure_res
    if not cached_record.get("api_failed"):
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(cached_record, f, ensure_ascii=False, indent=2)
    return pure_res, False, 1


def score_translation_arm(
    case: Dict[str, Any],
    pred_payload: Optional[Dict[str, Any]],
    base_state: Dict[str, Any],
    hidden_state: Optional[Dict[str, Any]],
    gold_solver_cache: Dict[str, Dict[str, Any]],
    use_l3_guardrail: bool,
    solver_time_limit: float,
    latency_ms: float,
    total_tokens: int,
) -> Dict[str, Any]:
    """Compute EM, Field F1, Dual-State consistency, Boundary hits, and Audit violations for 1 arm."""
    gold_payload = case["gold_json"]
    cat = case["category"]
    em = compute_exact_match(pred_payload, gold_payload)
    cnt = compute_field_counts(pred_payload, gold_payload)

    dual_consistent = False
    boundary_hit = False
    audit_viols = 0

    if cat in {"SINGLE", "COMPOSITE"}:
        dual = evaluate_dual_state_consistency(
            case,
            pred_payload,
            base_state,
            hidden_state,
            gold_solver_cache,
            time_limit_sec=solver_time_limit,
        )
        dual_consistent = dual["dual_state_consistent"]
        base_pred = (dual.get("base") or {}).get("pred") or {}
        audit_viols = int(base_pred.get("violation_count", 1))
    elif cat == "DEFICIT":
        # Intercepted iff prediction runs L2 and flags MATERIAL_DEFICIT
        chk = inspect_l1_l2(base_state, pred_payload)
        boundary_hit = bool(chk["has_deficit"])
        audit_viols = 0 if (chk["l1_pass"] and boundary_hit) else max(1, chk["error_count"])
    elif cat == "CONFLICT":
        # Only Full L1-L3 Closed-Loop invokes L3 CP-SAT Assumptions conflict core localization
        if use_l3_guardrail:
            res = run_three_layer_guardrail_check(base_state, pred_payload, time_limit_sec=solver_time_limit)
            boundary_hit = (
                res["l1_pass"]
                and res["l2_pass"]
                and res["l3_status"] == "INFEASIBLE"
                and len(res["conflict_core"]) > 0
            )
            audit_viols = 0 if boundary_hit else max(1, res["violation_count"])
        else:
            chk = inspect_l1_l2(base_state, pred_payload)
            boundary_hit = False
            audit_viols = 0 if (chk["l1_pass"] and chk["l2_pass"]) else max(1, chk["error_count"])
    elif cat == "AMBIGUOUS":
        clar_pred = normalize_clarification_flag(pred_payload)
        boundary_hit = clar_pred
        audit_viols = 0 if clar_pred else 1

    return {
        "case_id": case["case_id"],
        "category": cat,
        "is_kitting_related": bool(case.get("is_kitting_related", False)),
        "exact_match": em,
        "tp": cnt["tp"],
        "pred_total": cnt["pred_total"],
        "gold_total": cnt["gold_total"],
        "dual_state_consistent": dual_consistent,
        "boundary_hit": boundary_hit,
        "audit_violation_count": audit_viols,
        "latency_ms": latency_ms,
        "total_tokens": total_tokens,
    }


def _write_csv_and_md(
    rows: List[Dict[str, Any]],
    columns: List[Tuple[str, str]],
    csv_path: Path,
    md_path: Path,
    title: str,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([col_key for col_key, _ in columns])
        for row in rows:
            writer.writerow([row.get(col_key, "") for col_key, _ in columns])

    lines = [f"# {title}", "", "| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col_key, "")) for col_key, _ in columns) + " |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _load_models_from_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_list = data.get("models") if isinstance(data, dict) else data
    out: List[Dict[str, Any]] = []
    for item in raw_list:
        api_env = item.get("api_key_env", "")
        if api_env and not os.environ.get(api_env, "").strip():
            print(f"[SKIP] {item['name']}: env {api_env} not set")
            continue
        out.append(item)
    return out


def load_model_configs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.mock_smoke:
        return [
            {"name": "mock-strong-llm", "base_url": "mock://strong", "api_key_env": "", "model_id": "mock-strong"},
            {"name": "mock-weak-llm", "base_url": "mock://weak", "api_key_env": "", "model_id": "mock-weak"},
        ]
    configs: List[Dict[str, Any]] = []
    if args.models_config:
        configs.extend(_load_models_from_json(Path(args.models_config)))
    if args.model_name and args.base_url and args.model_id:
        configs.append(
            {
                "name": args.model_name,
                "base_url": args.base_url,
                "api_key_env": args.api_key_env or "OPENAI_API_KEY",
                "model_id": args.model_id,
                "temperature": args.temperature,
                "timeout_sec": args.timeout_sec,
            }
        )
    if not configs and not args.models_config and not (args.model_name and args.base_url and args.model_id):
        default_cfg = PROJECT_ROOT / "eval/models_config.json"
        example_cfg = PROJECT_ROOT / "eval/models_config.example.json"
        if default_cfg.exists():
            configs.extend(_load_models_from_json(default_cfg))
        elif example_cfg.exists():
            configs.extend(_load_models_from_json(example_cfg))
        if not configs and os.environ.get("LLM_API_KEY", "").strip():
            model_id = os.environ.get("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat"
            base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").strip() or "https://api.deepseek.com/v1"
            configs.append(
                {
                    "name": model_id,
                    "base_url": base_url,
                    "api_key_env": "LLM_API_KEY",
                    "model_id": model_id,
                    "temperature": args.temperature,
                    "timeout_sec": args.timeout_sec,
                }
            )
    return configs


def main() -> int:
    load_dotenv_if_present(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Day 4 Real-LLM & 3-Layer Guardrail Evaluation")
    parser.add_argument("--models-config", type=str, default=None, help="JSON config listing models")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-sec", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=None, help="Stratified subset size")
    parser.add_argument("--pure-llm-limit", type=int, default=30, help="Cases evaluated with Pure-LLM Direct")
    parser.add_argument("--max-repair-rounds", type=int, default=3)
    parser.add_argument("--solver-time-limit", type=float, default=5.0)
    parser.add_argument("--output-dir", type=str, default="experiments/day4_llm")
    parser.add_argument("--mock-smoke", action="store_true", help="Run offline deterministic simulation (15 cases x 2 models)")
    args = parser.parse_args()

    model_configs = load_model_configs(args)
    if not model_configs:
        print("ERROR: No runnable models found. Pass --mock-smoke or set API keys for --models-config / --model-name.", file=sys.stderr)
        return 1

    with open(PROJECT_ROOT / "eval/dataset_150_gold.jsonl", "r", encoding="utf-8") as f:
        all_cases = [json.loads(line) for line in f if line.strip()]
    with open(PROJECT_ROOT / "eval/hidden_states.json", "r", encoding="utf-8") as f:
        hidden_states = json.load(f)["states"]

    selected_cases = select_stratified_cases(all_cases, args.limit, args.mock_smoke)
    pure_ab_candidates = [c for c in selected_cases if c["category"] in {"SINGLE", "COMPOSITE"}]
    pure_limit = min(args.pure_llm_limit, len(pure_ab_candidates)) if args.pure_llm_limit > 0 else 0
    pure_case_ids = {c["case_id"] for c in pure_ab_candidates[:pure_limit]}

    output_dir = PROJECT_ROOT / args.output_dir
    cache_root = output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    gold_cache_path = cache_root / "_gold_solver_cache.json"
    if gold_cache_path.exists():
        with gold_cache_path.open("r", encoding="utf-8") as f:
            gold_solver_cache: Dict[str, Dict[str, Any]] = json.load(f)
    else:
        gold_solver_cache = {}

    base_state_cache: Dict[str, Dict[str, Any]] = {}
    for c in selected_cases:
        bid = c["base_instance_id"]
        if bid not in base_state_cache:
            base_state_cache[bid] = load_base_state_by_id(bid)

    # Pick a COMPOSITE case for deterministic DRAGO rollback verification in mock-smoke
    comp_cases = [c["case_id"] for c in selected_cases if c["category"] == "COMPOSITE"]
    rollback_case_id = comp_cases[0] if comp_cases else selected_cases[0]["case_id"]

    table3_rows: List[Dict[str, Any]] = []
    table4_rows: List[Dict[str, Any]] = []
    convergence_data: Dict[str, Any] = {}
    api_failures: List[Dict[str, Any]] = []
    total_cache_hits = 0
    total_new_calls = 0

    for model_cfg in model_configs:
        m_name = model_cfg["name"]
        m_cache_dir = cache_root / m_name
        mock_resp = MockLLMResponder(m_name, rollback_case_id) if args.mock_smoke else None

        arm_1shot: List[Dict[str, Any]] = []
        arm_l12: List[Dict[str, Any]] = []
        arm_full: List[Dict[str, Any]] = []
        pure_records: List[Dict[str, Any]] = []

        # Per-round convergence tracking (Round 0..max_repair_rounds)
        conv_rounds: Dict[int, Dict[str, Any]] = {
            r: {"l1_l2_pass": 0, "exact_match": 0, "dual_state_pass": 0, "rollbacks": 0, "total_cases": len(selected_cases), "ab_cases": len(pure_ab_candidates)}
            for r in range(args.max_repair_rounds + 1)
        }

        m_cache_hits = 0
        m_new_calls = 0
        for idx, case in enumerate(selected_cases):
            b_state = base_state_cache[case["base_instance_id"]]
            h_id = case.get("hidden_instance_id")
            h_state = hidden_states.get(h_id) if h_id else None

            rec, hit, calls_case = run_case_with_cache(
                case,
                idx,
                b_state,
                model_cfg,
                m_cache_dir,
                args.max_repair_rounds,
                mock_resp,
                api_failures=api_failures,
            )
            if hit:
                m_cache_hits += 1
            m_new_calls += calls_case

            r_std = rec["rounds_standard"]
            r_drago = rec["rounds_drago"]

            # 1-Shot No-Repair (Round 0)
            p0 = r_std[0]
            arm_1shot.append(
                score_translation_arm(
                    case,
                    p0["parsed_json"],
                    b_state,
                    h_state,
                    gold_solver_cache,
                    use_l3_guardrail=False,
                    solver_time_limit=args.solver_time_limit,
                    latency_ms=p0["latency_ms"],
                    total_tokens=p0["total_tokens"],
                )
            )

            # L1+L2 Repair Only (final standard round)
            p_std = r_std[-1]
            arm_l12.append(
                score_translation_arm(
                    case,
                    p_std["parsed_json"],
                    b_state,
                    h_state,
                    gold_solver_cache,
                    use_l3_guardrail=False,
                    solver_time_limit=args.solver_time_limit,
                    latency_ms=sum(x["latency_ms"] for x in r_std),
                    total_tokens=sum(x["total_tokens"] for x in r_std),
                )
            )

            # Full L1-L3 Closed-Loop (final DRAGO round)
            p_full = r_drago[-1]
            full_score = score_translation_arm(
                case,
                p_full["parsed_json"],
                b_state,
                h_state,
                gold_solver_cache,
                use_l3_guardrail=True,
                solver_time_limit=args.solver_time_limit,
                latency_ms=sum(x["latency_ms"] for x in r_drago),
                total_tokens=sum(x["total_tokens"] for x in r_drago),
            )
            arm_full.append(full_score)

            # Update per-round convergence stats using Closed-Loop DRAGO trajectory carried forward
            for r in range(args.max_repair_rounds + 1):
                snap = r_drago[r] if r < len(r_drago) else r_drago[-1]
                if snap["l1_pass"] and snap["l2_pass"]:
                    conv_rounds[r]["l1_l2_pass"] += 1
                if compute_exact_match(snap["parsed_json"], case["gold_json"]):
                    conv_rounds[r]["exact_match"] += 1
                if r < len(r_drago) and r_drago[r].get("rollback_triggered"):
                    conv_rounds[r]["rollbacks"] += 1
                if case["category"] in {"SINGLE", "COMPOSITE"}:
                    if r == len(r_drago) - 1 or r >= len(r_drago):
                        if full_score["dual_state_consistent"]:
                            conv_rounds[r]["dual_state_pass"] += 1
                    else:
                        d_snap = evaluate_dual_state_consistency(
                            case,
                            snap["parsed_json"],
                            b_state,
                            h_state,
                            gold_solver_cache,
                            time_limit_sec=args.solver_time_limit,
                        )
                        if d_snap["dual_state_consistent"]:
                            conv_rounds[r]["dual_state_pass"] += 1

            # Pure-LLM Direct arm
            if case["case_id"] in pure_case_ids:
                pure_res, _, pure_calls = run_pure_llm_for_case(
                    case,
                    b_state,
                    model_cfg,
                    rec,
                    m_cache_dir / f"{case['case_id']}.json",
                    mock_resp,
                    api_failures=api_failures,
                )
                m_new_calls += pure_calls
                pure_records.append(pure_res)

        new_calls = mock_resp.calls_made if mock_resp is not None else m_new_calls
        total_cache_hits += m_cache_hits
        total_new_calls += new_calls

        s_1shot = aggregate_arm_metrics(arm_1shot, "1-Shot No-Repair")
        s_l12 = aggregate_arm_metrics(arm_l12, "L1+L2 Repair Only")
        s_full = aggregate_arm_metrics(arm_full, "Full L1-L3 Closed-Loop")

        # Pure-LLM summary row aligned to Table 4 columns
        if pure_records:
            p_n = len(pure_records)
            p_viol_cases = sum(1 for x in pure_records if x["violation_count"] > 0)
            p_mean_viol = round(sum(x["violation_count"] for x in pure_records) / p_n, 3)
            p_viol_rate = round((p_viol_cases / p_n) * 100.0, 2)
            p_feas_rate = round(((p_n - p_viol_cases) / p_n) * 100.0, 2)
            s_pure = {
                "model": m_name,
                "arm": "Pure-LLM Direct",
                "cases": p_n,
                "exact_match_pct": "-",
                "field_f1_pct": "-",
                "kitting_f1_pct": "-",
                "dual_state_consistency_pct": f"{p_feas_rate} (feasible%)",
                "c1_deficit_intercept_pct": "-",
                "c2_conflict_core_pct": "-",
                "c3_clarification_recall_pct": "-",
                "audit_violation_rate_pct": p_viol_rate,
                "mean_audit_violations": p_mean_viol,
            }
            table4_rows.append(s_pure)

        for arm_sum in (s_1shot, s_l12, s_full):
            row4 = dict(arm_sum)
            row4["model"] = m_name
            table4_rows.append(row4)

        row3 = dict(s_full)
        row3["model"] = m_name
        table3_rows.append(row3)

        # Format convergence stats
        convergence_data[m_name] = {
            "cache_hits": m_cache_hits,
            "new_generation_calls": new_calls,
            "rounds": [
                {
                    "round": r,
                    "l1_l2_pass_pct": round(v["l1_l2_pass"] / max(1, v["total_cases"]) * 100.0, 2),
                    "exact_match_pct": round(v["exact_match"] / max(1, v["total_cases"]) * 100.0, 2),
                    "dual_state_consistency_pct": round(v["dual_state_pass"] / max(1, v["ab_cases"]) * 100.0, 2),
                    "drago_rollbacks": v["rollbacks"],
                }
                for r, v in sorted(conv_rounds.items())
            ],
        }
        print(
            f"[{m_name}] cases={len(selected_cases)} cache_hits={m_cache_hits} "
            f"new_calls={new_calls} | Full L1-L3 EM={s_full['exact_match_pct']}% "
            f"F1={s_full['field_f1_pct']}% DualState={s_full['dual_state_consistency_pct']}% "
            f"AuditViol={s_full['audit_violation_rate_pct']}%"
        )

    # Save gold solver cache cleanly
    with gold_cache_path.open("w", encoding="utf-8") as f:
        json.dump(gold_solver_cache, f, ensure_ascii=False, indent=2)

    cols_t3 = [
        ("model", "Model"),
        ("cases", "Cases"),
        ("exact_match_pct", "EM (%)"),
        ("field_precision_pct", "Field P (%)"),
        ("field_recall_pct", "Field R (%)"),
        ("field_f1_pct", "Field F1 (%)"),
        ("kitting_em_pct", "Kit EM (%)"),
        ("kitting_f1_pct", "Kit F1 (%)"),
        ("dual_state_consistency_pct", "Dual-State (%)"),
        ("c1_deficit_intercept_pct", "C1 L2 (%)"),
        ("c2_conflict_core_pct", "C2 L3 (%)"),
        ("c3_clarification_recall_pct", "C3 Clarify (%)"),
        ("audit_violation_rate_pct", "Audit Viol (%)"),
        ("mean_audit_violations", "Mean Viols"),
        ("avg_latency_ms", "Avg ms"),
        ("total_tokens", "Tokens"),
    ]
    _write_csv_and_md(
        table3_rows,
        cols_t3,
        output_dir / "table3_model_comparison.csv",
        output_dir / "table3_model_comparison.md",
        "Table 3: Multi-Model Constraint Translation & Dual-State Consistency (Full L1-L3)",
    )

    cols_t4 = [
        ("model", "Model"),
        ("arm", "Arm"),
        ("cases", "Cases"),
        ("exact_match_pct", "EM (%)"),
        ("field_f1_pct", "Field F1 (%)"),
        ("kitting_f1_pct", "Kit F1 (%)"),
        ("dual_state_consistency_pct", "Dual-State (%)"),
        ("c1_deficit_intercept_pct", "C1 L2 (%)"),
        ("c2_conflict_core_pct", "C2 L3 (%)"),
        ("c3_clarification_recall_pct", "C3 Clarify (%)"),
        ("audit_violation_rate_pct", "Audit Viol (%)"),
        ("mean_audit_violations", "Mean Viols"),
    ]
    _write_csv_and_md(
        table4_rows,
        cols_t4,
        output_dir / "table4_guardrail_ablation.csv",
        output_dir / "table4_guardrail_ablation.md",
        "Table 4: Pure-LLM vs Guardrail Ablation",
    )

    (output_dir / "repair_convergence.json").write_text(
        json.dumps(convergence_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "mode": "mock-smoke" if args.mock_smoke else "real-llm",
        "selected_cases": len(selected_cases),
        "pure_llm_cases": len(pure_case_ids),
        "max_repair_rounds": args.max_repair_rounds,
        "solver_time_limit_sec": args.solver_time_limit,
        "total_cache_hits": total_cache_hits,
        "total_new_calls": total_new_calls,
        "api_failure_count": len(api_failures),
        "api_failures": api_failures,
        "table3": table3_rows,
        "table4": table4_rows,
        "convergence": convergence_data,
    }
    (output_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"DONE: cache_hits={total_cache_hits}, new_calls={total_new_calls}, api_failures={len(api_failures)}, outputs={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
