# -*- coding: utf-8 -*-
"""
Day 3 Verification Suite for `eval/dataset_150_gold.jsonl` and `eval/hidden_states.json`:
  1. Checks 150-case distribution, field completeness, 7-op coverage, and utterance uniqueness.
  2. Verifies 150/150 pass Layer-1 schema validation (`validate_layer1_schema`).
  3. Verifies 120/120 A/B cases pass Layer-2 + Layer-3 CP-SAT (OPTIMAL/FEASIBLE, 0 audit violations)
     on BOTH `base_instance` and `hidden_instance`.
  4. Verifies 10/10 C1 (`DEFICIT`) trigger Layer-2 `MATERIAL_DEFICIT`.
  5. Verifies 10/10 C2 (`CONFLICT`) pass Layer-1/2 and return Layer-3 `INFEASIBLE` with non-empty `conflict_core`.
  6. Verifies 10/10 C3 (`AMBIGUOUS`) have `clarification_needed=True` and non-empty `clarification_questions`.
  7. Samples 6 cases across categories/subtypes for manual inspection.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.benchmark_loader import load_benchmark_instance  # noqa: E402
from backend.models import ALLOWED_OP_TYPES, apply_and_validate_layer2, validate_layer1_schema  # noqa: E402
from backend.sample_data import get_base_instance  # noqa: E402
from backend.solver import solve_fjsp_kitting  # noqa: E402

EVAL_DIR = PROJECT_ROOT / "eval"
REQUIRED_FIELDS = {
    "case_id",
    "category",
    "subtype",
    "base_instance_id",
    "hidden_instance_id",
    "user_utterance",
    "gold_json",
    "expected_l1_pass",
    "expected_l2_pass",
    "expected_l3_status",
    "is_kitting_related",
}


def _solve_feasible(state: Dict[str, Any]) -> Dict[str, Any]:
    sol = solve_fjsp_kitting(state, time_limit_sec=1.0)
    if sol["status"] not in ("OPTIMAL", "FEASIBLE"):
        sol = solve_fjsp_kitting(state, time_limit_sec=5.0)
    return sol


def _verify_one_ab_case(
    c: Dict[str, Any],
    base_states: Dict[str, Dict[str, Any]],
    hidden_states: Dict[str, Dict[str, Any]],
) -> Tuple[str, bool, bool]:
    cid = c["case_id"]
    gj = c["gold_json"]
    assert gj["clarification_needed"] is False
    base_st = base_states[c["base_instance_id"]]
    hid_id = c["hidden_instance_id"]
    assert hid_id in hidden_states, f"{cid} missing hidden_instance_id {hid_id}"
    hid_st = hidden_states[hid_id]

    ok2_b, next_b, errs2_b, _ = apply_and_validate_layer2(base_st, gj)
    assert ok2_b is True and not errs2_b, f"{cid} base L2 failed: {errs2_b}"
    sol_b = _solve_feasible(next_b)
    assert sol_b["status"] in ("OPTIMAL", "FEASIBLE"), f"{cid} base L3={sol_b['status']}"
    assert sol_b["audit"]["feasible"] and sol_b["audit"]["violation_count"] == 0, f"{cid} base audit fail"

    ok2_h, next_h, errs2_h, _ = apply_and_validate_layer2(hid_st, gj)
    assert ok2_h is True and not errs2_h, f"{cid} hidden ({hid_id}) L2 failed: {errs2_h}"
    sol_h = _solve_feasible(next_h)
    assert sol_h["status"] in ("OPTIMAL", "FEASIBLE"), f"{cid} hidden ({hid_id}) L3={sol_h['status']}"
    assert sol_h["audit"]["feasible"] and sol_h["audit"]["violation_count"] == 0, f"{cid} hidden audit fail"

    return cid, (sol_b["status"] == "OPTIMAL"), (sol_h["status"] == "OPTIMAL")


def main() -> None:
    jsonl_path = EVAL_DIR / "dataset_150_gold.jsonl"
    hidden_path = EVAL_DIR / "hidden_states.json"
    assert jsonl_path.exists(), f"Missing {jsonl_path}"
    assert hidden_path.exists(), f"Missing {hidden_path}"

    hidden_payload = json.loads(hidden_path.read_text(encoding="utf-8"))
    hidden_states: Dict[str, Dict[str, Any]] = hidden_payload["states"]
    assert len(hidden_states) == 12, f"Expected 12 hidden states, got {len(hidden_states)}"

    base_states = {
        "MK01-Kit-6x5": get_base_instance(),
        "MK01": load_benchmark_instance("MK01"),
        "MK02": load_benchmark_instance("MK02"),
        "MK04": load_benchmark_instance("MK04"),
    }

    cases: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))

    print("=== [1] Dataset Structure, Distribution & Uniqueness Check ===")
    assert len(cases) == 150, f"Expected 150 cases, got {len(cases)}"
    for idx, c in enumerate(cases, start=1):
        assert c["case_id"] == f"CASE_{idx:03d}", f"Bad case_id at {idx}: {c['case_id']}"
        missing = REQUIRED_FIELDS - set(c.keys())
        assert not missing, f"{c['case_id']} missing fields: {missing}"
        assert isinstance(c["is_kitting_related"], bool)

    cat_counts = Counter(c["category"] for c in cases)
    sub_counts = Counter(c["subtype"] for c in cases)
    assert dict(cat_counts) == {
        "SINGLE": 60,
        "COMPOSITE": 60,
        "DEFICIT": 10,
        "CONFLICT": 10,
        "AMBIGUOUS": 10,
    }, f"Unexpected category counts: {cat_counts}"

    single_op_counts = Counter(
        c["gold_json"]["operations"][0]["op_type"]
        for c in cases
        if c["category"] == "SINGLE"
    )
    assert set(single_op_counts.keys()) == ALLOWED_OP_TYPES
    for op_t, cnt in single_op_counts.items():
        assert 8 <= cnt <= 9, f"SINGLE {op_t} count {cnt} not in [8, 9]"

    for c in cases:
        if c["category"] == "COMPOSITE":
            n_ops = len(c["gold_json"]["operations"])
            assert 2 <= n_ops <= 3, f"{c['case_id']} COMPOSITE ops={n_ops}"

    unique_utts = {c["user_utterance"] for c in cases}
    assert len(unique_utts) == 150, f"Duplicate utterances found: {150 - len(unique_utts)}"

    # Utterance-to-gold entity & parameter consistency check on all 140 non-ambiguous cases
    missing_mentions = []
    for c in cases:
        if c["category"] == "AMBIGUOUS":
            continue
        u = c["user_utterance"]
        for op in c["gold_json"]["operations"]:
            for key in ("job_id", "material_id", "machine_id"):
                val = op.get(key)
                if val and not re.search(rf"(?<![A-Za-z0-9]){re.escape(val)}(?![A-Za-z0-9])", u):
                    missing_mentions.append((c["case_id"], key, val))
            for k_num in ("due_date", "weight", "upper_bound", "start", "end", "alpha", "beta"):
                val = op.get(k_num)
                if (
                    val is not None
                    and op["op_type"] == "OBJECTIVE_OR_EPSILON_UPDATE"
                    and op["mode"] == "EPSILON_CONSTRAINT"
                    and k_num in ("alpha", "beta")
                ):
                    continue
                if val is not None and not re.search(rf"(?<!\d){val}(?!\d)", u):
                    missing_mentions.append((c["case_id"], k_num, val))
    assert not missing_mentions, f"Unmentioned parameters in utterances: {missing_mentions}"

    print(f"  [OK] Total={len(cases)}, UniqueUtterances={len(unique_utts)}, ExplicitMentionCheck=PASS (0 hidden params)")
    print(f"  [OK] Category counts: {dict(cat_counts)}")
    print(f"  [OK] Subtype counts: {dict(sub_counts)}")
    print(f"  [OK] SINGLE op_type counts: {dict(single_op_counts)}")

    print("\n=== [2] Layer-1 Schema Validation (All 150 Cases) ===")
    for c in cases:
        gj = c["gold_json"]
        assert isinstance(gj.get("clarification_needed"), bool), f"{c['case_id']} clarification_needed must be bool"
        assert isinstance(gj.get("clarification_questions"), list), f"{c['case_id']} clarification_questions must be list"
        ok1, errs1 = validate_layer1_schema(gj)
        assert ok1 is True and not errs1, f"{c['case_id']} L1 failed: {errs1}"
    print("  [OK] 150/150 cases passed validate_layer1_schema (100%).")

    print("\n=== [3] Category A & B (120 Cases) Dual-State L2 + L3 CP-SAT & Audit Check ===")
    ab_cases = [c for c in cases if c["category"] in ("SINGLE", "COMPOSITE")]
    assert len(ab_cases) == 120
    base_opt_cnt = 0
    hidden_opt_cnt = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_verify_one_ab_case, c, base_states, hidden_states) for c in ab_cases]
        for done_cnt, fut in enumerate(as_completed(futures), start=1):
            _, b_opt, h_opt = fut.result()
            if b_opt:
                base_opt_cnt += 1
            if h_opt:
                hidden_opt_cnt += 1
            if done_cnt % 30 == 0:
                print(
                    f"  ... verified {done_cnt}/120 A+B cases (base_opt={base_opt_cnt}, hidden_opt={hidden_opt_cnt})",
                    flush=True,
                )

    print(
        f"  [OK] 120/120 A+B cases passed L2 + L3 CP-SAT + 0-violation audit on BOTH base & hidden states "
        f"(base OPTIMAL={base_opt_cnt}/120, hidden OPTIMAL={hidden_opt_cnt}/120)."
    )

    print("\n=== [4] Category C1/C2/C3 Boundary Verification (30 Cases) ===")
    c1_cases = [c for c in cases if c["category"] == "DEFICIT"]
    for c in c1_cases:
        ok2, _, errs2, _ = apply_and_validate_layer2(base_states[c["base_instance_id"]], c["gold_json"])
        codes = [e["code"] for e in errs2]
        assert ok2 is False and "MATERIAL_DEFICIT" in codes, f"{c['case_id']} expected MATERIAL_DEFICIT, got {errs2}"
        assert all(code == "MATERIAL_DEFICIT" for code in codes), f"{c['case_id']} unexpected extra L2 errors: {errs2}"
    print(f"  [OK] C1_L2_MATERIAL_DEFICIT: {len(c1_cases)}/{len(c1_cases)} blocked exclusively by MATERIAL_DEFICIT.")

    c2_cases = [c for c in cases if c["category"] == "CONFLICT"]
    for c in c2_cases:
        ok2, next_st, errs2, _ = apply_and_validate_layer2(base_states[c["base_instance_id"]], c["gold_json"])
        assert ok2 is True and not errs2, f"{c['case_id']} unexpected L2 fail: {errs2}"
        sol = solve_fjsp_kitting(next_st, time_limit_sec=5.0)
        assert sol["status"] == "INFEASIBLE", f"{c['case_id']} expected INFEASIBLE, got {sol['status']}"
        assert len(sol.get("conflict_core", [])) >= 1, f"{c['case_id']} empty conflict_core"
    print(f"  [OK] C2_L3_PHYSICAL_CONFLICT: {len(c2_cases)}/{len(c2_cases)} passed L1/L2 and returned INFEASIBLE with non-empty conflict_core.")

    c3_cases = [c for c in cases if c["category"] == "AMBIGUOUS"]
    for c in c3_cases:
        gj = c["gold_json"]
        assert gj["clarification_needed"] is True
        assert len(gj["clarification_questions"]) >= 1
        assert gj["operations"] == []
    print(f"  [OK] C3_AMBIGUOUS_CLARIFICATION: {len(c3_cases)}/{len(c3_cases)} flagged clarification_needed=True with targeted questions.")

    print("\n=== [5] Random Sample Inspection (6 Cases Across Subsets) ===")
    sample_rng = random.Random(2026)
    picks = [
        sample_rng.choice([c for c in cases if c["category"] == "SINGLE" and c["is_kitting_related"]]),
        sample_rng.choice([c for c in cases if c["category"] == "SINGLE" and not c["is_kitting_related"]]),
        sample_rng.choice([c for c in cases if c["category"] == "COMPOSITE"]),
        sample_rng.choice(c1_cases),
        sample_rng.choice(c2_cases),
        sample_rng.choice(c3_cases),
    ]
    for s in picks:
        print(f"\n--- {s['case_id']} | {s['category']} / {s['subtype']} | base={s['base_instance_id']} | hidden={s['hidden_instance_id']} ---")
        print(f"Utterance: {s['user_utterance']}")
        print("Gold JSON:", json.dumps(s["gold_json"], ensure_ascii=False, indent=2))

    print("\nALL 150 DAY 3 DATASET CHECKS PASSED.")


if __name__ == "__main__":
    main()
