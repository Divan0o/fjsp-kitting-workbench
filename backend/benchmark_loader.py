# -*- coding: utf-8 -*-
"""
Brandimarte (1993) MK01–MK10 standard .fjs parser and deterministic
multi-material BOM kitting benchmark generator.

Generates instances completely isomorphic to `backend.sample_data.BASE_INSTANCE`
with reproducible seed control, shared-batch spot competition, staged arrivals,
strict global material conservation (>= 1.15x demand), and urgent/regular due dates.
"""
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "benchmarks" / "raw_fjs"
DEFAULT_OUT_DIR = PROJECT_ROOT / "benchmarks" / "mk01_mk10_kitting"
RAW_SOURCE_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/songwenas12/fjsp-drl/main/data_test/Public/Mk{idx:02d}.fjs"
)

BRANDIMARTE_SPECS: Dict[str, Tuple[int, int, int]] = {
    "MK01": (10, 6, 55),
    "MK02": (10, 6, 58),
    "MK03": (15, 8, 150),
    "MK04": (15, 8, 90),
    "MK05": (15, 4, 106),
    "MK06": (10, 15, 150),
    "MK07": (20, 5, 100),
    "MK08": (20, 10, 225),
    "MK09": (20, 10, 240),
    "MK10": (20, 15, 240),
}

MATERIAL_CATALOG: List[Dict[str, Any]] = [
    {"id": "R1", "name": "主壳体铸件", "unit": "件"},
    {"id": "R2", "name": "精密主轴组件", "unit": "套"},
    {"id": "R3", "name": "伺服控制模块", "unit": "套"},
    {"id": "R4", "name": "液压阀组模块", "unit": "套"},
    {"id": "R5", "name": "专用密封套件", "unit": "套"},
    {"id": "R6", "name": "高精度传感器", "unit": "件"},
]


def _derive_rng(seed: int, instance_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode("utf-8")).digest()
    derived = int.from_bytes(digest[:8], "big")
    return random.Random(derived)


def parse_fjs_file(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Parse a standard Brandimarte-format `.fjs` file into a structured
    job-operation-machine processing-time representation.

    Supports both 1-based (standard Brandimarte `.fjs`) and 0-based machine indices,
    normalizing output machine names to `"M1"` .. `"M{num_machines}"`.
    """
    fpath = Path(path)
    text = fpath.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty .fjs file: {fpath}")

    header_tokens = lines[0].split()
    if len(header_tokens) < 2:
        raise ValueError(f"Invalid header in {fpath}: {lines[0]!r}")

    num_jobs = int(header_tokens[0])
    num_machines = int(header_tokens[1])
    header_flex = float(header_tokens[2]) if len(header_tokens) >= 3 else None

    if len(lines) < 1 + num_jobs:
        raise ValueError(
            f"Expected {num_jobs} job lines in {fpath}, found {len(lines) - 1}"
        )

    raw_jobs: List[List[List[Tuple[int, int]]]] = []
    all_machine_indices: List[int] = []
    total_ops = 0
    total_alts = 0

    for j_idx in range(num_jobs):
        tokens = [int(tok) for tok in lines[1 + j_idx].split()]
        if not tokens:
            raise ValueError(f"Empty job row {j_idx + 1} in {fpath}")
        n_ops = tokens[0]
        pos = 1
        job_ops: List[List[Tuple[int, int]]] = []
        for o_idx in range(n_ops):
            if pos >= len(tokens):
                raise ValueError(f"Unexpected EOF at J{j_idx + 1}-O{o_idx + 1} in {fpath}")
            k = tokens[pos]
            pos += 1
            if k <= 0 or pos + 2 * k > len(tokens):
                raise ValueError(
                    f"Invalid machine count k={k} at J{j_idx + 1}-O{o_idx + 1} in {fpath}"
                )
            alts: List[Tuple[int, int]] = []
            for _ in range(k):
                m_idx = tokens[pos]
                proc = tokens[pos + 1]
                pos += 2
                if proc <= 0:
                    raise ValueError(
                        f"Non-positive duration {proc} at J{j_idx + 1}-O{o_idx + 1} in {fpath}"
                    )
                alts.append((m_idx, proc))
                all_machine_indices.append(m_idx)
            job_ops.append(alts)
            total_ops += 1
            total_alts += k
        if pos != len(tokens):
            raise ValueError(
                f"Trailing tokens on job row {j_idx + 1} in {fpath}: consumed {pos}/{len(tokens)}"
            )
        raw_jobs.append(job_ops)

    min_m_idx = min(all_machine_indices)
    zero_based = min_m_idx == 0
    offset = 1 if zero_based else 0

    machines = [f"M{i}" for i in range(1, num_machines + 1)]
    active_set = set()
    jobs: List[Dict[str, Any]] = []

    for j_idx, job_ops in enumerate(raw_jobs, start=1):
        ops_out: List[Dict[str, Any]] = []
        for o_idx, alts in enumerate(job_ops, start=1):
            mach_map: Dict[str, int] = {}
            for m_raw, proc in alts:
                m_1based = m_raw + offset
                if m_1based < 1 or m_1based > num_machines:
                    raise ValueError(
                        f"Machine index {m_raw} out of [1, {num_machines}] in {fpath}"
                    )
                m_name = f"M{m_1based}"
                active_set.add(m_name)
                mach_map[m_name] = proc
            ops_out.append({
                "op_id": o_idx,
                "machines": mach_map,
            })
        jobs.append({
            "job_id": f"J{j_idx}",
            "operations": ops_out,
        })

    avg_flex = round(total_alts / total_ops, 4) if total_ops > 0 else 0.0
    active_machines = sorted(active_set, key=lambda x: int(x[1:]))

    return {
        "source_path": str(fpath),
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "active_machines": active_machines,
        "num_operations": total_ops,
        "header_flexibility": header_flex,
        "avg_flexibility": avg_flex,
        "machines": machines,
        "jobs": jobs,
    }


def _estimate_no_kitting_cmax(raw_fjs: Dict[str, Any]) -> int:
    """
    Deterministic MWKR + Earliest-Completion-Time (ECT) constructive FJSP estimate
    without material kitting constraints, providing a realistic Cmax^0 baseline.
    """
    jobs = raw_fjs["jobs"]
    machines = raw_fjs["machines"]
    machine_free: Dict[str, int] = {m: 0 for m in machines}
    job_ops = {j["job_id"]: j["operations"] for j in jobs}
    next_idx = {j["job_id"]: 0 for j in jobs}
    pred_end = {j["job_id"]: 0 for j in jobs}

    rem_min_work: Dict[str, List[int]] = {}
    for j in jobs:
        jid = j["job_id"]
        ops = j["operations"]
        suffix = [0] * (len(ops) + 1)
        for idx in range(len(ops) - 1, -1, -1):
            suffix[idx] = suffix[idx + 1] + min(ops[idx]["machines"].values())
        rem_min_work[jid] = suffix

    total_ops = raw_fjs["num_operations"]
    for _ in range(total_ops):
        candidates = []
        for j in jobs:
            jid = j["job_id"]
            idx = next_idx[jid]
            ops = job_ops[jid]
            if idx >= len(ops):
                continue
            op = ops[idx]
            est_job = pred_end[jid]
            best_m, best_en, best_dur = None, None, None
            for m, dur in op["machines"].items():
                st = max(est_job, machine_free[m])
                en = st + dur
                if best_en is None or en < best_en or (en == best_en and dur < best_dur):
                    best_m, best_en, best_dur = m, en, dur
            # MWKR priority first, then earliest completion, then job_id tie-break
            candidates.append((-rem_min_work[jid][idx], best_en, jid, best_m, best_en))

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        _, _, chosen_jid, chosen_m, chosen_en = candidates[0]
        machine_free[chosen_m] = chosen_en
        pred_end[chosen_jid] = chosen_en
        next_idx[chosen_jid] += 1

    return max(pred_end.values(), default=0)


def _choose_material_count(num_operations: int) -> Tuple[int, int]:
    """Return (num_materials, num_shared) satisfying 4-6 materials and 60%-75% shared."""
    if num_operations <= 60:
        return 4, 3  # 75.0%
    if num_operations <= 160:
        return 5, 3  # 60.0%
    return 6, 4      # 66.7%


def generate_kitting_instance(
    raw_fjs: Dict[str, Any], instance_id: str, seed: int = 42
) -> Dict[str, Any]:
    """
    Generate a multi-material BOM kitting FJSP benchmark instance from parsed
    `.fjs` data, completely isomorphic to `backend.sample_data.BASE_INSTANCE`.
    """
    inst_key = instance_id.upper()
    rng = _derive_rng(seed, inst_key)

    num_jobs = raw_fjs["num_jobs"]
    num_machines = raw_fjs["num_machines"]
    num_ops = raw_fjs["num_operations"]
    cmax0 = _estimate_no_kitting_cmax(raw_fjs)

    n_mats, n_shared = _choose_material_count(num_ops)
    selected_catalog = MATERIAL_CATALOG[:n_mats]
    shared_flags = [True] * n_shared + [False] * (n_mats - n_shared)
    mat_ids = [item["id"] for item in selected_catalog]
    mat_weights = [2.0 if is_sh else 1.0 for is_sh in shared_flags]

    # Select mid/late kitting operations (~30% of non-first operations)
    non_first_keys: List[Tuple[str, int]] = []
    for j in raw_fjs["jobs"]:
        for o in j["operations"]:
            if o["op_id"] > 1:
                non_first_keys.append((j["job_id"], o["op_id"]))

    target_mid_kitting = round(0.30 * len(non_first_keys))
    selected_mid_ops = set(rng.sample(non_first_keys, target_mid_kitting))

    # Assign BOMs deterministically: op 1 always kits (1-2 mats, qty 1-3);
    # selected mid/late ops kit (1-2 mats, qty 1-3).
    op_boms: Dict[Tuple[str, int], Dict[str, int]] = {}
    kitting_ops_ordered: List[Tuple[str, int]] = []

    for j in raw_fjs["jobs"]:
        jid = j["job_id"]
        for o in j["operations"]:
            oid = o["op_id"]
            key = (jid, oid)
            if oid == 1 or key in selected_mid_ops:
                kitting_ops_ordered.append(key)
                n_req = 2 if rng.random() < 0.45 else 1
                chosen_mats: List[str] = []
                avail_pool = list(zip(mat_ids, mat_weights))
                for _ in range(n_req):
                    total_w = sum(w for _, w in avail_pool)
                    r = rng.uniform(0.0, total_w)
                    acc = 0.0
                    picked_idx = 0
                    for idx, (_, w) in enumerate(avail_pool):
                        acc += w
                        if acc >= r:
                            picked_idx = idx
                            break
                    picked_id, _ = avail_pool.pop(picked_idx)
                    chosen_mats.append(picked_id)
                chosen_mats.sort(key=lambda rid: int(rid[1:]))
                op_boms[key] = {rid: rng.randint(1, 3) for rid in chosen_mats}
            else:
                op_boms[key] = {}

    # Guarantee every material has >= 2 consuming ops and total demand >= 4
    for rid in mat_ids:
        used_ops = [k for k in kitting_ops_ordered if rid in op_boms[k]]
        demand_r = sum(op_boms[k][rid] for k in used_ops)
        if len(used_ops) < 2 or demand_r < 4:
            candidates = [k for k in kitting_ops_ordered if rid not in op_boms[k]]
            while (len(used_ops) < 2 or demand_r < 4) and candidates:
                pick = candidates.pop(0)
                q = 2 if demand_r + 2 >= 4 else rng.randint(2, 3)
                op_boms[pick][rid] = q
                used_ops.append(pick)
                demand_r += q

    # Generate 3-batch supply per material
    materials_out: Dict[str, Any] = {}
    for item, is_shared in zip(selected_catalog, shared_flags):
        rid = item["id"]
        demand_r = sum(bom.get(rid, 0) for bom in op_boms.values())
        if demand_r <= 1:
            raise RuntimeError(f"{inst_key} material {rid} has insufficient demand {demand_r}")

        lo0 = max(1, math.ceil(0.35 * demand_r))
        hi0 = min(demand_r - 1, math.floor(0.45 * demand_r))
        if lo0 <= hi0:
            qty0 = rng.randint(lo0, hi0)
        else:
            qty0 = max(1, min(demand_r - 1, round(0.40 * demand_r)))

        arr1 = max(1, int(round(cmax0 * rng.uniform(0.22, 0.28))))
        arr2 = max(arr1 + 2, int(round(cmax0 * rng.uniform(0.52, 0.58))))

        min_total = math.ceil(1.15 * demand_r)
        target_total = max(min_total, math.ceil(demand_r * rng.uniform(1.18, 1.28)))
        rem = max(2, target_total - qty0)
        qty1 = rem // 2
        qty2 = rem - qty1

        materials_out[rid] = {
            "name": item["name"],
            "unit": item["unit"],
            "shared": is_shared,
            "batches": [
                {"batch_id": 0, "arrival": 0, "qty": qty0},
                {"batch_id": 1, "arrival": arr1, "qty": qty1},
                {"batch_id": 2, "arrival": arr2, "qty": qty2},
            ],
        }

    # Select urgent jobs (25%-30%) and compute due dates
    n_urgent = round(num_jobs * 0.28)
    job_ids = [j["job_id"] for j in raw_fjs["jobs"]]
    urgent_set = set(rng.sample(job_ids, n_urgent))

    jobs_out: List[Dict[str, Any]] = []
    for j_idx, j in enumerate(raw_fjs["jobs"], start=1):
        jid = j["job_id"]
        is_urgent = jid in urgent_set
        weight = 3 if is_urgent else 1
        min_work = sum(min(o["machines"].values()) for o in j["operations"])
        if is_urgent:
            due_date = max(
                min_work,
                int(round(0.55 * min_work + 0.35 * cmax0 * rng.uniform(0.85, 1.05))),
            )
            j_name = f"急单-{inst_key}-订单{j_idx:02d}"
        else:
            due_date = max(
                int(round(min_work * 1.15)),
                int(round(0.50 * min_work + 0.55 * cmax0 * rng.uniform(0.90, 1.15))),
            )
            j_name = f"常规-{inst_key}-订单{j_idx:02d}"

        ops_out: List[Dict[str, Any]] = []
        for o in j["operations"]:
            oid = o["op_id"]
            bom = op_boms[(jid, oid)]
            if oid == 1:
                op_name = "首序领料加工"
            elif bom:
                op_name = f"工序{oid}(装配齐套)"
            else:
                op_name = f"工序{oid}(机加工)"
            ops_out.append({
                "op_id": oid,
                "name": op_name,
                "machines": dict(o["machines"]),
                "bom": dict(bom),
            })

        jobs_out.append({
            "job_id": jid,
            "name": j_name,
            "due_date": due_date,
            "weight": weight,
            "urgent": is_urgent,
            "operations": ops_out,
        })

    return {
        "name": f"{inst_key}-Kit-{num_jobs}x{num_machines} (Brandimarte标准多物料齐套算例)",
        "machines": list(raw_fjs["machines"]),
        "materials": materials_out,
        "jobs": jobs_out,
        "machine_unavailable": [],
        "hard_deadlines": [],
        "kitting_priorities": [],
        "assignment_rules": [],
        "objective": {
            "mode": "WEIGHTED_SUM",
            "alpha": 1,
            "beta": 2,
            "makespan_ub": None,
        },
    }


def _summarize_instance(
    instance_id: str,
    raw_fjs: Dict[str, Any],
    instance: Dict[str, Any],
    cmax0: int,
    raw_path: Path,
    json_path: Path,
) -> Dict[str, Any]:
    total_ops = sum(len(j["operations"]) for j in instance["jobs"])
    kitting_ops = sum(1 for j in instance["jobs"] for o in j["operations"] if o.get("bom"))
    first_kitting = sum(1 for j in instance["jobs"] if j["operations"][0].get("bom"))
    mid_ops = total_ops - len(instance["jobs"])
    mid_kitting = kitting_ops - first_kitting
    urgent_jobs = sum(1 for j in instance["jobs"] if j["urgent"])
    shared_mats = sum(1 for m in instance["materials"].values() if m["shared"])

    mat_stats: Dict[str, Any] = {}
    for rid, m_info in instance["materials"].items():
        demand = sum(o.get("bom", {}).get(rid, 0) for j in instance["jobs"] for o in j["operations"])
        supply = sum(b["qty"] for b in m_info["batches"])
        spot_qty = next(b["qty"] for b in m_info["batches"] if b["batch_id"] == 0)
        mat_stats[rid] = {
            "shared": m_info["shared"],
            "demand": demand,
            "supply": supply,
            "supply_ratio": round(supply / demand, 4),
            "spot_qty": spot_qty,
            "spot_coverage_pct": round(spot_qty / demand * 100.0, 2),
            "arrivals": [b["arrival"] for b in m_info["batches"]],
        }

    return {
        "instance_id": instance_id,
        "raw_fjs_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "json_file": str(json_path.relative_to(PROJECT_ROOT)),
        "num_jobs": len(instance["jobs"]),
        "num_machines": len(instance["machines"]),
        "active_machines": len(raw_fjs["active_machines"]),
        "num_operations": total_ops,
        "avg_flexibility": raw_fjs["avg_flexibility"],
        "estimated_no_kitting_cmax0": cmax0,
        "kitting_ops": kitting_ops,
        "mid_late_kitting_ops": mid_kitting,
        "mid_late_kitting_ratio": round(mid_kitting / mid_ops, 4) if mid_ops else 0.0,
        "num_materials": len(instance["materials"]),
        "num_shared_materials": shared_mats,
        "urgent_jobs": urgent_jobs,
        "urgent_ratio": round(urgent_jobs / len(instance["jobs"]), 4),
        "materials": mat_stats,
    }


def build_all_benchmarks(
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
    out_dir: Union[str, Path] = DEFAULT_OUT_DIR,
    seed: int = 42,
) -> Dict[str, Any]:
    """Parse MK01–MK10 raw .fjs files, generate kitting JSONs, and write manifest.json."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, Any]] = []
    for idx in range(1, 11):
        inst_id = f"MK{idx:02d}"
        fjs_file = raw_path / f"mk{idx:02d}.fjs"
        raw_fjs = parse_fjs_file(fjs_file)
        expected = BRANDIMARTE_SPECS[inst_id]
        actual = (raw_fjs["num_jobs"], raw_fjs["num_machines"], raw_fjs["num_operations"])
        if actual != expected:
            raise ValueError(f"{inst_id} spec mismatch: got {actual}, expected {expected}")

        cmax0 = _estimate_no_kitting_cmax(raw_fjs)
        instance = generate_kitting_instance(raw_fjs, inst_id, seed=seed)

        json_file = out_path / f"{inst_id}.json"
        json_file.write_text(
            json.dumps(instance, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summaries.append(_summarize_instance(inst_id, raw_fjs, instance, cmax0, fjs_file, json_file))

    manifest = {
        "benchmark_suite": "Brandimarte-1993-MultiMaterial-Kitting",
        "seed": seed,
        "source_template": RAW_SOURCE_URL_TEMPLATE,
        "count": len(summaries),
        "instances": summaries,
    }
    manifest_file = out_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_benchmark_instance(
    instance_id: str, out_dir: Union[str, Path] = DEFAULT_OUT_DIR
) -> Dict[str, Any]:
    """Load a pre-generated MK01–MK10 kitting instance JSON by ID."""
    inst_key = instance_id.upper()
    fpath = Path(out_dir) / f"{inst_key}.json"
    if not fpath.exists():
        raise FileNotFoundError(f"Benchmark instance not found: {fpath}")
    return json.loads(fpath.read_text(encoding="utf-8"))


if __name__ == "__main__":
    result = build_all_benchmarks()
    print(f"Generated {result['count']} Brandimarte kitting benchmarks (seed={result['seed']}):")
    for item in result["instances"]:
        print(
            f"  {item['instance_id']}: {item['num_jobs']}x{item['num_machines']} "
            f"(active={item['active_machines']}), ops={item['num_operations']}, "
            f"kit_ops={item['kitting_ops']} (mid={item['mid_late_kitting_ratio']:.1%}), "
            f"mats={item['num_materials']} (shared={item['num_shared_materials']}), "
            f"urgent={item['urgent_jobs']}/{item['num_jobs']}, Cmax0={item['estimated_no_kitting_cmax0']}"
        )
