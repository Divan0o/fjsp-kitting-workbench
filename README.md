# FJSP-Kitting Neuro-Symbolic Collaborative Scheduling Workbench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24918440.svg)](https://doi.org/10.5281/zenodo.24918440)

> Language: **English** | [简体中文](README_zh.md) | [Preprint (Zenodo DOI)](https://doi.org/10.5281/zenodo.24918440)

**Collaborative Flexible Job Shop Scheduling with Multi-Material Kitting Constraints via Large Language Models and Constraint Programming (OR-Tools CP-SAT)**

An end-to-end neuro-symbolic scheduling framework, reproducible benchmark suite, and interactive 12-column web workbench that decouples natural-language disturbance formalization (LLMs) from exact bi-objective optimization and infeasibility diagnosis (OR-Tools CP-SAT).

## Key Highlights

- **Multi-Material BOM Kitting & Shared-Batch CP-SAT Model (VI-CP-SAT)**:
  - Couples operation-level multi-material BOM conservation, shared-batch inventory contention, and staged arrival hard constraints into a bi-objective FJSP model minimizing Makespan and Total Weighted Tardiness.
  - Embeds two valid inequality families (VI-1 remaining tail bounds and VI-2 workshop load / staged arrival bounds), compressing the 60 s average optimality gap across MK01-MK10 from 66.17% to 38.88% (-27.28 pp) and lowering the mean weighted objective to 524.7 (+79.18% vs FIFO, +73.33% vs SPT, +15.36% vs Simulated Annealing, +86.17% vs MILP, and +48.03% vs post-hoc shifting across 9/10 instances).
  - Independent post-hoc mathematical auditor guarantees 0 hard-constraint violations on all delivered schedules.

- **7-Operation Structured JSON + L1-L3 Deterministic Guardrails + DRAGO Anti-Degradation**:
  - L1: Schema, enum, and integer-domain validation with per-constraint cid tracing.
  - L2: Entity existence, routing validity, and global material conservation pre-check.
  - L3: Two-phase CP-SAT Assumptions minimal conflict core extraction, separating recoverable translation errors (local repair with DRAGO rollback) from physical business conflicts requiring human-in-the-loop relaxation.

- **Multi-Model Empirical Benchmark (540 Real API Runs + 3-Round Schedule-Space Repair Baseline)**:
  - 150 standard + 30 high-noise colloquial Chinese shop-floor cases with 12 hidden state variants evaluated on deepseek-chat, qwen4-max, and qwen4-35b-a3b.
  - Direct LLM scheduling incurs 100.00% hard-constraint violations (18.43-26.70 violations/case). Even with **3 rounds of auditor-guided schedule-space repair**, feasibility only reaches **20.69% (deepseek-chat, +257.3% objective degradation, 30.2s, ~1.07M tokens)**, **26.67% (qwen4-max, +56.1% degradation, 74.1s, ~1.05M tokens)**, and **0.00% (qwen4-35b-a3b, 43.4s, ~1.13M tokens)**.
  - By contrast, moving repair into **constraint space (L1-L3 JSON + CP-SAT)** achieves **100.00% feasibility (0.00% violations)** in **4.8–6.4 s** using **~9–10x fewer tokens (~107k–115k)**, up to 98.00% / 93.33% Exact Match (98.96% / 99.37% field-level F1) on deepseek-chat, and verified self-repair + 3 DRAGO rollback protections on qwen4-35b-a3b.

## Empirical Results Overview

### 1. Solver & Valid Inequality Comparison (MK01-MK10, 60 s Limit)

![Solver Comparison](experiments/paper_ready_v2/figures/fig1_solver_comparison_v2.png)

### 2. Multi-Model Guardrail Ablation & Colloquial Hard-Set Evaluation

![Multi-Model Ablation](experiments/paper_ready_v2/figures/fig4_llm_multimodel_convergence_v2.png)

### 3. Human-in-the-Loop Conflict Core Diagnosis & Relaxation (Scenario S3)

![Case Study S3](experiments/paper_ready_v2/figures/fig5_case_study_gantt_v2.png)

## Repository Structure

- backend/: Core CP-SAT (VI-1/VI-2), baselines (FIFO/SPT/SA/MILP), L1-L3 guardrails, FastAPI backend
- frontend/: React + Vite 12-column Swiss Industrial Grid UI + 2D shop-floor sandbox
- benchmarks/: Brandimarte MK01-MK10 .fjs files & multi-material BOM kitting JSON suite (seed=42)
- eval/: 150-case standard + 30-case colloquial hard benchmark & 12 hidden workshop state variants
- experiments/: Reproducible raw solver results, publication tables, and 300 DPI figures
- scripts/: End-to-end verification, benchmark, multi-model evaluation, and plotting scripts
- start.sh: One-command local workbench launcher (http://127.0.0.1:8766)

## Citation

If you find this benchmark, solver model, or guardrail framework useful in your research, please cite the preprint:

```bibtex
@misc{fjsp_kitting_2026,
  title        = {Collaborative Flexible Job Shop Scheduling with Multi-Material Kitting Constraints via Large Language Models and Constraint Programming},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24918440},
  url          = {https://doi.org/10.5281/zenodo.24918440}
}
```

## License

Released under the MIT License (see LICENSE).
