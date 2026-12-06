# 表 6 解空间多轮修复基线（Pure-LLM + 3-Round Auditor Repair）vs 约束空间 L1–L3 + CP-SAT（同批 30 条 A+B 可执行样本）

| 模型 | 方案 / 轮次 | 可行率 Feasible (%) | 硬约束违规率 Viol Rate (%) | 平均违规数 (条/例) | 累计平均耗时 (s) | 累计总 Tokens | 可行子集均劣化 (vs CP-SAT) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-chat | Pure-LLM Round 0 (1-Shot) | 0.00% (0/29) | 100.00% | 20.07 | 7.55 | 195651 | - |
| deepseek-chat | Schedule-Repair Round 1 | 3.45% (1/29) | 96.55% | 14.48 | 15.42 | 496627 | +363.64% |
| deepseek-chat | Schedule-Repair Round 2 | 13.79% (4/29) | 86.21% | 12.93 | 22.99 | 791108 | +259.12% |
| deepseek-chat | Schedule-Repair Round 3 | 20.69% (6/29) | 79.31% | 12.41 | 30.19 | 1071925 | +257.28% |
| deepseek-chat | **Constraint-Space L1–L3 + CP-SAT (本文)** | **100.00% (30/30)** | **0.00%** | **0.00** | **4.84** (2.29+2.55) | **106706** | **0.00%** |
| qwen4-max | Pure-LLM Round 0 (1-Shot) | 0.00% (0/30) | 100.00% | 19.43 | 18.19 | 188289 | - |
| qwen4-max | Schedule-Repair Round 1 | 20.00% (6/30) | 80.00% | 13.20 | 38.17 | 496722 | +31.63% |
| qwen4-max | Schedule-Repair Round 2 | 26.67% (8/30) | 73.33% | 9.30 | 56.08 | 776449 | +56.09% |
| qwen4-max | Schedule-Repair Round 3 | 26.67% (8/30) | 73.33% | 7.33 | 74.08 | 1048463 | +56.09% |
| qwen4-max | **Constraint-Space L1–L3 + CP-SAT (本文)** | **100.00% (30/30)** | **0.00%** | **0.00** | **6.39** (3.84+2.55) | **114572** | **0.00%** |
| qwen4-35b-a3b | Pure-LLM Round 0 (1-Shot) | 0.00% (0/30) | 100.00% | 26.77 | 12.15 | 216519 | - |
| qwen4-35b-a3b | Schedule-Repair Round 1 | 0.00% (0/30) | 100.00% | 18.80 | 22.45 | 517264 | - |
| qwen4-35b-a3b | Schedule-Repair Round 2 | 0.00% (0/30) | 100.00% | 14.80 | 32.81 | 821850 | - |
| qwen4-35b-a3b | Schedule-Repair Round 3 | 0.00% (0/30) | 100.00% | 10.70 | 43.36 | 1125178 | - |
| qwen4-35b-a3b | **Constraint-Space L1–L3 + CP-SAT (本文)** | **100.00% (30/30)** | **0.00%** | **0.00** | **5.38** (2.82+2.55) | **114973** | **0.00%** |

> 注：实验样本严格对齐 `table4_v2` 的前 30 条可执行样本（`CASE_001`–`CASE_030`，覆盖 `MK01-Kit-6x5`/`MK01`/`MK02`/`MK04`）。解空间修复在 Round 0 失败后至多进行 3 轮由 `audit_schedule` 精确报错驱动的反馈修复，任一轮违规数归零即提前停止；可行子集目标劣化以同工况 CP-SAT 求解结果为基准（无可行解则记 `-`）；Constraint-Space 耗时同时包含 LLM 约束转译耗时与 CP-SAT 精确求解耗时（`总计 = LLM转译 + CP-SAT`）。