# Table 4: Pure-LLM vs Guardrail Ablation

| Model | Arm | Cases | EM (%) | Field F1 (%) | Kit F1 (%) | Dual-State (%) | C1 L2 (%) | C2 L3 (%) | C3 Clarify (%) | Audit Viol (%) | Mean Viols |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-chat | Pure-LLM Direct | 30 | - | - | - | 0.0 (feasible%) | - | - | - | 100.0 | 18.433 |
| deepseek-chat | 1-Shot No-Repair | 150 | 98.0 | 98.96 | 99.81 | 100.0 | 100.0 | 0.0 | 90.0 | 0.67 | 0.007 |
| deepseek-chat | L1+L2 Repair Only | 150 | 98.0 | 98.96 | 99.81 | 100.0 | 100.0 | 0.0 | 90.0 | 0.67 | 0.007 |
| deepseek-chat | Full L1-L3 Closed-Loop | 150 | 98.0 | 98.96 | 99.81 | 100.0 | 100.0 | 80.0 | 90.0 | 2.0 | 0.02 |
