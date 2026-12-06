# Hard 30 Benchmark Summary (`eval/dataset_30_hard.jsonl`)

- Total cases: **30** (`HARD_001`–`HARD_030`)
- Subtype breakdown: `{"H1_ALIAS_COLLOQUIAL": 8, "H2_INVERTED_MULTI_OP": 10, "H3_PROCESS_OBJ_TRAP": 7, "H4_HIDDEN_CONFLICT": 3, "H4_AMBIGUOUS_PREF": 2}`
- All 25 executable cases (`H1`+`H2`+`H3`) verified `OPTIMAL/FEASIBLE` with `0` audit violations on BOTH `base_state` and `hidden_state`.
- All 3 `H4_HIDDEN_CONFLICT` cases verified L1+L2 pass and L3 CP-SAT `INFEASIBLE` with non-empty `conflict_core`.
- All 2 `H4_AMBIGUOUS_PREF` cases verified `clarification_needed=True`.
