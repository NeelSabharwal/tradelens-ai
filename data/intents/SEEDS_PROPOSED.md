# Proposed intent seeds (agent draft, for Atul to review) — T2.9 input

`seeds.proposed.csv` holds 90 draft seeds (15 per class) written by Claude Code on 4 Dec 2026 from the class
definitions in `docs/research/03_architecture_methods_deployment.md` §4 and §6.1–6.2. They were written without
reading `eval/rag_test.yaml` or any hard-set material.

T2.9 belongs to the owner and is **not done** until Atul has reviewed them. To accept:
1. Edit, replace or delete any row (keep `text,label,group_id,source`; one seed = one `group_id`).
2. Change `source` to `seed` for the rows you keep (or write your own rows with `source=seed`).
3. Save as `data/intents/seeds.csv`. The M4 generator reads only `seeds.csv`, never this draft.

Tie-break rules applied: future price / advice / non-trading topic → `out_of_scope`; how to measure or avoid bias
with no specific pattern → `backtest_methodology`; otherwise the pattern being tested, not the conditioning
variable ("momentum in volatile regimes" → `momentum_trend`).
