Sources coord/SPEC.md §1, RAG and classifier result JSON, test_runs.jsonl, and rag_grading.csv. Split held-out test.

| id | spec_text | status | value |
| --- | --- | --- | --- |
| rag_hit4 | Hit@4 ≥ 16/19 | pending (freeze) |  |
| rag_refusals | correct refusals ≥ 6/7 | pending (freeze) |  |
| rag_false_refusals | false refusals ≤ 2/19 | pending (freeze) |  |
| rag_graded_correct | ≥ 70 % of answers graded correct | pending (freeze) |  |
| rag_invented_numbers | 0 invented numbers | pending (freeze) |  |
| rag_citations | 100 % valid citations | pending (freeze) |  |
| clf_beats_baselines | beats every baseline | pending (freeze) |  |
| clf_oos_recall | `out_of_scope` recall ≥ 0.90 | pending (freeze) |  |
| quant_test_once | evaluated once on the 2025 test split | pending (freeze) |  |
