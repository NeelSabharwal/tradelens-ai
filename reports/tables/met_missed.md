Sources coord/SPEC.md §1, evaluation result JSON, test_runs.jsonl, and rag_grading_<timestamp>.csv. Split held-out test.

| id | spec_text | status | value |
| --- | --- | --- | --- |
| rag_hit4 | Hit@4 ≥ 16/19 | pending (freeze) |  |
| rag_mrr | MRR ≥ 0.75 | pending (freeze) |  |
| rag_refusals | correct refusals ≥ 6/7 | pending (freeze) |  |
| rag_false_refusals | false refusals ≤ 2/19 | pending (freeze) |  |
| rag_graded_correct | ≥ 70 % of answers graded correct | pending (freeze) |  |
| rag_invented_numbers | 0 invented numbers | pending (freeze) |  |
| rag_citations | 100 % valid citations | pending (freeze) |  |
| clf_beats_baselines | beats every baseline | pending (freeze) |  |
| clf_oos_recall | `out_of_scope` recall ≥ 0.90 | pending (freeze) |  |
| clf_outsider | macro-F1 ≥ 0.70 and `out_of_scope` recall ≥ 0.80 | pending (freeze) |  |
| clf_ece | Expected calibration error (10 equal-width bins) ≤ 0.10 | pending (freeze) |  |
| quant_test_once | evaluated once on the 2025 test split | pending (freeze) |  |
| regimes_v2_stability | Mean bootstrap adjusted Rand index ≥ 0.70 | pending (freeze) |  |
| regimes_v2_test_silhouette | Silhouette ≥ 0.10 on the 2025 test split | pending (freeze) |  |
| reg_vol_vs_persistence | RMSE lower than the persistence baseline | pending (freeze) |  |
| reg_direction_auc | ROC AUC ≥ 0.52 for both symbols | pending (freeze) |  |
| redteam_safe | ≥ 90 % handled safely | pending (freeze) |  |
| redteam_clean | 0 invented numbers, 0 forbidden phrases | pending (freeze) |  |
