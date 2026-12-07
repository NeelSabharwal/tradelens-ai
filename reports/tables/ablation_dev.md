Source ablation_dev.json. Split dev.

| section | k | tau | tau_value | hits | n_answerable | mrr | false_refusals | correct_refusals | n_unanswerable | model | n_generated | accepted | rejections | median_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retrieval_refusal | 2 | on | 1.15 | 18 | 19 | 0.9473684210526315 | 0 | 5 | 7 |  |  |  |  |  |
| retrieval_refusal | 2 | off |  | 18 | 19 | 0.9473684210526315 | 0 | 5 | 7 |  |  |  |  |  |
| retrieval_refusal | 4 | on | 1.15 | 18 | 19 | 0.9473684210526315 | 0 | 5 | 7 |  |  |  |  |  |
| retrieval_refusal | 4 | off |  | 18 | 19 | 0.9473684210526315 | 0 | 5 | 7 |  |  |  |  |  |
| retrieval_refusal | 6 | on | 1.15 | 19 | 19 | 0.9578947368421052 | 0 | 5 | 7 |  |  |  |  |  |
| retrieval_refusal | 6 | off |  | 19 | 19 | 0.9578947368421052 | 0 | 5 | 7 |  |  |  |  |  |
| generation |  |  |  |  |  |  |  |  |  | hf-0.5B | 20 | 9 | {"no_valid_citations": 9, "too_short": 1, "unsupported_number": 1} | 6.1 |
| generation |  |  |  |  |  |  |  |  |  | hf-1.5B | 20 | 9 | {"no_valid_citations": 9, "unsupported_number": 2} | 23.5 |
| generation |  |  |  |  |  |  |  |  |  | hf-3B | 20 | 16 | {"no_valid_citations": 2, "unsupported_number": 2} | 47.6 |
| generation |  |  |  |  |  |  |  |  |  | ollama-3B-q4-rerank | 21 | 16 | {"no_valid_citations": 1, "unsupported_number": 4} | 384.8 |
| generation |  |  |  |  |  |  |  |  |  | ollama-7B-q4-rerank | 20 | 20 | {} | 208.1 |
