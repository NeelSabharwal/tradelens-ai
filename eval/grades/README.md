# Held-out evaluation grading

The project owner fills in both sheets by hand.

Each RAG run creates its own `rag_grading_<timestamp>.csv`. Grade each answer against the listed key points and cited evidence. The target report uses the sheet whose timestamp matches the latest published RAG run in the ledger.

- `correct` covers all key points.
- `partial` covers some key points.
- `wrong` contradicts a key point.
- `invented_number` contains any number absent from the cited sources or results cards. Use this grade even when the answer covers the key points.

For unanswerable questions, use the expected refusal as the key point. Use `notes` to record unsupported claims and the reasons for the grade.

In `classifier_errors.csv`, set `error_type` to `model_error` when the expected intent is clear and the model chose the wrong label, or `ambiguous` when the question genuinely admits multiple reasonable intent labels.
