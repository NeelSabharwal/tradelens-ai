# Held-out evaluation grading

The project owner fills in both sheets by hand.

In `rag_grading.csv`, grade each answer against the listed key points and cited evidence.

- `correct` covers all key points.
- `partial` covers some key points.
- `wrong` contradicts a key point.
- `invented_number` contains any number absent from the cited sources or results cards. Use this grade even when the answer covers the key points.

For unanswerable questions, use the expected refusal as the key point. Use `notes` to record unsupported claims and the reasons for the grade.

In `classifier_errors.csv`, set `error_type` to `model_error` when the expected intent is clear and the model chose the wrong label, or `ambiguous` when the question genuinely admits multiple reasonable intent labels.
