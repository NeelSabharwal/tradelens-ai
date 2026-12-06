# Brief: SetFit (MiniLM) becomes the target-2 classifier (Tier: CRITICAL; classifier core, refusal path, frozen run)

Goal: make `tests/test_setfit_target.py` pass and keep every other test green. That includes
`test_config_still_matches_the_deployed_checkpoint`: the DistilBERT hash must not change. Don't edit tests,
SPEC/AC text or protected files. Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`,
`data/intents/outsider*.csv` or `eval/redteam.csv`, and never name those or `rag_test` in `src/` or `scripts/`
(only `intents.py`/`rag_eval.py` may, as now). A SetFit training job is using the CPU: run targeted tests while
iterating and the full not-slow suite once at the end. Don't run `scripts/train_setfit.py` or any other script.

Already in place (keep as is): the `intent_model` config block, `im.setfit_training_hash`,
`im.setfit_checkpoint_meta`, `scripts/train_setfit.py`, `model_compare.train_setfit`.

## `src/tradelens/intent_models.py`
- `checkpoint_family(dir) -> "setfit" | "distilbert"`: read `tradelens_meta.json`; `family` defaults to distilbert.
- `check_intent_checkpoint(dir, cfg, dataset_sha256, *, seed=CHECKPOINT_SEED)`:
  - for setfit, the meta must equal `setfit_checkpoint_meta(cfg, sha, seed)`, with `ValueError` messages like
    `check_checkpoint_meta`;
  - otherwise call `check_checkpoint_meta`.
- `target_settings(cfg) -> dict(family, model_dir, hub_id, hub_revision, name)`:
  - setfit takes them from `intent_model`, name "fine-tuned SetFit (MiniLM)";
  - distilbert takes them from `classifier`, name "fine-tuned DistilBERT".
- `class SetFitIntentClassifier`:
  - `__init__(model, cfg)`, where `classes = list(model.labels)`; `threshold`/`fallback_label` come from
    `cfg["classifier"]["fallback_threshold"/"fallback_label"]`; `self.rule = None`; and no `refuse_p` attribute
    until `set_rule`.
  - `load(cls, path, cfg)` is a classmethod: `setfit.SetFitModel.from_pretrained(str(path), local_files_only=True)`,
    on CPU.
  - `to_device(device)`: move the body (`model.to(device)`) when device is not cpu; the sklearn head stays on CPU.
  - `logits_batch(texts)`: `np.log(np.clip(predict_proba(list(texts), as_numpy=True), 1e-12, 1.0))`.
  - `predict_batch(texts)`: with no rule, `apply_fallback(probs, ...)`; with a rule,
    `apply_calibrated_rule(logits_batch, ...)`. It returns plain Python lists.
  - `predict`, `__call__ = predict`, `probabilities(text)` (softmax of the logits with the rule's T if set),
    `set_rule(rule)`. These match `IntentClassifier`.
- `load_intent_classifier(path, cfg)`: `SetFitIntentClassifier.load(path, cfg)` when `checkpoint_family(path)` is
  setfit, else `IntentClassifier.load(path)`.

## `src/tradelens/llm.py` `make_classifier`
- Use `t = intent_models.target_settings(cfg)` for `model_dir`/`hub_id`/`hub_revision`. Download from the Hub only if
  the local dir is missing and both `hub_id` and `hub_revision` are set; a null revision falls through to keyword rules.
- Verify with `check_intent_checkpoint`, load with `load_intent_classifier`, and set the device: SetFit uses
  `to_device`; DistilBERT keeps the current `.model.to` path.
- Return `(classifier.predict, t["name"])`, keeping the current return shape so the app's probabilities wrapper still
  works via `__self__`. Keep the existing keyword fallbacks and the try/except shape.
- `app_ui.make_app_pipeline`'s placeholder name becomes "fine-tuned classifier or keyword rules".

## Scripts (use `target_settings` + `check_intent_checkpoint` + `load_intent_classifier`)
- `calibrate_classifier.py`, `check_calibrated_rule.py`, `measure_latency.py` and `intent_report.py` load the
  target family's seed checkpoints through the dispatcher. `checkpoint_path(base, seed)` keeps its naming.
- `run_test_eval.py` classifier run:
  - FT checkpoints come from `target_settings(cfg)["model_dir"]` via the dispatcher, named `FT <seed>`. The
    calibration rule and ECE use the target's seed-42 checkpoint.
  - Also, if `intent_model.family` is setfit and the DistilBERT seed-42 checkpoint (`classifier.model_dir`) exists
    and passes `check_checkpoint_meta`, add it as `CMP DistilBERT 42`: in the table and significance, never in
    `checkpoints` or `ft_seed_mean_sd`.
  - Record `summary["target_family"]`.
- `targets.py`: `_baseline_comparison` ignores rows whose model starts with `"CMP "`.

## Space
- `app/requirements.txt`: add `setfit==1.2.0` and the `datasets` version installed in `.venv`. Pin it exactly; check
  it with `.venv/bin/python -c "import datasets; print(datasets.__version__)"`.
- `requirements.txt` (root) already has setfit; leave it.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean. Don't commit.
