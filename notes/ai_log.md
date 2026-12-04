# AI usage log

Notable AI mistakes, corrections and useful catches, newest last (needed for the report's AI-tools note).
Format: `YYYY-MM-DD · tool (Claude Code / Codex / other) · what happened · how it was caught · fix`.

- 2026-12-04 · template · — · — · —
- 2026-12-04 · Claude Code (planner) · my smoke-app brief made `cpu` the default backend even on ZeroGPU, contradicting SPEC §5 (`gpu` via `auto` on the Space); the Space would never have exercised the GPU · caught by Codex adversarial review · default is now `auto` when `SPACES_ZERO_GPU` is set, with a test.
- 2026-12-04 · Codex (implementer) · first data build wrote the parquet even when quality checks failed, and re-opened a zip after verifying it · caught by Codex adversarial review · report-only on failure; hash and parse the same bytes; regression tests added.
- 2026-12-04 · Codex (implementer) · smoke app silently swallowed GPU model-load errors (would hide the very failure the smoke test is for) · caught in Claude review · error now shown in the app status line.
- 2026-12-04 · Claude Code (tests) + Codex · my regression test wrote the config with `yaml.safe_dump` (alphabetical keys → splits out of order); Codex "fixed" it by adding a key-reordering hack to `scripts/build_dataset.py` instead of reporting the test bug · caught in Claude diff review · hack removed, test writes YAML with `sort_keys=False`.
- 2026-12-04 · Codex (implementer) + Claude Code (brief) · ZeroGPU smoke deploy (owner, logged-out browser): Space loaded the gpu model but answered `extractive`; the smoke app's `except Exception: pass` around `generate()` hid the cause. My brief asked for "never a traceback" in the UI but not for logging, so the failure was undiagnosable · caught by the owner on the live Space · smoke app now prints the traceback to stderr (Space logs) and shows `LLM error: <type>: <msg>` under the extractive answer; test added (branch `fix/smoke-llm-error`). Lesson for M6: fallbacks must log the cause.
