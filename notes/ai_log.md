# AI usage log

Notable AI mistakes, corrections and useful catches, newest last (needed for the report's AI-tools note).
Format: `YYYY-MM-DD · tool (Claude Code / Codex / other) · what happened · how it was caught · fix`.

- 2026-12-04 · template · — · — · —
- 2026-12-04 · Claude Code (planner) · my smoke-app brief made `cpu` the default backend even on ZeroGPU, contradicting SPEC §5 (`gpu` via `auto` on the Space); the Space would never have exercised the GPU · caught by Codex adversarial review · default is now `auto` when `SPACES_ZERO_GPU` is set, with a test.
- 2026-12-04 · Codex (implementer) · first data build wrote the parquet even when quality checks failed, and re-opened a zip after verifying it · caught by Codex adversarial review · report-only on failure; hash and parse the same bytes; regression tests added.
- 2026-12-04 · Codex (implementer) · smoke app silently swallowed GPU model-load errors (would hide the very failure the smoke test is for) · caught in Claude review · error now shown in the app status line.
- 2026-12-04 · Claude Code (tests) + Codex · my regression test wrote the config with `yaml.safe_dump` (alphabetical keys → splits out of order); Codex "fixed" it by adding a key-reordering hack to `scripts/build_dataset.py` instead of reporting the test bug · caught in Claude diff review · hack removed, test writes YAML with `sort_keys=False`.
- 2026-12-04 · Codex (implementer) + Claude Code (brief) · ZeroGPU smoke deploy (owner, logged-out browser): Space loaded the gpu model but answered `extractive`; the smoke app's `except Exception: pass` around `generate()` hid the cause. My brief asked for "never a traceback" in the UI but not for logging, so the failure was undiagnosable · caught by the owner on the live Space · smoke app now prints the traceback to stderr (Space logs) and shows `LLM error: <type>: <msg>` under the extractive answer; test added (branch `fix/smoke-llm-error`). Lesson for M6: fallbacks must log the cause.
- 2026-12-04 · Claude Code · pushed commit aa54bf6 with 2 failing tests: a `sed` edit silently did not match and the shell chain used `pytest | tail`, which hid pytest's exit status · caught by CI and the test count · fixed in the next commit; checks now gate on pytest's own exit code. Also: the visitor-facing redaction went through 5 review rounds (regex whack-a-mole) — evidence that showing raw exception text publicly is the wrong design.
- 2026-12-04 · Claude Code (tests) · M2 pattern fixture had gaps every ≤ 280 bars, so the (48, 336) P1 combo could never trade while the test asserted it trades · caught by Codex before implementing (it stopped and reported instead of editing the test) · fixture gaps moved so a 548-bar clean run exists.
- 2026-12-04 · Claude Code (tests) · test_results.py poison fixture assigned an (n,1) array to four columns, which pandas 3 rejects · caught by Codex before implementing T2.8 (stopped and reported) · fixture assigns column by column.

## 2026-12-04 — M3
- Codex's first corpus fetcher did a full `git clone` of QuantConnect/Documentation (> 12 GB, killed at 30 min). Claude switched it to a blob-less clone (43 MB).
- arXiv HTML extraction kept author emails. The spot-check caught it; front matter is now dropped, with an email guard plus tests.
- Claude's review-fix test helper called `mkdir()` without `parents=True`. Codex stopped and reported it instead of editing the test. Fixed by Claude.

## 2026-12-04 — Intent seeds (T2.9)
- Claude Code drafted 90 seeds (`seeds.proposed.csv`). Atul had them pre-screened by ChatGPT, Gemini, Mistral and Perplexity, revised them, and finalised `data/intents/seeds.csv` himself (90 rows, 15 per class, `source=seed`). Final labels and wording are the owner's.
- M4: Claude's data-size-curve test compared two pandas Series with different index order, which raises. Codex stopped and explained instead of editing the test. Fixed by Claude by aligning on the group index.
- M5: Claude's cards test read string values only from `object` columns. Pandas 3 uses the `str` dtype, so params were missed. Codex reported it instead of editing the test; Claude fixed it.

- 2026-12-04 (M5 review): my T5.1 test fixed f5's relative-volume median over a window *including* hour t; the adversarial review flagged that the SPEC definition uses the prior window. I corrected the test (median over t-24..t-1) — a definition fix, not a weakening — and Codex re-implemented to match.
- M6: Claude's ask-pipeline tests used three-word toy LLM replies; after Claude added a minimum-answer-length rule (found in the real-model run, where Qwen 0.5B replied with only a citation), those fixtures conflicted. Codex stopped and reported instead of editing tests; Claude lengthened the replies and sharpened two tests to assert the fallback reason. The project-docs licence test was scoped to TL-METHOD/TL-DATA once results cards were indexed.
- M6: real-model run showed Qwen 2.5 (0.5B and 1.5B) ignoring the prompt's citation rule (0/4 cited), so every answer fell back to extractive; logged as owner Q3.
- 2026-12-05: My new test fixture mixed date formats ("2021-01-01" with "2024-12-31 23:00"), which pandas 3 rejects. I fixed the fixture; the guard was correct.
- 2026-12-05: Live Space, Qwen2.5-3B, the Donchian question. The answer passed every check (citation [TL-RESULTS-P3-VAL], no invented numbers, no forbidden wording) but had two quality problems the checks can't catch. (1) It called a Donchian breakout a "potential trend reversal"; a breakout is a trend-continuation/start signal. (2) It said the results "led to positive returns" without saying they are val 2024, in-sample for parameter selection. The card says so, but the generated sentence dropped it. For the report: the post-checks guard numbers, citations and wording, not domain correctness or caveats. No prompt or check change without the owner.
