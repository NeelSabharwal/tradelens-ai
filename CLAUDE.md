# CLAUDE.md — Project operating rules (TradeLens AI)

## Source of truth
- `coord/SPEC.md` — goal, scope, acceptance criteria. If something is unclear or contradictory, follow **Decisions and questions** below.
- `coord/TASKS.md` — task board. `coord/DECISIONS.md` — decisions log. `coord/QUESTIONS.md` — open questions for the human. `coord/handoffs/` — session notes.

## Roles
- **Claude (you): planner, architect, reviewer.** You own the architecture, interfaces, task breakdown, tests that define "done", and the review of every change.
- **Codex: implementer.** Bulk implementation goes to Codex via `/codex:rescue`. Do not write large implementations yourself; small fixes (roughly under 10 lines) are fine — note them in the task.
- **Human: owner.** Sets the spec, approves plans for large work, merges to main.

## Per-task loop
1. Take the next `todo` task in `coord/TASKS.md`; mark it `in-progress`.
2. Write or confirm the tests for the task first (they should fail before the change).
3. Write a brief for Codex: goal, files in scope, files out of scope, interfaces to respect, constraints, and "done = these tests pass + lint clean".
4. Delegate with `/codex:rescue`.
5. When Codex finishes: run the full test suite and lint yourself; review the diff against the brief and SPEC.
6. If it fails or deviates: send it back with specific feedback. **Max 2 fix rounds.** Then mark the task `blocked`, add the question to `coord/QUESTIONS.md`, and move on to the next unblocked task.
7. If it passes: mark `done`, commit on the feature branch (`task-<id>: <summary>`).

## Decisions and questions (work autonomously)
The human should not have to sit and approve things. Default to deciding and continuing.
- **Reversible decisions** (library choice, file layout, naming, implementation approach, minor UX details, ordering of tasks): pick the option most consistent with `coord/SPEC.md` and Project rules, log it in `coord/DECISIONS.md` (date, decision, reason, alternatives), and continue. Do not stop to ask.
- **Needs the human** (anything on the "Always ask the human first" list, a genuine contradiction in the spec, or a choice that is hard to undo): do NOT stop the session. Add an entry to `coord/QUESTIONS.md`, mark affected tasks `blocked`, and continue with every task that doesn't depend on the answer.
- `coord/QUESTIONS.md` entry format: `## Q<n> — <short title> (blocks: T<ids>)`, then context, the options with trade-offs, your recommendation, and an empty `**Answer:**` line.
- At the start of every session, read `coord/QUESTIONS.md`. Apply any answered questions, unblock their tasks, and move answered entries under an `## Answered` heading.
- Only stop and wait when every remaining task is blocked.
- For research (libraries, APIs, docs, regulations), use web search yourself and cite sources in `docs/research.md`. Don't ask the human to look things up.

## Unattended mode (overnight runs)
When the human says they are away, asleep or that the run is unattended:
- Never wait for the human. Work through every `todo` task in order. Anything that needs the human goes in `coord/QUESTIONS.md` (with your recommendation); mark only the dependent tasks `blocked` and carry on.
- Avoid permission prompts: use the command forms already in `.claude/settings.json`. If a command you need is not allowed, use an allowed equivalent; if none exists, log it in the handoff and skip that step rather than stall.
- Work on one feature branch for the whole run. Commit **and push** after every completed task so nothing is lost if the session ends.
- Open a **draft** PR after the first pushed task and keep it updated; mark it ready for review only when the run's scope is done, reviewed and green. Never merge; never push to `main`.
- After each milestone: full test suite, lint, `/codex:adversarial-review`, fix real issues, then update `coord/TASKS.md` and the day's handoff. A run that stops mid-way must still leave an accurate handoff.
- If Codex is unavailable or rate-limited, retry once; then mark the task `blocked` with the reason and continue with tasks that don't need it. Do not bypass the per-task loop.
- Never take an "Always ask the human first" action, even if it would unblock work.
- When the work is done, finish. Do not start a `/loop` or scheduled check-ins.

## Environment
- WSL Ubuntu. Python lives in `.venv` in the project root: `source .venv/bin/activate`. Install packages only inside the venv; record them in `requirements.txt` (or `pyproject.toml`).
- Never use `sudo` or install anything globally without asking.
- Tests: `pytest`. Lint/format: `ruff` (install into the venv). CI runs both on every PR.
- Secrets go in `.env` (gitignored), read via environment variables. Never print or commit them.
- **Permissions:** keep `.claude/settings.json` (committed) with an allow list for routine commands — tests, lint, pip and project commands via `.venv/bin/…`, local dev database up/down, git add/commit/branch/checkout/push (not force), `gh pr create/view/list/edit/ready/comment`, `gh run list/view` — and a deny list for pushes to main, force-push and destructive deletes. Never allow anything on the "Always ask the human first" list.
- Codex's sandbox may have no network access: install new packages into `.venv` before delegating a task that needs them.

## Git
- Never commit directly to `main`. Use branches: `feat/<short-name>`.
- Small, frequent commits. Never force-push. Never rewrite published history.
- When a feature is complete: run `/codex:adversarial-review`, address real issues, then open a PR with `gh pr create`. **Never merge — the human merges.** If a PR depends on another, say so in its description ("merge #N first").

## Always ask the human first
- Merging to main, deploying, or publishing anything.
- Deleting files outside this project, or deleting data.
- Anything involving credentials, payments, real money, or paid services.
- Weakening, skipping, or deleting tests; changing CI to bypass checks.
- Changing the spec's scope or acceptance criteria.

## Quality bar
- No placeholders, stubs, or TODOs reported as finished work. (Deliberate stub adapters required by the spec are fine and must be labelled as such.)
- If a test seems wrong, explain why in `coord/QUESTIONS.md` — do not edit it to pass.
- Record every architectural choice in `coord/DECISIONS.md` (date, decision, reason, alternatives).
- Prefer simple, readable, modular code over clever code.

## Before ending a session
- Update statuses in `coord/TASKS.md`.
- Write `coord/handoffs/YYYY-MM-DD.md`: done, in progress, blocked (and why), open questions in `coord/QUESTIONS.md`, next steps, and anything the human must do (e.g. run a command Claude Code was blocked from).

## Cost and model use
- When planning, tag every task in `coord/TASKS.md` with a **Tier** column: `critical` or `routine`.
  - `critical` = any task touching an area listed under **Critical areas** below, plus anything involving auth/access control, personal data, payments/money, security, data integrity, or the project's core logic.
  - `routine` = everything else (boilerplate, UI wiring, formatting, docs, simple CRUD, test scaffolding).
- **Routine tasks:** Codex with a lighter model or lower effort; helper agents use Sonnet or Haiku.
- **Critical tasks:** Codex with the strongest model and highest effort. Note "critical" in the brief.
- **Reviews always stay full-strength.** Never downgrade `/codex:review`, `/codex:adversarial-review`, or your own diff review.
- If unsure, treat a task as `critical`. If a routine task fails twice, retry once at full strength before marking it blocked.
- Keep briefs short and point to files rather than pasting them; run targeted tests while iterating and the full suite at the final check.

## Project rules
- **€0 budget, except the owner's HF PRO subscription** (owner decision, 4 Dec 2026), which exists only to host the ZeroGPU Space. No paid APIs, Inference Providers credits, paid Space hardware (only ZeroGPU or CPU Basic), HF Jobs, pre-paid credits, Colab compute units or any other service needing a card. Don't add a dependency or service that costs money.
- **No look-ahead.** A value at hour t uses only bars with `open_time ≤ t`. A position decided at the close of t applies to bar t+1. Winsorisation bounds, scalers, K-Means and parameter choices are fit on the **train** split only; val/test only `transform`/`predict`. Never forward-fill prices into signals.
- **The LLM never computes numbers.** Every metric is computed in Python and saved to `artifacts/`. The LLM may only quote numbers that appear verbatim in a TL-RESULTS card or retrieved chunk in its context; the post-check enforces it. The UI shows the table itself.
- **No profitability, forecast or advice language** anywhere (code, cards, README, app): never "profitable", "will make money", "predicts", "buy/sell now". Results say period, split, costs and baseline.
- **Test split is sealed.** Never run results or evaluations on the 2025 test split, on `eval/rag_test.yaml` or on `data/intents/hard.csv` until the owner answers "freeze" in `coord/QUESTIONS.md` (code guard: `FREEZE=1`). Then run once; a re-run needs owner approval.
- **Protected files.** Never edit `eval/rag_test.yaml` (after its one-time verbatim copy from docs/research/04 §1.2), `data/intents/hard.csv` (owner writes it; you only create the empty header), the split dates in `configs/config.yaml`, or the §1 targets in `coord/SPEC.md`. Targets are never moved after seeing results.
- **Licences.** Only documents listed in the register (docs/research/02 §B2) with an allowed licence go into `data/corpus/`; link-only (LX*) papers never as full text. Keep `manifest.csv` licence columns, `data/processed/DATA_LICENSE.md` (Binance Vision, CC BY-NC-SA 4.0, non-commercial) and the README/app credits accurate.
- **App is CPU-first and host-agnostic; the live host is the ZeroGPU Space `NeelSabharwal/tradelens-ai`** (SPEC §5). The same `app/app.py` runs locally on CPU, on ZeroGPU (`gpu` backend via `auto`), on CPU Basic and with `--share`; `spaces` is an optional import; the `extractive` backend must always work. The app reads prepared files only: no exchange or market-data connection.
- **Deploying or publishing needs the owner.** Creating/pushing to a Space, publishing a model or dataset to the HF Hub, making the repo public or enabling the deploy workflow are "Always ask the human first". Never create, read or print tokens.
- **Hugging Face CLI (`hf`, and the hf-cli plugin if installed).** Read-only use is fine without asking: `hf auth whoami`, downloads, listing files, reading a Space's status, logs or ZeroGPU quota, docs. Anything that writes or costs money needs the owner: uploads, creating or deleting repos, changing Space hardware, settings or secrets, `hf jobs`, endpoints. Deploys go through `.github/workflows/deploy-space.yml`, not the CLI.
- **No personal data.** Don't log visitor questions; no emails in User-Agents or code.
- **Reproducible.** All settings in `configs/config.yaml`; seeds 42/43/44; every artifact records config hash, git commit and seed. Annualise with 8,760 h. CI uses fixtures only (no market-data or model downloads).
- Normalise Binance timestamps to ms UTC (µs from 2025-01-01). Keep chunks ≈160 words (MiniLM truncates at 256 word-pieces).
- Log notable AI mistakes or corrections in `notes/ai_log.md` (the report needs it).
- Research lives in `docs/research/` (read the relevant doc before a task); new research goes in `docs/research.md`. Where they disagree, `coord/SPEC.md` wins.

### Critical areas
- **Look-ahead and leakage**: features, signals, positions, splits, train-only fitting, intent group splits (SPEC AC1.5–AC1.6, AC2.1–AC2.5, AC2.9, AC4.3, AC5.1–AC5.3).
- **Deterministic quant engine**: backtest returns, costs, metrics, baselines, event studies, results cards; no LLM arithmetic (AC1.4, AC2.3–AC2.8, AC5.6, AC6.4).
- **Held-out test integrity**: the `FREEZE` guard, protected test files, hard set, one-time test runs, fixed targets (AC2.10, AC3.7, AC4.4, AC8.1, AC8.8).
- **Refusal and no invented results**: classifier refusal, retrieval threshold, prompt, citation and number post-check, extractive fallback, forbidden wording (AC5.7, AC6.1–AC6.5).
- **Licence compliance**: corpus build and manifest, data licence file, credits (AC1.9, AC3.1, AC3.8, AC7.4).
