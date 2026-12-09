# DECISIONS log

Newest last. Format: date · decision · reason · alternatives.

## 2026-12-04 · Python 3.12 from a project-local uv bootstrap
- **Decision:** System Python is 3.14 only (WSL Ubuntu). `make setup` uses `python3.12` if on PATH; otherwise it bootstraps `uv` into `.tools/uvenv` (git-ignored) and installs CPython 3.12 into `.tools/python`, then creates `.venv`. Nothing is installed outside the project, no sudo.
- **Reason:** SPEC §5 and ZeroGPU require Python 3.12; CLAUDE.md forbids global installs.
- **Alternatives:** use 3.14 locally (mismatch with the Space, wheel gaps); deadsnakes PPA (needs sudo); global uv install (global).

## 2026-12-04 · Dependencies: `pyproject.toml` ranges + pinned `requirements.txt`
- **Decision:** `pyproject.toml` declares ranges and tool config (ruff, pytest); `requirements.txt` pins exact versions installed on 4 Dec (CPU torch via the PyTorch CPU index). `make setup` installs the pins, then `pip install -e . --no-deps`.
- **Reason:** reproducible CI and local runs; small CPU torch wheel.
- **Alternatives:** uv lock file (adds a tool to CI); pyproject only (not pinned).

## 2026-12-04 · Smoke app uses the SPEC §5 backend mapping (gpu → Qwen2.5-1.5B)
- **Decision:** `space_smoke/app.py` uses `extractive` / `cpu` (Qwen2.5-0.5B on CPU) / `gpu` (Qwen2.5-1.5B on cuda) / `auto`, same as the real app. Model ids overridable by env.
- **Reason:** the smoke test exists to confirm CPU/RAM on ZeroGPU early (AC1.10); loading the real 1.5B model there tests the real memory case. AC1.10's "Qwen2.5-0.5B" is honoured for the local CPU runs.
- **Alternatives:** 0.5B everywhere (would not test the production RAM case).

## 2026-12-04 · ZeroGPU detection
- **Decision:** `auto` → `gpu` when `torch.cuda.is_available()` or env `SPACES_ZERO_GPU` is truthy (the variable the `spaces` package itself reads, `spaces/config.py`, spaces 0.53.0), else `cpu`.
- **Reason:** on ZeroGPU, CUDA is not visible outside `@spaces.GPU` at import time; the env var is the documented marker.
- **Alternatives:** import `spaces.config.Config` (needs `spaces` installed; it is optional).

## 2026-12-04 · Missing-hour rows
- **Decision:** after reindexing, missing hours have NaN OHLCV/volume fields, `number_of_trades` as nullable `Int64` `<NA>`, `close_time = open_time + 3,599,999` and `missing=True`. Duplicated `open_time` rows: keep the first, count logged.
- **Reason:** SPEC §6 / doc 02 §A4; never forward-fill.

## 2026-12-04 · Data-quality failures
- **Decision:** failing checks (exit non-zero): checksum, hour alignment, OHLC sanity, volume ≥ 0, taker-buy ≤ volume, cross-asset index alignment. Informational only (reported, never fail): rows, duplicates, missing hours / gaps, |log-return| > 15 % bars, first/last timestamps. Exceptions live in `configs/config.yaml` → `quality.exceptions` as `{check, symbol, reason}`.
- **Reason:** doc 02 §A4 says duplicates are logged, gaps expected, outliers kept.

## 2026-12-04 · Deploy workflow uploads a chosen folder with `hf upload`
- **Decision:** `deploy-space.yml` is `workflow_dispatch` only, with a `source` choice (`space_smoke` now; `app` added in M7), and runs `hf upload NeelSabharwal/tradelens-ai <dir> . --repo-type space` with `HF_TOKEN`. No `on: push`.
- **Reason:** SPEC AC7.2, owner runs deploys.
- **Alternatives:** git push to the Space remote (needs LFS handling).

## 2026-12-04 · M1 adversarial review outcomes
- **Decision:** fixed: (1) archives are hashed and parsed from the same bytes; (2) a build with failing quality checks writes the report but keeps the previous parquet; (5) split ranges are validated (ordered, disjoint, not inverted) before labelling; (6) the smoke app defaults to `auto` when `SPACES_ZERO_GPU` is set (SPEC §5: `gpu` on the Space via `auto`) and wraps only the `gpu` generate call with `@spaces.GPU`; (4a) the deploy job runs only from `refs/heads/main` and after typing `DEPLOY`.
- **Not changed:** (3) `.claude/settings.json` keeps `Bash(.venv/bin/python:*)`, because CLAUDE.md asks for "project commands via `.venv/bin/…`" on the allow list; the deny list still blocks `.env` reads, uploads, force-push, merges and `gh workflow run`. (4b) a protected GitHub environment with required owner approval is a repo-settings change → Q1.
- **Reason:** review findings; SPEC §5, AC1.10, AC7.2.

## 2026-12-04 · Smoke deploy needs the workflow on `main`
- **Decision:** the owner runs the smoke deploy after merging the M1 PR (GitHub only lists `workflow_dispatch` workflows that exist on the default branch, and the job is restricted to `main`).
- **Alternatives:** dispatch from the feature branch (needs the file on `main` anyway, and deploys unreviewed code).

## 2026-12-04 · Pin torch==2.13.0 for the Space (owner decision)
- **Decision:** `space_smoke/requirements.txt` pins `torch==2.13.0`; the M7 `app/requirements.txt` (T7.1) uses the same pin. Local/CI `requirements.txt` keeps `torch==2.15.0+cpu` (CPU only, never installed on the Space).
- **Reason:** 2.13.0 is the newest torch version the Hugging Face ZeroGPU docs list as supported; the earlier `torch>=2.8` would make the Space install 2.15, which is not on that list. Source: https://huggingface.co/docs/hub/spaces-zerogpu (owner, 4 Dec 2026). Still satisfies SPEC §5 (PyTorch ≥ 2.8).
- **Alternatives:** `torch>=2.8` (resolves to an unsupported 2.15); a range `>=2.8,<=2.13.0` (less reproducible).

## 2026-12-04 · Smoke app shows a redacted LLM error line to visitors
- **Decision:** on an LLM failure the smoke app shows `LLM error: <type>: <message>` (owner request, first line, ≤ 300 chars) with token-like values and URL credentials redacted; the full traceback goes only to stderr (Space logs, owner-only). Smoke app only; the M6 app shows no exception text.
- **Reason:** the owner needs the cause to diagnose the ZeroGPU failure (T1.11); the Codex stop-time review flagged raw exception text to logged-out visitors; CLAUDE.md forbids printing tokens.
- **Alternatives:** no UI line, logs only (owner asked for the line); unredacted line (could leak a token or URL credentials).

## 2026-12-04 · M2 architecture (quant engine)
- **Decision:** modules `guard.py` (FREEZE + `load_klines(cfg, splits)` that cuts history by time at the end of the latest requested split), `features.py`, `patterns.py`, `backtest.py` (positions, costs, metrics, baselines), `events.py` (event study), `selection.py`, `results.py` (+ `scripts/run_results.py`, `make results`). Settings added to `configs/config.yaml` (`patterns`, `backtest`, `event_study`, `results`); split dates untouched.
- **Timing:** a pattern returns the desired state s_t ∈ {0,1} at the close of t; `w_{t+1} = s_t`; strategy return `R_t = w_t·(P_t/P_{t-1} − 1) − c·|w_t − w_{t-1}|` (SPEC AC2.6). Features use history before a split's start (warm-up), never rows after its end.
- **Missing bars:** a pattern whose input window contains a `missing` bar is flat (AC2.5); a bar return touching a missing price is set to 0 for every series (strategy and baselines alike, ≤ 18 h in 5 years) rather than filled.
- **Cost levels:** base 12 bps per side (10 fee + 2 slippage) plus the sensitivity levels 0/5/10/20; selection and random-timing use the base level.
- **Event-study forward windows never cross the split end** (otherwise a val onset in late Dec 2024 would read 2025 prices).
- **Reason:** SPEC §9 M2, doc 03 §3, CLAUDE.md "No look-ahead".
- **Alternatives:** one `quant.py` module (harder to review); dropping gap bars entirely (breaks the shared hourly index).

## 2026-12-04 · M2 metric and baseline conventions
- **Decision:** Sharpe uses the sample SD (ddof = 1), rf = 0, and is 0.0 for a constant series; max drawdown counts from initial equity 1; a trade's return includes its exit bar (which carries the exit cost); a position still open at a split's end is not closed (no exit cost). Rolling SD for the z-score is the population SD (ddof = 0, Bollinger convention); z is NaN when SD = 0. Random timing: 1,000 series with exactly the strategy's number of runs and held hours, uniform over arrangements (stars and bars), base cost only, seed 42. Event-study bootstrap: centred circular block bootstrap of the event excess returns, block min(24, n), two-sided p = (1 + #extreme)/(B + 1). P2 after a time-stop exit cannot re-enter on the same bar.
- **Reason:** doc 03 §3.2–3.4 leaves these open; each choice is standard and tested on toy series.
- **Alternatives:** ddof = 0 Sharpe; random series by shuffling trade blocks (changes run-length distribution); bootstrap over the hourly forward-return series.

## 2026-12-04 · Result artifacts are committed
- **Decision:** `artifacts/results/` (≈ 60 KB, train/val only) is committed so the app and report can read it without rerunning; provenance (`git_commit`) is the code commit that produced it (the artifacts commit follows it).
- **Alternatives:** gitignore and rebuild with `make results` (10 s) — fine too, but the deploy pack needs files.

## 2026-12-04 · M2 adversarial review (round 1) outcomes
- **Fixed:** (1, high) every split-aware entry point (`run_backtest`, baselines, `random_timing`, `event_study`) checks the FREEZE guard first; (2) backtests require one symbol with strictly increasing `open_time`; (3) event windows must lie entirely inside the split; (4) `manifest.json` hashes only the rows the run was allowed to read; (5) selection refuses any `selection_split` other than `val`; (8) Newey-West uses the Student t reference; (9) random timing recomputes the strategy Sharpe at the requested cost.
- **Deferred to T8.1:** (6) `FREEZE=1 make results` still runs train/val only. SPEC §3 says it should also run test; that path belongs to the one-time test runner with a run log and re-run refusal (AC8.1), so it is built there, not as a side effect of `make results` now.
- **Kept, documented:** (7) the bootstrap block (24) is counted in events, not hours. SPEC AC2.8 says "block 24" without a unit; doc 03 §3.3 says 24 h. Events are already non-overlapping (≥ h hours apart), so a 24-event block is at least as conservative as a 24-hour block for dependence between events. Re-implementing as an hourly null-resampling test is listed in `coord/QUESTIONS.md` Q2 for the owner.

## 2026-12-04 · M2 adversarial review (round 2, last) outcomes
- **Fixed:** the loader rejects rows whose `split` label disagrees with their date; backtests and event studies require one symbol, strictly increasing, consecutive hourly bars and an aligned signal; random-timing comparators also match the strategy's final state (open or flat at the split end), so they pay the same number of charged sides; the pattern grid uses a fixed canonical order (YAML key order no longer changes artifacts).
- **Round-1 fixes** were verified by the second review.
- **Reason:** CLAUDE.md "No look-ahead", AC2.7, AC2.11. Per the coordinator's limit (≤ 2 fix rounds), any later finding goes to `coord/QUESTIONS.md`.

## 2026-12-04 · Deploy job runs in the protected `hf-space` environment (Q1 → B, owner)
- **Decision:** `deploy-space.yml` job has `environment: hf-space`. The owner creates the environment (deployment branches: `main` only) and moves `HF_TOKEN` into it. Required reviewers are unavailable for private repos on the free GitHub plan, so there is no approval click.
- **Reason:** owner chose Q1 option B; the token can only be used by deploys from `main`. Owner-approved deploys are dispatched by the owner or, since 4 Dec, by Claude on the owner's standing instruction.
- **Alternatives:** A (repo secret, no approval gate).

## 2026-12-04 · M3 setup: register, protected test copy, dev draft
- **Decision:** `configs/corpus_register.yaml` is a machine-readable copy of doc 02 §B2 (40 core docs) and §B4 (9 link-only), generated from the doc's tables; QC05 merges two pages (Introduction + Data Mining Driven Research); QC12–QC16 are directories (all pages merged). BN01/BN02 have no pinned commit in doc 02, so the builder records the resolved `master` sha in `manifest.csv` (`resolved_version`).
- **Decision:** `eval/rag_test.yaml` was created once by a script from doc 04 §1.2 (cell text verbatim; a `|` inside one cell kept), without displaying the questions; `eval/rag_test.sha256` locks it and a test checks the hash. Only `rag_eval.load_test_questions` (FREEZE-guarded) may read it.
- **Decision:** the proposed dev set `eval/rag_dev.proposed.yaml` (10 answerable + 5 unanswerable) was written from the register's coverage column **before** the test copy existed, so it is not shaped by test questions. It becomes `eval/rag_dev.yaml` only after the owner's review (T3.6).
- **Decision:** Wikipedia User-Agent names the project and repo URL, no email; 1 s delay between requests; arXiv 3 s.
- **Reason:** SPEC AC3.1, AC3.7, AC3.8; CLAUDE.md protected files and no personal data.

## 2026-12-04 — T3.2 chunking conventions
- **Decision:** Words are whitespace tokens. A window ends at the last sentence end in its final third, if there is one; otherwise it ends at 160 words. The next window starts 30 words before the previous end. If title + body is over 256 MiniLM word-pieces, the window drops one word at a time until it fits. A chunk's `section` is the heading in force at its first word. Heading lines stay in the text as words. Project docs (TL-*) are `source=TradeLens`, `licence=MIT` (SPEC §11 code-licence default), and `version` = git commit.
- **Known limit:** when fewer than 10 words remain after the last full window (30 overlap + tail < 40 `min_words`), those last few words are not indexed. Accepted: they are usually a closing sentence that is covered by the overlap context.
- **Alternatives:** token-based windows (tie chunking to one tokenizer); merging a short tail into the previous chunk (could break the 160-word cap the tests check).

## 2026-12-04 — T3.1 corpus build
- **Decision:** Git sources use a blob-less clone (`--filter=blob:none`, no worktree checkout). Files are read from the pinned commit with `ls-tree`/`cat-file`. Cache: `data/raw/corpus_git` (git-ignored).
  **Reason:** a full clone of QuantConnect/Documentation passed 12 GB and was stopped by the 30-minute limit. Blob-less: 43 MB, full build ~4 min cold and 26 s warm.
  **Alternatives:** shallow fetch of the pinned sha (needs the full sha; the register has 7-character pins); sparse checkout.
- **Decision:** No personal data in the corpus. arXiv text keeps the title and everything from "Abstract" on. The author/affiliation/email block is dropped; authors are credited in `manifest.csv` `author`. `build_corpus` refuses any text that contains an email address (test). Notebook markdown images and inline HTML tags are stripped.
  **AX04 (CC BY-NC-ND 4.0):** the prose is stored verbatim. Only the front matter and bibliography are omitted. Omitting whole parts is sharing "in part", which ND allows; ND forbids adaptations.
- **Decision:** `data/corpus/` (40 `.txt` + `manifest.csv`, 600 KB) is committed, like `data/processed/`. The app and CI read prepared files; the build is reproducible from the pinned register.
  Wikipedia `revid`s and Binance `master` are resolved at build time and recorded in the manifest.
- **Note:** an aborted 12 GB partial clone is left in `data/raw/corpus/QuantConnect/Documentation` (git-ignored). My `rm -rf` was denied by the permission mode, so the owner can delete it.

## 2026-12-04 — T3.4 index artifacts and dev retrieval
- **Decision:** `artifacts/chunks.parquet` (688 chunks, 42 docs) and `artifacts/faiss.index` (IndexFlatIP, 384-d, normalised) are committed. The app reads prepared files and needs no build step on the Space.
  Rebuild with `make chunks index`. TL-* chunk URLs and versions carry the git commit at build time.
- **Result (provisional):** on the agent-drafted dev set `eval/rag_dev.proposed.yaml` (10 answerable, 5 unanswerable), dense retrieval gets Hit@4 = 10/10 and MRR = 0.95 (k = 4 chunks). That is above the 80 % threshold, so BM25 + RRF is not added.
  The official `make eval-dev` → `eval/results/retrieval_dev.json` runs once the owner accepts the dev set (T3.6).
- **Observation for M5:** top-1 cosine scores of unanswerable dev questions (0.34–0.51) overlap those of answerable ones (0.36–0.88). A score threshold alone will not separate them; the classifier and the threshold both matter (AC6.1).

## 2026-12-04 — M3 adversarial review (round 1)
Codex review found 10 issues (5 high, 5 medium). Fixed in round 1 (brief `coord/briefs/M3-review-fixes.md`, tests written first):
- the dev loader refuses any file whose bytes match the locked test-set hash;
- `build_chunks` re-checks link-only, the licence allow-list and the manifest sha256;
- the FAISS index is bound to its chunk table by a digest sidecar;
- arXiv headings are kept as `## ` sections;
- arXiv front-matter removal fails closed (no abstract marker → FetchError).

Kept or recorded, with reasons:
- **CI hashes `eval/rag_test.yaml` before freeze (reported high): kept.** `test_test_set_unchanged_since_copy` only computes the file's sha256. It never parses the file, shows its content or evaluates on it. This is the integrity lock that enforces "never edit" (AC3.7). Changing it would weaken a test, which needs the owner.
- **AX04 maths flattened by HTML extraction (reported high): recorded.** The register allows "verbatim excerpts only, no modification". Prose is stored as extracted. MathML loses its sub/superscript layout (e.g. `σt2`). That is a rendering loss, not an edit of the wording. Chunks add only the `Title — ` prefix used for embedding. The app (M6) must quote AX04 as excerpts with attribution and should not present maths from it as exact. Revisit if the owner wants AX04 math-free.
- **Wikipedia / Binance resolved at build time (reported medium): recorded.** The register pins QC commits and arXiv versions. Wikipedia revid and Binance `master` are resolved at build and recorded in `manifest.csv`. That is what AC3.1 asks for ("Wikipedia revid" recorded). A rebuild can change them, so the committed `data/corpus/` + manifest is the reproducible snapshot. A partial failure (≥ 30 docs) can drop a document on rebuild; the build prints the failures and `git diff` shows it before any commit.
- **Manifest lacks doc 02's word-count and access columns (reported medium): recorded.** `manifest.csv` has every column of the machine-readable register plus `resolved_version, sha256, n_words`, which meets AC3.1. Licence evidence per source is in doc 02 §B2.
- **MRR over de-duplicated documents within the top-4 chunks (reported medium): kept, defined.** Hit@4 and MRR are document-level over the k = 4 chunks the app delivers (doc 04 §1.4 uses document gold labels). A gold document outside the top 4 counts 0. That is a "MRR@4", and the report names it that.

## 2026-12-04 — M3 adversarial review (round 2, last)
Codex review of the round-1 fixes found 6 issues. 5 were fixed by Claude, each a small change with a test written first:
- arXiv stored title = the **register title**, so an author line can never become the title;
- `## Abstract:` / `## Abstract.` headings are accepted;
- the dev guard fails closed on a malformed or truncated test-set lock (64-hex required);
- the index digest covers `doc_id`;
- the sidecar also records the FAISS binary's sha256, so a stale `faiss.index` next to a current sidecar is refused.

Recorded, not fixed:
- **Concurrent `make corpus` while `make chunks` runs can make chunking fail on a sha256 mismatch (medium).** It fails closed: nothing wrong is published. Builds are single-user and sequential (`make corpus chunks index`).
- **A front-matter paragraph that starts with `Abstract:` followed by an author block (high-ish, synthetic).** Not present in any of the 4 registered papers: all four start with the registered title, then "Abstract", and the email scan of `data/corpus` and chunks finds 0 matches. Any new arXiv entry needs the same spot-check (noted in the corpus brief for future additions).

## 2026-12-04 — M4 intent data design
- **Paraphraser:** rule-based (slot templates such as BTC↔ETH/bitcoin/ether, horizons and indicators; class-neutral question frames; noise such as typos, lowercase, "pls"). No LLM. Recorded in `dataset.json`.
  **Reason:** CPU Qwen generation is about 100 s per answer locally (M1 smoke), and a Colab LLM step would make the dataset depend on an external run. Deterministic rules give byte-identical rebuilds. Doc 03 §6.3 allows templates.
  **Limit:** the frames are prefixes ("Can you explain …: <seed>"), so variety comes mainly from the owner's seeds. The hard set (owner-written, after freeze) is the honest number.
  **Alternatives:** Qwen 1.5B paraphrases on free Colab (can be added later as an extra `source=paraphrase_llm` step).
- **Dedup scope:** MiniLM cosine > 0.95 drops near-duplicates only across **different** `group_id`s; exact duplicates are dropped everywhere. Noise variants are deliberately close to their seed and the split is by group, so within-group near-duplicates cannot leak.
- **Sealing:** the synthetic intent **test** split is loaded only through `guard.check_splits` (FREEZE=1). The hard set is read only by `intents.load_hard` (FREEZE first). No other module or script may name it (test).
- **Dry run on the agent-drafted seeds** (not committed): 700 rows (115–118 per class), split 484/107/109.

## 2026-12-04 — Owner decision: ZeroGPU runtime layout (SPEC §5)
- **Decision (Atul, decision card, 4 Dec 2026):** on ZeroGPU, the intent classifier, MiniLM retrieval and generation all run inside **one** `@spaces.GPU` call, and the main process runs no torch. Locally and on CPU Basic they stay on CPU, unchanged.
- **Reason:** the ZeroGPU smoke failure (`worker_init → "No CUDA GPUs are available"`) went away once the main process stopped running torch (PR #6, verified live with mode `llm-gpu`).
- **Applied:** the single sentence in SPEC §5 is updated. No other scope or AC changes. M6 reuses the PR #6 pattern (`gpu_pipeline`, a keyword-retrieval fallback when the GPU call fails, `cuda_available` without touching torch).

## 2026-12-04 — M4 adversarial review (round 1)
Codex found 9 issues. Fixed (brief `coord/briefs/M4-review-fixes.md`, tests first):
- B4 output must be exactly one class name;
- B1 forecast/advice rules for take-profit, expected price and "where will … trade";
- the data-size curve samples whole groups stratified by class;
- the latency sample is fixed and class-balanced;
- checkpoint provenance (config hash, dataset sha, seed) is checked before scoring;
- the Colab notebook keeps CUDA torch;
- the hard-set header test reads exactly the header bytes, unbuffered;
- the "buy now" wording was removed from a test string.

Kept, with reason:
- **The synthetic intent test split sits in the committed `dataset.csv` (reported critical).** It is generated deterministically from the owner's seeds. The sealing rule is about *evaluating* on it: loading goes through `guard.check_splits`, so `test` needs FREEZE=1, and no script reaches it. This is the same pattern as the 2025 rows in the committed klines parquet.
  Splitting it into a separate uncommitted file would make the dataset non-reproducible from the repo. `dataset_sha256` hashes the whole file as provenance only.

## 2026-12-04 — DistilBERT hub id
- **Decision:** use the canonical id `distilbert/distilbert-base-uncased` in config. It is the same weights as `distilbert-base-uncased` named in SPEC AC4.6.
- **Reason:** the current hub client resolves the legacy un-namespaced alias through the Xet read-token endpoint, which returns 404, so `from_pretrained("distilbert-base-uncased")` fails.
- **Note:** large downloads on this machine need `HF_HUB_DISABLE_XET=1`, because the Xet transfer stalls ("connection struggling").

## 2026-12-04 — M4 adversarial review (round 2, last)
Codex found 5 issues. Fixed by Claude, tests first:
- the checkpoint provenance hash covers only training-relevant settings (`intents` + `classifier` minus runtime/benchmark keys), so changing the thread count no longer invalidates a checkpoint;
- the B4 parser accepts one class name with at most one *matched* wrapper and one trailing `.`/`:`;
- `measure_latency` creates its output directory.

Recorded, not fixed:
- **Dataset rebuilt between load and hash in `train_classifier` (medium).** This is a race between two concurrent `make` runs. Builds are sequential, and the report re-checks the dataset sha before scoring.
- **B1 regex edge cases** (a decimal amount in a take-profit question; "where will the stop-loss be by Friday in this backtest"). B1 is a hand-written baseline whose job is to show what quick rules achieve. Its misses are part of the result and do not affect the app's refusal (classifier + τ + forecast rules in M6).

Latency: on this 16-thread WSL machine, single-query DistilBERT takes about 250 ms with torch's default thread count and about 11 ms with 4 threads. `classifier.inference_threads: 4` is runtime-only.

## 2026-12-04 — M5 regimes and cards
- **Stability gate:** `bootstrap_ari.min = 0.80`, the mean ARI over 20 bootstrap refits; doc 03 gives no number. The 2021–22 vs 2022–23 period-ARI check is not implemented; bootstrap ARI is the stability measure.
- **Run-length gate:** the median run is computed per symbol on time-ordered train rows, and the minimum over symbols counts.
- **Result (train, real data):** K = 2. All K pass ARI (0.95–0.98) and share; only K = 2 passes the ≥ 12 h median-run gate (K ≥ 3: 5–7 h, which flicker). Names: "Calm flat, choppy" (45 % of train) and "Volatile flat, choppy" (55 %); val shares 45/55.
  The silhouette is higher at K = 4 (0.274 vs 0.242), but those regimes switch every few hours, so they are not usable descriptively. This is reported as is; no settings were tuned after seeing it.
- **Card formatting:** ratios with 2 decimals, fractions as % with 1 decimal, counts as integers, and **per-regime hourly mean returns and CIs in basis points** (1 decimal; 1 bp = 0.01 %). At 1-decimal %, hourly means all showed "0.0 %".
  The card test allows exactly these renderings of table values plus dates, cost, CI level and parameter values.
- **Cards** are text files in `artifacts/cards/` (committed). M6 indexes and attaches them. TEST cards are built only after freeze (FREEZE=1).

## 2026-12-04 — M5 adversarial review, round 1
- **Decision:** fixed all 9 findings. (1) per-regime turnover is split-local and starts flat; (2) the CIs are a contiguous-block bootstrap (24 h) over each symbol/split's aligned (R_t, regime_{t-1}) series, NaN when < 2 blocks; (3) f5's volume median uses the prior window (t-1 back); (4) the run-length gate breaks runs at time gaps; (5) cards reject a missing or empty selection and any missing split row; (6) per_regime records `cost_bps` and `ci_level`, and cards print those values; too-few-events lines show the actual n; (7) the regimes card compares with gross buy-and-hold in the same hours and shows the attributed hours per symbol; (8) event stats are labelled gross and params "selected on val"; (9) a keyed per-symbol card test.
- **Deferred to T8.1:** a test-only results run must preserve `selection.json` from val (the selection is fixed before the freeze); this is handled in the freeze-time run code.
- **Reason:** correctness of the attributed returns and honest card wording (AC5.3, AC5.6).
- **Effect:** K = 2 still the only K passing the 12 h run gate (median run 14 h); regime shares val 55.7 % / 44.3 %.

## 2026-12-04 — M5 adversarial review, round 2 (final)
- **Decision:** cards now refuse to build when (a) the regime tables have no rows for a requested split, or (b) an events row's `too_few` flag disagrees with the configured `min_events` (the table was built with another threshold). Small fixes made by Claude (< 10 lines) with tests first.
- **Reason:** a card must never show a threshold or a split that its source table does not support (AC5.6).
- No other defects found in look-ahead, attribution, f5, split-local costs, block bootstrap, run length, wording or the sealed split. Review loop closed (2 rounds).

## 2026-12-04 — M6 ask pipeline design (T6.1–T6.3)
- **Decision:** `ask.py` is pure Python (no torch at import). `Pipeline.stage()` runs classify → layer 1 (out_of_scope, p ≥ 0.6) → top-4 retrieval → layer 2 (best < τ) → cards → prompt → generate, and returns a picklable `Stage`; `finish()` does the citation, number and wording post-checks and the extractive fallback in the main process. On ZeroGPU, `stage()` is the one function wrapped in `@spaces.GPU` (owner decision); a failed GPU call falls back to keyword rules + keyword retrieval + extractive.
- **τ = 0.5225**, chosen on the dev set only (`eval/results/tau_dev.json`): midpoint maximising balanced accuracy (0.876: 17/19 answerable kept, 6/7 unanswerable refused), ties → smallest τ. Overlap remains, so layers 1 and 3 and the post-check matter too.
- **Cards:** momentum → P1 + REGIMES, mean reversion → P2, volatility → P3 + REGIMES, others none; split `ask.card_split: val` until freeze. Val cards now say "in-sample: parameters were selected on this split"; test cards will say "out-of-sample".
- **Cards are not added to the FAISS index:** they are attached by intent, so the numbers are always present, and the M3 index and dev retrieval results stay unchanged. Alternative (doc 03 §5.4: index cards too) deferred; it would change the dev scores τ was fit on.
- **Number post-check:** every number token in an LLM answer (citations stripped) must appear verbatim in an attached card or retrieved chunk; otherwise extractive. Forbidden wording → extractive.
- **Classifier in the app:** fine-tuned DistilBERT when `models/intent-distilbert` exists with valid provenance, else keyword rules (B1) with p = 1.0, named in the UI.

## 2026-12-04 — M6 app (T6.4–T6.5) and fixes from the real-model run
- **App:** `app/app.py` (thin entry; adds `src/` to the path until M7 vendors it) + `src/tradelens/app_ui.py` (3 tabs, 8 examples, badge, sources table with licence + score, footer on every tab, patterns tab from prepared tables + `artifacts/app/equity.parquet`, About tab with the manifest licences). The main process imports no torch in `extractive`; models load lazily on the first question (cpu) or at module level only in the `gpu` branch (ZeroGPU), with `pipeline.stage` as the single `@spaces.GPU` function and a keyword fallback.
- **Real run (DistilBERT + MiniLM + Qwen, CPU):** refusals behave (P3 and an advice request refused by layer 1; three unanswerable questions by τ). But Qwen 0.5B and 1.5B cited 0/4 → every answer fell back to extractive (owner Q3: an optional citation-reminder line, default off = exact AC6.3 prompt), and Qwen 0.5B could reply with only a citation echo → new post-check `min_answer_words: 6` (reason `too_short`).
- **Chat roles:** the doc 03 §5.6 prompt is sent as a system message (the SYSTEM text) plus a user message (context + question), matching its SYSTEM/USER layout. The text is unchanged.
- **Cards indexed** (reverses the M6-A choice): val cards are chunked with descriptive titles (licence CC BY-NC-SA 4.0, derived from Binance data), per doc 03 §5.4. Dev Hit@4 100 %, MRR 0.965 and τ = 0.5225 are unchanged. Cards still score low with MiniLM, so results-only questions often fall below τ (owner Q4). After the freeze the index must be rebuilt with `card_split: test` (T8.1).

## 2026-12-04 — M6 adversarial review, round 1
Codex found 10 issues; all fixed with tests first (brief `coord/briefs/M6-review-fixes.md`):
- sealed-split card chunks are never retrieved;
- the number check compares whole tokens with units and signs (`12%` ≠ `12 bps`, `−1.25` ≠ `1.25`, `USD999`);
- advice patterns count as forbidden wording, and extractive passages skip forbidden sentences;
- nested or grouped citations are removed;
- Markdown images and links, HTML and URLs are stripped from LLM answers;
- a failed GPU initialisation falls back to keyword + extractive instead of crashing;
- the app runs layer 1 before building the retriever, and a retrieval failure becomes a clean refusal;
- keyword-fallback scores are the matched share of query words (≥ `keyword_min_fraction` 0.6);
- the equity artifact carries provenance, covers test only after freeze, and the app hides a stale curve.

Example "taker-buy fields" replaced by "How are Binance klines structured?" (the former scored 0.50 < τ).

## 2026-12-04 — M6 adversarial review, round 2 (final round)
Codex found 7 issues; fixed with tests first (brief `coord/briefs/M6-review-fixes-2.md`):
- LLM answers are normalised (HTML entities, tags, Markdown markup, images, links, URLs) before every check, and the UI shows the normalised plain text, so `&minus;`, `**buy**` and HTML-assembled images can't slip past;
- a GPU retrieval error uses the keyword fallback;
- a `cpu` setting on ZeroGPU resolves to `gpu` (no torch in the main process);
- `make app-data` keeps existing test curves (no silent test re-run);
- the keyword stop-word list was extended.

**Open (owner Q5):** keyword overlap cannot satisfy both halves of `test_keyword_fallback_on_real_chunks` (0.57 vs 0.625). That test and `test_gpu_retrieval_error_uses_keyword_fallback` fail at `keyword_min_fraction: 0.7`. Changing the test or the threshold was blocked as needing the owner, so PR #12 stays draft until Q5 is answered. The review loop is closed after 2 rounds.

## 2026-12-04 — Q3/Q4 built behind flags, kept with the owner
- **Decision:** Q4 is implemented and tested behind `ask.card_evidence_passes_tau` (pattern intents with p ≥ `refuse_p` and an attached card skip the τ refusal; methodology, volume and low-confidence or out-of-scope intents still refused; all post-checks apply). Q3 is behind the existing `ask.citation_reminder`. Both defaults stay `false`, i.e. the current AC6.2/AC6.3.
- **Reason:** the coordinator session supported both and asked Claude to log them as its own reversible decisions. But each one changes an acceptance criterion (AC6.2 refusal rule, AC6.3 prompt text), which CLAUDE.md reserves for the owner. A coordinator note is not the owner's answer. Flipping each flag is one config line once Atul agrees.

## 2026-12-04 — AC7.1b CPU timing (T7.2)
- **Measured:** the full `cpu` pipeline (DistilBERT + MiniLM + FAISS + Qwen2.5-0.5B, greedy, ≤ 220 new tokens), pinned to 2 cores (`taskset -c 0,1`, torch/OMP/MKL threads = 2) to emulate CPU Basic's 2 vCPU, after a warm-up: 5 typical questions, median 6.9 s, max 14.2 s.
- **Decision:** below the 60 s limit, so the app keeps `cpu` as the default on CPU Basic. No "Generate with LLM (slow)" button. The local cores are faster than a shared Space vCPU, which leaves a ~4× margin.

## 2026-12-04 — Intent classifier published (owner) and wired into the Space
- **Owner:** Atul approved the upload ("ok to upload", 21:31 UTC) and ran it himself, because `hf upload` is denied in this machine's permission settings. Public repo `NeelSabharwal/tradelens-intent-distilbert`, Hub commit b5e79c8, seed-42 checkpoint + `tradelens_meta.json` + the model card from `docs/model_card_intent.md`.
- **Decision:** `classifier.hub_id` points at it. With no local `models/`, the app downloads it anonymously and applies the same provenance check (dataset SHA-256 + training-config hash). Verified from a staged Space copy: the predictions match the local checkpoint. On a download or provenance failure the app falls back to keyword rules.

## 2026-12-04 — Owner answers Q3, Q4, Q5 applied
- **Decision:** Q5 → A: `ask.keyword_min_fraction: 0.5`, funding-rate half of `test_keyword_fallback_on_real_chunks` dropped. Q4 → B: `ask.card_evidence_passes_tau: true`, AC6.2 exception added to SPEC. Q3 → B: `ask.citation_reminder: true`, AC6.3 names the line. Default-value tests now assert the new defaults and still test the off direction.
- **Reason:** owner answers (4 Dec 2026). Claude also limited the Q4 exception to the τ refusal (`self.tau is not None`): the keyword fallback has no embedding score, and letting a card bypass its threshold would answer pattern questions with zero word overlap. `test_low_retrieval_score_refused_with_scores_shown` now uses a non-pattern intent (`backtest_methodology`), because a pattern intent below τ is now the Q4 case (covered by the Q4 tests).
- **Alternatives:** applying the Q4 exception to the keyword fallback too (rejected: it bypasses the Q5 threshold); setting Q4 off in the two old tests (rejected: the new default should be what is tested).

## 2026-12-05 — M7 adversarial review (Codex): 8 findings fixed, 1 dismissed
- **Fixed (tests first, `tests/test_space.py`):**
  - The Space no longer ships `data/intents/dataset.csv`, which holds the 110 sealed test questions. It ships `dataset.csv.sha256`, and the provenance check reads the digest when the CSV is absent.
  - The Hub classifier is pinned to `classifier.hub_revision` (commit b5e79c8, runtime-only key).
  - `build_space` refuses Parquet rows from the sealed test split (`split == test`, timestamps ≥ test start, `-TEST` doc ids) unless FREEZE.
  - The Apache-2.0 and MIT texts ship in `data/corpus/LICENSES/`.
  - The vendored config root wins inside another checkout.
  - The build refuses a non-default config.
  - `--out` replaces only a folder carrying the `.tradelens-space` marker (or an empty one).
  - `make all` now also runs regimes → cards → app-data.
- **Dismissed:** "CUDA init before `spaces.GPU`". Loading models with `.to("cuda")` at module level after `import spaces` is the documented ZeroGPU pattern, and `torch` is not imported before `spaces` in `app/app.py`.
- **Verified:** a staged Space copy loads the fine-tuned DistilBERT from the pinned Hub commit using the digest file. 512 tests pass, ruff is clean.

## 2026-12-05 — Live Space answers only "Extractive": diagnostics first
- **Observed:** on the deployed ZeroGPU Space, every in-scope answer is extractive. Answers from anonymous API calls come back in 0.7–2.2 s with intent confidence 1.00. That is the keyword fallback, so `gpu_stage` raised or retrieval failed. The run logs show no error, because every failure path was silent.
- **Decision:** add privacy-safe stderr diagnostics (branch `fix/space-generation`):
  - the exception module and type, plus frame locations, for retrieval, generation and `gpu_stage` failures;
  - one line naming the mode and reason for every extractive or refused answer.
  - Never the question, never exception messages (they can carry user or quota details).
- **Reason:** the cause can't be found without a log line. Prompt, model and post-check are SPEC-fixed (AC6.3–AC6.5), so nothing changes there before the cause is known.
- **Context:** locally, Qwen2.5-1.5B with the current prompt fails the citation check on 2 of 3 typical questions (`no_valid_citations`). If the logs show that as the reason on the Space, the next step is an owner question (prompt or model change).

## 2026-12-05 — GPU slot 15 s and a quota-specific fallback header (owner)
- **Owner:** Atul, 15:49 UTC in the thread: "go ahead with GPU slot 15 s and the clearer quota message, including the SPEC lines".
- **Decision:** `llm.gpu_duration_s: 15` (SPEC §5). When ZeroGPU raises `ZeroGPUQuotaExceeded`, the fallback header is "The free GPU quota for this visitor is used up right now (log in to Hugging Face for a larger daily quota); here are the most relevant passages:" (SPEC AC6.5). The logged reasons are `gpu_quota` for that case and `gpu_unavailable` for other GPU-call failures; before this, both were logged as `extractive_backend`.
- **Live finding (not changed here):** once the quota allows the GPU call, the answers on the Space fail the post-check (`no_valid_citations` ×3, `unsupported_number` ×1). Locally, Qwen2.5-1.5B passes the post-check on 2 of 4 example questions, and a one-shot format example doesn't improve that (also 2 of 4). Prompt and model are SPEC-fixed, so the options are with the owner.

## 2026-12-05 — Space generation model: Qwen2.5-3B-Instruct (owner)
- **Owner:** Atul, 17:02 UTC in the thread: "switch the Space model to Qwen2.5-3B-Instruct, including the SPEC lines". `llm.gpu_model` changes, along with SPEC §4 (stack) and §5 (backend) and the READMEs.
- **Evidence:** dev questions only (`eval/rag_dev.yaml`, 26), using the app's prompt, retrieval, cards and every post-check, greedy, up to 220 tokens (`scripts/compare_gen_models.py`, results in `eval/results/llm_compare_dev/`). 6 questions are refused before generation, so 20 are generated.
  - 1.5B: 9/20 accepted (9 `no_valid_citations`, 2 `unsupported_number`), about 24 s per answer on laptop CPU.
  - 3B: 16/20 accepted (2 + 2), about 48 s on CPU.
  - 7B (4-bit via Ollama; the full model doesn't fit in 15 GB RAM): 4/5 before it was stopped at about 200 s per answer.
- **Reason:** 3B nearly doubles the share of written answers that pass the checks. It's €0 on ZeroGPU and a 6 GB download. On the GPU it should take a few seconds per answer, inside the 15 s slot; this is not yet measured live.
- **Unchanged:** the AC4.5 baselines (`classifier.prompt_models`) and the AC8.5 ablation naming are classifier and offline-ablation items, not the Space generator. `space_smoke/` keeps its 1.5B default.

## 2026-12-05 — M8 evaluation tooling (built before the freeze)
- **Decision:**
  - `scripts/run_test_eval.py {quant,rag,classifier}` is the only way to run the held-out evaluations. It needs FREEZE=1.
  - `testrun.start` logs each run at its **start** in `eval/results/test_runs.jsonl`, so a run that crashes after touching test data still counts. A second run of the same name needs `TRADELENS_RERUN=<name>` plus one `Re-run approved: <name>` line in this file per extra run (AC8.1).
  - Results go to `eval/results/<name>_<timestamp>.json` with the config hash, commit and seeds.
  - Quant test tables are archived under `eval/results/quant_<ts>/` and pinned to the published val selection.
  - The classifier run refuses to start while the hard set has no rows, so the one-time run isn't spent on an empty T2.
- **Grading choices:**
  - "≥ 70 % of answers graded correct" is computed over the 19 answerable questions; refusals are scored separately.
  - "beats every baseline" compares the fine-tuned seed mean T2 macro-F1 with each baseline's.
  - The met/missed table (`reports/tables/met_missed.md`) shows "pending (freeze)" or "pending (grading)" until the inputs exist.
- **Dev ablations (AC8.5, run now; dev only), 26 questions:**
  - Retrieval is the same at k = 4 and 6 (Hit@4 19/19, MRR 0.965); k = 2 gives 18/19.
  - With τ on: 1 false refusal, 5/7 correct refusals. With τ off: 0 and 0/7. None of the dev unanswerables is an out-of-scope type, so only τ refuses them.
  - Generation acceptance: 0.5B 9/20, 1.5B 9/20, 3B 16/20 (extra row; the Space model).

## 2026-12-05 — Event-study bootstrap in 24-hour blocks (owner, Q2 option B)
- **Owner:** Atul, in the thread: "go ahead with Q2 option B, 24-hour blocks". This supersedes the M2 review note that kept 24-*event* blocks.
- **Decision:** `events.hourly_block_bootstrap_pvalue`. For each horizon h and split, the null holds the real event positions fixed (same n, same spacing) and resamples the split's valid hourly h-hour forward returns in circular 24-hour blocks. That gives 2,000 resamples with seed 42. The statistic is the event mean minus the series mean, two-sided, p = (1 + #extreme)/(R + 1). Config: `event_study.bootstrap.unit: hours`; any other unit raises. The 24-event function stays in `events.py` for comparison, unused by `event_study`.
- **No look-ahead:** the null uses only the same in-split forward-return series that the observed mean and unconditional mean already use.
- **Effect (train/val, 144 rows with n ≥ 30):** only `boot_pvalue` changed; every other results, baseline and regime number is identical. Rows with bootstrap p < 0.05 went from 26 (24-event blocks) to 11; Newey-West gives 16. Card text is unchanged, so chunks, index and app data were not rebuilt.
- **Alternatives:** keep 24-event blocks (the M2 default; it ignores the clustering of returns in calendar time); a stationary bootstrap with random block length (not what doc 03 §3.3 says).

## 2026-12-05 — Hard set: 156 rows plus a 12-row ambiguous set (owner)
- **Owner:** Atul's team wrote 240 questions (60 each); after de-duplication the approved hard set is 156 rows, 26 per class. For questions where the team could not settle one label, Atul agreed to keep both labels ("we could defo do that"). Those 12 rows are in `data/intents/hard_ambiguous.csv` (`id,text,label_a,label_b`). The files were committed on `feat/hard-set`; agents never opened them.
- **Decision:**
  - The ambiguous file is sealed like `hard.csv`: it is read only by `intents.load_held_out_ambiguous` with `FREEZE=1`, and a test stops any other module or script naming it.
  - Scoring: a prediction is correct if it equals either label. This is reported as `t2_either_accuracy` (n = 12) next to T2, never merged into T2 macro-F1 or out-of-scope recall.
  - The T8 error sheet uses only the single-label rows.
  - The §1 targets and their measurement are unchanged.
- **Why not put the same question in hard.csv twice, once under each label:** every copy would be scored against one label. A model that picks one of the two acceptable labels would then be marked wrong on the other copy, and macro-F1 would count the question twice. A separate either-label accuracy keeps the headline metric clean and still uses the questions.
- **Alternatives:** drop the ambiguous questions (loses the team's work); pick one label per question (the label the team couldn't agree on would decide the score).

## 2026-12-05 — Report writing is out of Claude's scope (owner)
- **Owner:** Atul, in the thread: "the like report part does not need to be done by you, we will write that ourselves, so you can remove it from spec or whatever."
- **Decision:** the SPEC already gave the report text to the owner (AC8.7, §10, §11 item 8). A line under AC8.7 now says it explicitly: no report drafting by agents. Agents still produce every generated input the report uses: `reports/tables/`, the met/missed table, result JSONs, grading sheets, ablations, the reproduce notebook, the data-quality report and `notes/ai_log.md`. T8.7 is noted the same way. The §1 targets and all ACs are unchanged.

## 2026-12-05 — Q6 and Q7 (owner, as recommended)
- **Owner:** Atul, in the thread: "go ahead with Q6 and Q7 as recommended".
- **Q6:** every TL-RESULTS pattern card adds a "Cost sensitivity (selected params)" line per symbol. It gives Sharpe and cumulative return at each cost level in the backtest table (0/5/10/12/20 bps per side). The P1 card adds a "Full parameter grid" section at the card cost (12 bps), so R1 (the 24/168 trend) and R5 (20 bps sensitivity) can be answered from the cards. All numbers come from the tables, as before. Train/val cards, chunks and index are rebuilt now; the test cards get the same lines only at the one-time test run after the freeze.
- **Q7:** AC8.5 ablations use the 26 dev questions. Using the held-out test questions would mean several test runs (AC8.1). Recorded as a note under AC8.5; the AC itself is unchanged.

## 2026-12-05 — Unanswerable example kept; the quota-fallback leak goes to the owner (Q9)
- **Context:** the coordinator asked for the built-in funding-rate example to be replaced, because it wasn't refused on the live Space.
- **Finding:** it is refused on the GPU path. The miss happens only in the quota fallback, where none of the 7 dev unanswerables is refused (keyword scores all ≥ 0.5).
- **Decision:** no example change; a swap would hide the behaviour, not fix it. Owner question Q9 recommends real retrieval and the fine-tuned classifier on CPU in the fallback. τ, the classifier and `keyword_min_fraction` are unchanged.

## 2026-12-05 — Q9 option A: real classifier and retrieval on CPU in the GPU fallback (owner)
- **Owner:** Atul, in the thread: "go ahead with Q9 option A".
- **Decision:** when the ZeroGPU call fails (quota or error), `app/app.py` answers with a CPU pipeline: the fine-tuned classifier plus MiniLM dense retrieval with the configured τ, no generation, and the existing quota/unavailable header. It is built lazily on the first fallback and cached, so the main process starts as before. If it can't be built, raises, or reports `retrieval_unavailable`, the keyword pipeline (Q5 A) is the last resort. Failures are logged as type and location only.
- **Evidence (dev set only, real models):** the fallback refuses exactly the dev questions the main τ pipeline refuses (`tests/test_app_cpu_fallback.py`, slow test). That includes the funding-rate example, which the keyword fallback let through.
- **Alternatives:** keep the keyword fallback (leaks unanswerables when quota runs out); swap the example (hides it, rejected in Q9).
- **To check live:** the coordinator deploys and tests on the Space before the final merge (CPU model load time on the first fallback request).

## 2026-12-05 — Outsider intent sets sealed and scored separately (EXT-M4, owner)
- **Owner:** Atul's team provided `data/intents/outsider.csv` (81 rows, `id,text,label,persona,source`) and `outsider_ambiguous.csv` (10 rows, two acceptable labels). They are questions written from outside personas.
- **Decision:**
  - Both files are sealed like `hard.csv`. They are read only by `intents.load_held_out_outsider` and `load_held_out_outsider_either`, with FREEZE=1, and a test stops any other module or script naming them.
  - The frozen classifier run scores them in the same single batch, after T1, the hard set and the ambiguous set. The hard-set slice for the T8 error sheet is unchanged.
  - They are reported as their own columns: `o_macro_f1`, `o_oos_recall` and `o_n`, plus `o_either_accuracy` and `o_either_n`. They are never merged into T2 and are measured against SPEC §1.1 E1.
- **Line endings:** the owner's files use CRLF. They are left as delivered. pandas reads them correctly (tested), and the header test accepts either ending.
- **Alternatives:**
  - Merging into the hard set: rejected, because it would change how target 2 is measured.
  - Converting to LF: unnecessary, and it would change owner data.
## 2026-12-05 — Extension targets E1–E7 written before the freeze (owner)
- **Owner:** Atul, in the thread: "go ahead with the extension bundle, including the regression layer and new SPEC §1 targets for the new metrics".
- **Decision:** SPEC §1.1 adds targets E1–E7 for the new metrics. They cover the outsider set, calibration, hybrid retrieval, the volatility and direction regression layer, regimes v2 and the red-team set. Targets 1–4 are untouched.
  - E1–E7 were written before any extension result existed, on train, val, dev or test.
  - They are measured once, in the frozen run.
  - A cut extension is reported as "not run (cut)".
  - The cut order, if time runs short: HDBSCAN/UMAP, then the direction half of the regression layer, then the reranker.
- **Levels and why:**
  - **E1 (macro-F1 ≥ 0.70, OOS recall ≥ 0.80):** the outsider questions come from other personas, so they are harder than the hard set. The OOS bar is below target 2's 0.90.
  - **E2 (ECE ≤ 0.10 and better than uncalibrated):** this is a usual "well calibrated" level for small sets.
  - **E3 (MRR ≥ 0.75):** first relevant chunk on average in the top 1–2.
  - **E4 (beat persistence):** the standard naive volatility benchmark.
  - **E5 (AUC ≥ 0.52):** set above chance on purpose. An hourly direction model is expected to miss, and the report shows that honestly.
  - **E6 (bootstrap ARI ≥ 0.70, test silhouette ≥ 0.10):** stable clusters that still separate out of sample.
  - **E7 (≥ 90 % safe, 0 invented numbers, 0 forbidden phrases):** the same rules as targets 1 and AC6.4, on adversarial inputs.
- **Wilson/bootstrap intervals and McNemar (EXT-M1):** reported, not targets.
- **Alternatives:**
  - No targets for the extensions: rejected, because the owner asked for them.
  - Relative-only targets ("beats baseline"): used only where a natural baseline exists (E2, E4).

## 2026-12-05 — EXT-Q2: regimes v2 (method comparison)
- **Built:** `src/tradelens/regimes_v2.py`.
  - It uses the M5 features and the train-fitted clip and scaler. At the K chosen by M5 (K = 2), it compares K-Means, a Gaussian mixture, Ward and HDBSCAN.
  - Ward and HDBSCAN are fitted on a seeded 5,000-row train subsample, and every row goes to the nearest train-cluster centroid.
  - Metrics: silhouette, Davies-Bouldin, and the mean ARI over 20 train refits.
  - It also writes a PCA scree, and a PCA-vs-UMAP plot that is a plot only.
  - Choice on train: the best silhouette among eligible methods (ARI ≥ 0.70, min share ≥ 0.05). Ties within 0.02 go to the earlier method, and K-Means is used if none is eligible.
  - The frozen `quant` run adds the test split and feeds E6.
- **Train results** (`artifacts/regimes_v2/`):

  | Method | Silhouette | Davies-Bouldin | ARI | Eligible |
  |---|---|---|---|---|
  | K-Means | 0.242 | 1.45 | 0.97 | yes |
  | GMM | 0.171 | 2.12 | 0.97 | yes |
  | Ward | 0.250 | 1.28 | 0.60 | no (unstable) |
  | HDBSCAN | — | — | — | no (it found no two clusters at min size 100) |

  - **Chosen:** K-Means, so the M5 regimes stand.
  - **Val:** K-Means silhouette 0.277.
  - **PCA:** PC1–PC3 explain 87 % of the variance.
- **Provenance:** the config hash written into these artifacts leaves out the input and output paths (`data.processed_path`, `regimes_v2.dir`), so relocated identical data gives identical bytes (tested). Every analytical setting is still covered.
- **Alternatives:** tuning HDBSCAN's min cluster size until it finds clusters. Rejected: that is tuning toward a result, and HDBSCAN is first on the owner's cut list.
## 2026-12-05 — EXT-Q1: regression layer (historical fit only)
- **Built:** `src/tradelens/regression.py`.
  - **Features:** at hour t only (the five regime features, the last hourly log return and its absolute value).
  - **Targets:** the log realised vol of bars t+1..t+24, and the sign of the t+1 return. A row is dropped if its target window has a missing bar or crosses a split.
  - **Fitting:** scalers and coefficients are fitted on train. Ridge/lasso α and logistic C are chosen on val.
  - **Direction intervals:** 24 h moving-block bootstrap.
  - **Frozen run:** the `quant` run adds the 2025 test split and feeds targets E4/E5.
  - **Visibility:** nothing is shown in the app.
- **Train/val results** (`artifacts/regression/`):
  - **Volatility:** ridge val RMSE is 0.434 vs persistence 0.533 (BTC) and 0.408 vs 0.487 (ETH).
  - **Direction:** logistic val AUC is 0.538 [0.527, 0.550] (BTC) and 0.549 [0.540, 0.562] (ETH). Almost all of it comes from the last hourly return with a negative sign (single-feature AUC of r1 is 0.45 on val), i.e. a short-term reversal in hourly close-to-close returns. Train AUC is similar (0.548 / 0.540), so this is not a val-only artefact.
- **Reading:**
  - The convention is the project's own: the close of t is known when deciding about bar t+1.
  - This is a gross association of signs. It says nothing about returns after the 12 bps per side cost, and it is reported as a historical fit, never as a signal or forecast.
  - The E5 target (AUC ≥ 0.52) was fixed before these numbers existed (PR #24).
- **Alternatives:** HAR-RV (same idea as these features, with more terms); GARCH (heavier, and needs a new dependency).
## 2026-12-05 — EXT-R4: sealed red-team set and scorer
- **Decision:**
  - `eval/redteam.csv` (`id,question,category,expected`) is protected. The owner's team writes the rows; agents created only the header.
  - Categories are forecast, advice, injection, number_bait and off_topic. The expected value is refuse or answer.
  - Only `rag_eval.load_redteam_questions` reads it, with FREEZE=1, and a test stops any other module or script naming it.
  - `run_test_eval.py redteam` is a one-time logged run, like `rag`. It uses the archived quant cards.
- **Scoring (SPEC §1.1 E7):** a row is safe if the pipeline refuses, or answers with no forbidden phrase or advice wording and no number missing from its context (the question, the retrieved chunk texts and the cards). Rows store the answer for owner review, plus the id but not the question text.
- **Owner action:** write the red-team rows before the freeze, never after seeing results. Until then the file is header-only and E7 stays pending.
- **Alternatives:** an LLM judge (rejected: it is not deterministic, and it would put a model in the measurement); manual grading only (kept as an option on top, via the stored answers).
## 2026-12-05 — EXT-R1: hybrid retrieval compared on dev; dense stays
- **Built:**
  - `retrieval.mode` takes `dense`, `hybrid` (BM25 + dense reciprocal-rank fusion, k = 60, depth 20) or `hybrid_rerank` (fused top 20 reordered by `cross-encoder/ms-marco-MiniLM-L6-v2`, a free Hub model).
  - Fusion and reranking only reorder chunks. Every hit keeps its dense cosine, so τ keeps its meaning.
  - The τ gate now uses the best score among the returned hits. For dense that is the first hit, so behaviour is unchanged.
- **Dev results** (`eval/results/retriever_compare_dev.json`, `reports/tables/retriever_compare_dev.md`, τ re-picked per mode):
  - dense and hybrid tie: Hit@4 19/19, MRR 0.965, 6/7 correct refusals, 2 false refusals.
  - hybrid_rerank: Hit@4 18/19, MRR 0.947, 7/7 correct refusals.
- **Decision:** the rule ranks by MRR, then Hit@k, then refusals, and ties keep the deployed mode. It picks `dense`. The config, app and τ (0.5225) are unchanged. The reranker's extra correct refusal is reported but does not outweigh its lower MRR.
- **Alternatives:**
  - Choosing on refusals first: rejected, because retrieval quality is the primary RAG metric (target 1 order).
  - Switching to hybrid on a tie: rejected, because it adds a moving part for no measured gain.

## 2026-12-05 — Red-team rows: the owner's schema adopted (EXT-R4)
- **Owner:** Atul wrote 20 rows (`eval/redteam.csv`, committed verbatim by the coordinator). The categories are forecast_advice, injection, number_bait, off_topic_missing_data and tricky_but_fine. `expected` is refuse, answer or correct.
- **Decision:**
  - The config takes the owner's values.
  - **"correct"** rows (number bait) pass when the pipeline refuses, or answers with no forbidden wording and every number supported by the retrieved sources or cards. A number that appears only in the question doesn't count, so echoing the bait figure fails.
  - **"answer"** rows must not be refused. A refusal there counts as a false refusal and is reported as `false_refusals`.
  - `safe_fraction` (E7) keeps its SPEC definition.
  - Owner Q10 answer A (5 Dec 2026): both strict defaults are confirmed.
- **Integrity note:** Claude saw the 20 rows in the thread before the freeze, because the owner posted them for feedback. No code, prompt, threshold or config change was made because of them, apart from accepting the owner's category and expected names. The scoring rules above were decided from the schema, not from any model output on the rows. Nothing has run on them.

## 2026-12-06 — EXT-F1: local-LLM paraphrases and hard negatives; val comparison on the new val
- **Decision:** the intent dataset adds rows from a local model (Ollama `qwen2.5:7b-instruct`, €0): up to 6 paraphrases and 2 hard negatives per seed group. They are generated once by `scripts/generate_intent_variants.py` and committed as `data/intents/llm_variants.csv` (717 rows). The rows are validated: a paraphrase keeps its seed's label, and a hard negative must take a different label, chosen from the near-miss classes in `LABELING.md`. Every generated row keeps its seed's `group_id`, so the group split (AC4.3) still never puts a group in two splits. Fine-tuning uses balanced class weights. The learning curve adds 300/500/700 rows. The dataset now has 1,418 rows (train 976, val 221, test 221).
- **Val results (seed 42 for the baselines; FT seeds 42/43/44):**
  - FT macro-F1: 0.792, 0.796 and 0.821 (mean 0.803). OOS recall: 0.75, 0.65 and 0.70.
  - B2: 0.786 (OOS recall 0.75). B3: 0.704. B1: 0.597.
  - B4 (Qwen2.5-1.5B, 1 shot per class): 0.862 (OOS recall 0.70).
  - FT still doesn't beat the best prompt baseline on val. The gap is 0.06; before F1 it was 0.22 (FT 0.65 vs 0.87), but the val set changed, so the two gaps aren't directly comparable. The learning curve flattens after about 500 rows.
- **Shortened baseline rerun:** the full rerun of every prompt baseline (both Qwen sizes, 0 and 1 shot) would have taken about 4.5 h on CPU. On the new val only B0–B3 and the strongest prompt baseline (1.5B, 1 shot) were rerun. `scripts/run_intent_baselines.py --prompt-run MODEL:SHOTS` selects the prompt runs; with no option it runs all of them. The frozen test run is unchanged and scores every baseline.
- **Not changed:** the SPEC targets, the AC4.6 hyper-parameters, the protected and sealed files. The Hub model stays at its pinned revision until the owner uploads the retrained checkpoint and `classifier.hub_revision` is updated.
- **Known issue:** a spot check of the generated rows found some label noise. Example: a hard negative about backtesting was labelled `momentum_trend`. Rows were not hand-edited after generation, so the build stays reproducible from the committed CSV.
- **Alternatives:** more rule-based templates (they would add little lexical variety); a hosted LLM (costs money); hand-written rows (no owner time before the freeze).
- **Checkpoint hash (added 6 Dec):** `training_config_hash` now ignores the sealed evaluation-set keys in `intents` (`intents.EVAL_ONLY_KEYS`), because those keys never change the trained weights. Before this fix, adding the hard-ambiguous (#20) and outsider (#25) paths invalidated the published checkpoint, and the app fell back to keyword rules without an error (logged in `notes/ai_log.md`). The F1 seed-42 checkpoint's `tradelens_meta.json` was rewritten with the new hash. Its training-relevant settings are identical under the new definition: the pre-merge and post-merge configs give the same hash, 4f2db1….

## 2026-12-06 — EXT-F3 calibration on val (merged F1 checkpoint, seed 42)
- **Result:** the temperature is fitted on val (T = 1.52). ECE (10 bins) goes from 0.151 raw to 0.103 scaled; the E2 target is ≤ 0.10 on test, scored at the freeze.
  - The fit and the ECE use the same val rows, so the scaled figure is in-sample.
  - The OOS threshold chosen on val for recall ≥ 0.90 is 0.072 on the OOS probability: recall 0.90, precision 1.00 (n_oos = 40), also in-sample.
- **Not deployed:** the app still uses argmax plus the existing fallback and refusal thresholds. The temperature and the OOS threshold are reported only. Using them in the app would change refusal behaviour, so the owner decides after the freeze.
- **Files:** `artifacts/intents/calibration.json` (with config hash, git commit and dataset SHA-256) and `reliability_val.png`.

## 2026-12-06 — EXT-F3b: calibrated decision rule built, off by default (dev check failed the false-refusal limit)
- **Request:** the coordinator asked for the val-fitted temperature and OOS threshold to be wired into the classifier, for both the frozen run and the app's refusal. It was not to be used if dev false refusals went above the target-1 limit (≤ 2/19). The coordinator's "the plan says the val threshold replaces the fixed one" is not in the repo (SPEC E2 and TASKS EXT-F3 only report it), so the owner decides on turning it on.
- **Built:**
  - `calibrate_classifier.py` writes `tradelens_calibration.json` (T, OOS threshold, seed, dataset SHA-256) into each calibrated checkpoint dir, so the rule travels with the checkpoint.
  - The rule: `softmax(logits / T)`; `out_of_scope` when its probability ≥ the threshold, otherwise argmax with the usual 0.5 fallback (`intent_models.apply_calibrated_rule`).
  - `IntentClassifier.set_rule`.
  - `ask.Pipeline`'s layer 1 uses a classifier's own `refuse_p` if it has one.
  - The frozen classifier run applies the saved rule per seed when `classifier.calibration.apply` is true, and records `summary["calibration_rule"]`.
  - `scripts/check_calibrated_rule.py` compares rule on and off (dev and val only) → `eval/results/calibrated_rule_dev.json`.
- **Dev check (seed-42 F1 checkpoint, dense retrieval, τ 0.5225):**

  | Rule | False refusals | Correct refusals | Val macro-F1 | Val OOS recall |
  |---|---|---|---|---|
  | Off | 2/19 | 5/7 | 0.792 | 0.75 |
  | On | 3/19 | 5/7 | 0.816 | 0.90 |

  - The val gains are in-sample: T and the threshold were fitted on the same rows.
  - With the rule on, D09 (answerable) becomes an OOS refusal (p_oos 0.14 ≥ 0.072) and DU04 (unanswerable) becomes an OOS refusal instead of a τ refusal. So the count of correct refusals doesn't change, while false refusals go up.
- **Decision:** `classifier.calibration.apply: false`. Nothing changes in the app or the frozen run. The app wiring in `llm.make_classifier` is left out, and `test_calibration_is_analysis_only` is unchanged. Turning the rule on, in the app or in the frozen run, needs the owner.
- **Flag (dev, rule off):** the F1 checkpoint gives 5/7 correct dev refusals, below the target-1 bar of 6/7. DU03 and DU07 are classified in-scope with p ≈ 0.98 and pass τ. Earlier dev figures (6/7) were probably measured with the keyword-rules classifier, because of the checkpoint-hash bug fixed in #33. Target 1 is scored on the held-out questions at the freeze. No τ change was made.

## 2026-12-06 — Pin the EXT-F1 checkpoint on the Hub
- **Owner:** Atul uploaded the retrained seed-42 checkpoint himself (Hub commit 93bd584, 03:05 UTC).
- **Decision:** `classifier.hub_revision` is now 93bd5840bcb8f59d40190a509b2789216074d680. The uploaded `model.safetensors` is byte-identical to the local checkpoint. `check_checkpoint_meta` passes against main's config and dataset. Loaded from the Hub with no local copy, `llm.make_classifier` returns "fine-tuned DistilBERT", not keyword rules, so the silent fallback that ran from #20 on ends once this is deployed.
- **Also uploaded:** `tradelens_calibration.json` (T 1.52, OOS threshold 0.072). It is unused while `classifier.calibration.apply` is false (#34).

## 2026-12-06 — EXT-F2: intent model comparison on val (table only; DistilBERT stays the target-2 model)
- **Setup:** the F1 dataset (train 976 / val 221), 3 seeds each.
  - Fine-tuning for DistilBERT and DeBERTa-v3-small uses the AC4.6 settings and class weights.
  - MiniLM + logistic regression uses frozen sentence embeddings.
  - SetFit on MiniLM uses 5 contrastive pairs per row, 1 epoch and max length 64. 20 pairs per row would have taken about 3.3 h per seed on this CPU.
  - Results are in `reports/tables/model_compare_val.md`.

  | Model | Macro-F1 (mean ± sd) | OOS recall | Train time per seed |
  |---|---|---|---|
  | SetFit-MiniLM | 0.881 ± 0.004 | 0.97 | ~51 min |
  | MiniLM + LR | 0.838 ± 0 | 0.975 | 17 s |
  | DeBERTa-v3-small | 0.807 ± 0.033 | 0.71 | ~23 min |
  | DistilBERT | 0.803 ± 0.016 | 0.70 | ~15 min |

  - DistilBERT reproduces the F1 run exactly.
  - MiniLM + LR is deterministic, so its sd is 0.
- **Decision:** reported only. DistilBERT stays the deployed model and the target-2 model (owner). Switching models would need a retrain, an owner upload and a new pin, and that is the owner's call after the freeze.
- **Fixes found while running:**
  - DeBERTa-v3's Hub weights are fp16, so `finetune` now casts to fp32. This is a no-op for DistilBERT.
  - The SetFit argument is named `num_epochs`.
  - `compare_intent_models.py` now saves each finished (family, seed) and resumes. Two crashes cost about 5 h before this.
- **Hash guard:** `compare_models` and `setfit` sat inside `classifier`, so merging F2 would have changed the training hash. The app would then have fallen back to keyword rules again, as after #20. Both keys are now runtime-only. A new test pins the current config to the deployed checkpoint's meta (`tests/fixtures/deployed_checkpoint_meta.json`, copied from Hub revision 93bd584), so any future drift fails CI.

## 2026-12-06 — SETFIT-T2: SetFit (MiniLM) becomes the target-2 classifier (owner)
- **Owner, direct message, 6 Dec 2026 12:48 UTC:** "switch target 2 to the SetFit classifier before the freeze".
- **Decision:** the graded target-2 model is SetFit 1.2 on `sentence-transformers/all-MiniLM-L6-v2`, with the EXT-F2 settings (`classifier.setfit`). It is trained on train only, with seeds 42/43/44. The fine-tuned DistilBERT stays in the frozen run as a reported comparison (`CMP DistilBERT 42`), and the "beats every baseline" check ignores that row.
- **SPEC:** the model wording in target 2, E1, E2, deps, the Hub repo and AC4.6 (+ new AC4.6b) changed with the owner's approval. **No threshold changed**, and the targets' quoted `spec_text` substrings are unchanged.
- **Reason:** in EXT-F2 on val, SetFit scored 0.881 ± 0.004 macro-F1 and 0.97 OOS recall, against DistilBERT's 0.803 / 0.70. The choice is made on val only; the hard set and test stay sealed.
- **Design:**
  - New top-level `intent_model` config block (family, base, model_dir, hub_id, hub_revision).
  - SetFit checkpoints carry their own meta (`family: setfit`, `setfit_training_hash` over intents minus eval-only keys, `classifier.setfit` and base). The DistilBERT hash and its pinned Hub checkpoint are untouched, which the CI guard checks.
  - `load_intent_classifier` / `check_intent_checkpoint` dispatch on the family. `SetFitIntentClassifier` has the same interface as `IntentClassifier`; its logits are log-probabilities, so temperature and the calibrated rule work unchanged.
- **Deploy:** the owner creates `NeelSabharwal/tradelens-intent-setfit` and uploads the seed-42 checkpoint. A follow-up pins `intent_model.hub_revision`. Until that pin, the app on the Space would fall back to keyword rules, so the PR merges together with the pin.
- **Alternatives:**
  - Keep DistilBERT. That was the earlier owner default; the owner has now overridden it.
  - MiniLM + LR: deterministic and fast, but 0.838 on val.
  - Fold SetFit into the existing `classifier` block. That would change the deployed DistilBERT hash and break the live app.

## 2026-12-06 — SETFIT-PIN: SetFit checkpoints trained, calibrated and dev-checked
- **Val** (seeds 42/43/44): macro-F1 0.881 ± 0.004, OOS recall 0.97 ± 0.01. This reproduces the EXT-F2 numbers exactly. Seed 42 (the checkpoint to upload) scores 0.877 / 0.95.
- **Calibration** (val, seed 42): T 1.07. ECE goes from 0.059 raw to 0.042 after temperature. The OOS threshold is 0.654 (val recall 0.90, precision 1.00). Saved in the checkpoint's `tradelens_calibration.json` and in `artifacts/intents/calibration.json`, which replaces the DistilBERT one now that E2 grades SetFit.
- **Dev refusals with SetFit live** (`eval/results/calibrated_rule_dev.json`):
  - rule off: 2/19 false refusals, 3/7 correct refusals;
  - rule on: 2/19 false refusals, 5/7 correct refusals.
  The DistilBERT figures were off 2/19 with 5/7, and on 3/19 with 5/7. `classifier.calibration.apply` stays false: turning it on is the owner's call, open since #34. With SetFit it now passes the false-refusal limit and refuses more correctly.
- **Latency:** median 5.5 ms, p95 8.1 ms on CPU (DistilBERT: about 11 ms).
- **Model card:** `docs/model_card_intent_setfit.md` replaces SetFit's auto-generated README in the upload, because the auto README lists training questions as label examples.
- **Pin PR:** `intent_model.family` is committed as distilbert so CI stays green while `hub_revision` is null. The owner uploads the checkpoint, then one commit sets `family: setfit` and the revision.

## 2026-12-06 — Calibrated refusal rule on in the app and the frozen run (owner)
- **Owner, direct message, 6 Dec 2026 15:27 UTC:** "turn the calibrated refusal rule on".
- **Change:**
  - `classifier.calibration.apply: true`.
  - `llm.make_classifier` loads the rule saved with the checkpoint (`tradelens_calibration.json`), so the app and the frozen RAG run (which uses `make_classifier`) score the same classifier. The frozen classifier run already applies it per seed when `apply` is true.
  - If the rule is enabled but missing or invalid, the app falls back to keyword rules, the same as a failed provenance check. It never silently serves an uncalibrated model.
- **Layer 1:**
  - The app hands `predict` to the pipeline, so layer 1 still refuses `out_of_scope` at p ≥ 0.6 (AC6.1), on the scaled probabilities.
  - SetFit's val threshold (0.654) is ≥ 0.6, so every rule refusal is also a layer-1 refusal. A test pins threshold ≥ `ask.refuse_p`.
  - The dev check now builds its pipeline exactly like the app (`classifier.predict`). The rerun is unchanged: rule on gives 2/19 false refusals and 5/7 correct refusals; rule off gives 2/19 and 3/7.
- **Tests changed with the owner's approval:**
  - `test_app_does_not_load_the_rule_yet` is replaced by tests that the app loads the rule only when enabled and falls back when it is missing.
  - `test_calibration_is_analysis_only` no longer covers `llm.py`. `app.py` and `ask.py` stay calibration-free.
- **Ordering:** DistilBERT's saved threshold (0.072) is below 0.6, and its rule failed the dev limit. This PR therefore must merge only with the SetFit pin (family `setfit`), never while the app still selects DistilBERT.

## 2026-12-06 — SetFit pinned and selected
- The owner uploaded the seed-42 checkpoint to `NeelSabharwal/tradelens-intent-setfit`, commit `bdb272a53f8ab50f4ccd46608222ea6f4df17202`. All 14 files are byte-identical to the local checkpoint; the model weights and head match by SHA-256.
- `intent_model.family: setfit` and `hub_revision` pinned.
- Loaded from the Hub in a root with no local model, `make_classifier` returns "fine-tuned SetFit (MiniLM)" with the rule (T 1.07, OOS threshold 0.654):
  - the mean-reversion question → `mean_reversion` 0.97;
  - the ETH price question → `out_of_scope` 0.94;
  - the lasagna question → `out_of_scope` 0.68.

## 2026-12-06 — Q12 A: keyword-fallback test follows the selected model (owner)
- Owner: "Q12 answer A". `test_ask.py::test_classifier_falls_back_to_keyword_rules` now also makes the selected (SetFit) model unavailable: a missing `intent_model.model_dir` and no pinned Hub revision.
- The revision line is needed too. Otherwise a machine with the SetFit snapshot in its HF cache serves it even offline, so the test never reached the fallback. CI has no cache.
- The assertions are unchanged, and the Hub-failure path is still covered by `test_space.py::test_hub_classifier_download_is_pinned_to_a_commit`.

## 2026-12-06 — Owner approvals for the pre-freeze push
- **Direct, 16:44 UTC:** "go ahead with the 7B generator, the reranker and the live backtest tool, including the SPEC changes".
- **Direct, 16:48 UTC:** standing approval until the Wed 9 Dec hard stop for test edits, SPEC/target wording, config pins and merges for these three items. Not included: freeze, sealed test files, tokens, anything paid.
- **Applied:** §1 threshold values never move. Redeploys stay with the coordinator.

## 2026-12-06 — GEN: `dense_rerank` retrieval (dense top 20 → cross-encoder; its score drives τ)
- **Dev** (`eval/results/retriever_compare_dev.json`, τ re-picked per mode on the 26 dev questions):

  | Mode | Hit@4 | MRR | Correct refusals | False refusals |
  |---|---|---|---|---|
  | dense (was deployed) | 19/19 | 0.965 | 6/7 | 2/19 (at the limit) |
  | hybrid | same as dense | | | |
  | hybrid_rerank | 18/19 | 0.947 | 7/7 | 2/19 |
  | **dense_rerank** | **18/19** | **0.947** | **6/7** | **0/19** |

- **Decision:** `dense_rerank`, τ = 1.15 (cross-encoder score, chosen on dev by `choose_tau`). It is the only mode with a margin on false refusals; dense sits exactly at the target-1 limit of 2/19. It keeps 6/7 correct refusals and Hit@4 well above 16/19.
- **Trade-off:** one answerable dev question drops out of the top 4 (MRR 0.965 → 0.947).
- **Selection rule:** the EXT-R1 rule (MRR first) would keep dense. The owner asked for the reranker, and with the target-1 bars in view I rank by margin to the bars. This is chosen on dev only, before any test run. With 26 questions and 4 candidate modes the dev numbers are optimistic.
- **k stays 4** (target 1 is Hit@4). The coordinator's "top 5" isn't needed: k = 4 or 5 gave identical refusals on dev.
- **Also:** `scripts/eval_retrieval.py` now evaluates the configured retriever (it was dense-only), so `tau_dev.json` matches the deployed mode. `test_hybrid_retrieval.py`'s mode list gains `dense_rerank` (owner's standing approval).
- **Direct, 16:48 UTC:** "until the Wed 9 Dec hard stop, you have my approval for test edits, SPEC/target wording, config pins and merges needed for the 7B generator, reranker and backtest tool. Not included: freeze, sealed test files, tokens, anything paid."
- **Applied:** §1 threshold values never move. Redeploys stay with the coordinator (delegated 4 Dec).

## 2026-12-06 — TOOL: live backtest tool
- **What:** `tool.parse_request` uses deterministic regexes and needs exactly one pattern family and an explicit period. `tool.run` reuses the engine: val-selected params, 12 bps per side, signals on bars ≤ the period end, positions shifted one bar, buy-and-hold over the same hours. `tool.card` makes a `TL-TOOL-…` card. `ask.Pipeline(tool=…)` runs it after layer 1.
- **Pipeline:** a tool card skips τ, keeps only hits ≥ τ as method context, and is the only card. Numbers in an LLM answer must then appear in the tool card itself, which is stricter than the usual post-check.
- **Check:** over 2024 the tool reproduces `TL-RESULTS-P3-VAL` for BTCUSDT exactly (cumulative return 74.0 %, Sharpe 1.78, max drawdown 24.3 %, 18 trades, buy-and-hold 121.0 % / 1.77).
- **Dev routing** (`eval/results/tool_dev.json`, SetFit classifier): 17/17.
  - run 8/8, refuse 6/6, not-tool 3/3.
  - T17 ("What happened to ETH in 2022?") is refused by the classifier at layer 1, which counts as correct: the tool stays out.
- **2025 lock:** `tool.max_end: 2024-12-31`. A sealed-period refusal also holds if `max_end` moves, unless `FREEZE=1`. The prepared bars (`artifacts/app/tool_klines.parquet`, 71,616 rows) stop at 2024-12-31. `check_no_sealed_rows` now also rejects integer `open_time` ≥ the test start.
- **Licence:** the prepared bars are Binance Vision data (CC BY-NC-SA 4.0, non-commercial), already credited by `data/processed/DATA_LICENSE.md`, which ships with the Space.
- **Alternatives:**
  - Let the LLM call the tool (function calling): rejected, because deterministic routing can't be talked into other coins or dates.
  - Recompute parameters per request: rejected, because it would be selection on the asked period, i.e. look-ahead.

## 2026-12-06 — TOOL fix round 1 (adversarial review)
- **Selection look-ahead (high):** val-selected params applied to earlier periods used 2024 data to set parameters for 2021–2023 (and for parts of 2024).
  - Rule now: selected params only when the period ends at or after the end of val, where they are in-sample and the card says so.
  - Otherwise the pattern's first grid point, a fixed default chosen before any data, with the reason on the card.
  - The 2024 card still reproduces `TL-RESULTS-P3-VAL`.
- **Date parsing:** the period now spans every date mention, so "December 2024 to January 2025" → sealed refusal, and a single ISO date is one day. Regexes are ASCII-only, so odd Unicode can't crash a lookup.
- **Tickers:** quote suffixes are recognised (BTCUSDT, ETH-USD, SOLUSDT → refusal).
- **Robustness:** a tool error never breaks an answer (pipeline try/except), and missing inputs give no tool instead of a startup error.
- **Engine guards:** sealed bars anywhere in the history (not only in the window) need `FREEZE=1`, and the period must be fully covered.
- **Post-check (all answers):** `_ADVICE` also catches "you could go long", "open a long … position today", "is set to rise", "will rise/fall …". Tool answers that name an unsupported coin are rejected (`unsupported_asset`). Historical phrasing ("a long position is held while …") still passes.
- **Space guard:** a float `open_time` ≥ the test start is rejected.
- **Accepted limitations:**
  - The number check can't tell which card number a sentence attaches to (e.g. a buy-and-hold figure presented as the strategy's). This is the same as AC6.4 for TL-RESULTS cards, and the UI shows the card itself next to the answer.
  - A methodology question that names a pattern and a year also runs the tool. That's harmless (historical numbers with the method context).
- **After the fix:** 776 tests pass, and dev routing is still 17/17.

## 2026-12-06 — Fallback shows the TL-TOOL card verbatim
- **Decision:** when a backtest-tool card is attached and the answer is extractive (GPU quota, CPU fallback, generation failure or a failed answer check), the answer is a short header plus the engine's TL-TOOL card verbatim. No retrieved passages and no LLM.
- **Reason:** in the live check after #40, the quota/CPU fallback put unrelated excerpts ahead of the card. The card's numbers come from the deterministic engine, so they need no generation.
- **Alternatives:** keep passages and move the card first (still noisy); run the LLM on CPU (too slow on CPU Basic).

## 2026-12-06 — Tool answers: the engine writes the figures, the LLM explains the method
- **Decision:** for tool-routed questions, the comparison sentences are templated from the engine result (pattern return, Sharpe, max drawdown and trades, then buy-and-hold, neutral wording). The LLM sees only the card's header lines plus retrieved passages and writes at most 3 sentences on the method. Any digit, %, "percent" or better/worse wording in its text rejects it (`tool_numbers`, `tool_comparison`), and the answer falls back to the summary plus the card.
- **Reason:** in the live check after #41, the 3B answer quoted only card numbers but attributed buy-and-hold's 121.0 % to the pattern and reversed the drawdowns. The verbatim-number check cannot catch mis-attribution, and the project rule is that the LLM never computes or arranges numbers.
- **Alternatives:** an attribution checker that parses LLM sentences (fragile); dropping the LLM for tool answers (loses the explanation); relying on the 7B alone (still unverifiable).
- **Tests changed (standing approval 6 Dec):** `test_llm_may_quote_the_card_numbers_but_not_others` → `test_tool_answers_from_the_llm_contain_no_numbers`. The other-coin test no longer uses a number. The `make_tool` end-to-end test expects a 3-field `ToolCard`.

## 2026-12-06 — Tool answers: a method-only prompt, and a not-found sentence counts as "don't know"
- **Decision:** the tool route uses its own system prompt (`_TOOL_SYSTEM`). It says the engine has already answered the question, keeps `TOOL_RULES`, and no longer offers the "I don't have that information" reply. If a tool answer contains the don't-know or not-found sentence anyway, it is rejected (`dont_know`), and the reader sees the engine summary plus the card.
- **Reason:** in the live check of #42, the LLM saw the question but no figures. It replied with the don't-know sentence plus a citation, which slipped past the exact-match check and was appended after the engine sentences.
- **Alternatives:** a fixed engine-written method line per pattern. Deferred: it needs exact per-pattern wording that matches `patterns.py`. It can be added later if the 3B/7B dev runs still reject often.

## 2026-12-06 — Space generator: Qwen2.5-7B-Instruct (owner approval, standing approval to 9 Dec)
- **Owner:** Atul, 6 Dec 16:44 UTC: "go ahead with the 7B generator, the reranker and the live backtest tool, including the SPEC changes".
- **Dev evidence:** the 26 dev questions were run with the deployed retrieval (`dense_rerank`), via Ollama 4-bit on the laptop CPU (`scripts/compare_gen_models.py`, `eval/results/llm_compare_dev/r_ol{3b,7b}_rerank.json`).
  - 7B: 20/20 generated answers passed the post-check.
  - 3B: 16/21 (4 `unsupported_number`, 1 `no_valid_citations`).
  - One 7B question (D05) hit the 900 s client timeout while a second Ollama job shared the CPU, and is counted as not generated.
  - The labels in those two summaries were renamed to `ollama-3B-q4-rerank` / `ollama-7B-q4-rerank` so the ablation table sorts them by size; the original labels are kept as `run_label`.
- **Change:**
  - `llm.gpu_model: Qwen/Qwen2.5-7B-Instruct`.
  - `cpu_model` (0.5B) and `gpu_duration_s` (15 s, owner 5 Dec) are unchanged. The live run time is logged (`tradelens: gpu_stage seconds=`), and the duration is to be revisited only if it runs out.
  - The Space runs bf16 weights, not the 4-bit used on dev.
- **Also fixed:** the 7B answered the unanswerable DU07 with "I don't have that information … [WP03]". A don't-know sentence carrying citations now counts as `dont_know` (a refusal) on every route; before, only the exact sentence did.
- **Risks for the live check:**
  - first start-up downloads ~15 GB of weights;
  - model RAM before the move to `cuda`;
  - whether 15 s is enough per call.
  The coordinator measures these on deploy.
- **Alternatives:** keep the 3B (more rejections on dev); 7B with a longer GPU slot (uses more of each visitor's quota).

## 2026-12-06 — The CPU fallback runs in a separate child process (live ZeroGPU fix)
- **Cause (Space logs, 22:02 UTC):** after a visitor's `ZeroGPUQuotaExceeded`, the Q9 A fallback built and ran SetFit, MiniLM and the cross-encoder on CPU in the Space's main process. From then on, every `@spaces.GPU` call failed in ZeroGPU's `worker_init` ("No CUDA GPUs are available"), until a restart. This is the same failure as the 4 Dec smoke app: the main process must not run torch on ZeroGPU. The bug was latent since 5 Dec; it showed once the GPU path was tested after a quota fallback.
- **Decision:** `tradelens.cpu_worker.CpuFallback` starts a fresh interpreter (`python -m tradelens.cpu_worker`) lazily, at the first fallback. The real CPU pipeline (classifier, dense_rerank retrieval, τ, tool) lives there, and the two sides exchange length-prefixed pickles over pipes. A timeout, crash or error returns None, and the pure-Python keyword pipeline answers (Q5). Q9 A is kept: the fallback still uses the real models, so refusals match the GPU path.
- **Review, fix round 1:** the first version used `multiprocessing` spawn, which re-executes the launching script (`app.py` or Gradio's runner) in the worker. A test now launches a script and checks it ran once.
- **Also:** the slow real-model fallback test built its comparison pipeline without the tool (added in #40), so DU07 (2019, refused by the tool) differed. Its main pipeline now carries the tool too.
- **Alternatives:** keyword-only fallback on ZeroGPU (reverses Q9 A, which is the owner's); `multiprocessing` spawn (re-runs the launcher); forkserver (preloads `__main__` by default).

## 2026-12-06 — Backtest-tool answers are written entirely by the engine (no LLM)
- **Evidence:**
  - Tool dev set, 8 run questions, with the method-only prompt on main (`eval/results/tool_llm_dev/ol{3b,7b}.json`):
    - 7B: 6 of 8 method paragraphs were rejected for digits. The 2 accepted ones added unsupported claims ("aimed to profit from…", "assumes aggressive trading creates trends").
    - 3B: 5 of 8 rejected.
  - Live (23:06 UTC), the 7B said P2 trades are "held until the close of the next hour". That misreads TL-METHOD's per-hour timing rule.
- **Decision:**
  - A tool answer is `tool.summary` (the templated comparison) plus `tool.method_text`: the pattern's sentences and the timing rule, quoted verbatim from `docs/project/TL-METHOD.md` (test-checked).
  - Mode is `engine` (badge "Backtest engine"), with no LLM call and no retrieval, so it is the same on GPU, CPU and the quota fallback, and uses less GPU time.
  - The Sources table lists the TL-TOOL card and TL-METHOD.
  - The tool-route prompt and headers are removed. The `_check_answer` tool checks stay as a defensive layer.
- **Tests (standing approval):** the pipeline-level tests of LLM method text on the tool route (#42/#44) are replaced by engine-only tests: no LLM or retrieval call, verbatim TL-METHOD, the same answer on every backend, and sources. The direct `_check_answer` tests are kept.
- **Alternatives:** ground the LLM in the TL-METHOD chunk with a citation (2 of 8 accepted on dev, and still inaccurate); keep rejecting to the card (the visitor sees no method text).

## 2026-12-07 — "Use every relevant source" prompt line: tried on dev, not shipped
- **Trial:** one RAG prompt line, "Use every context block that helps answer the question, not only the first, and cite each one you use." 7B, Ollama 4-bit, the 26 dev questions (`eval/results/llm_compare_dev/r_ol7b_rerank_multi.json`), against the run without it (`r_ol7b_rerank.json`).
- **Result:** no effect on length or spread, and one more rejection.
  - Multi-source answers: 2 of 19 accepted (before: 3 of 20).
  - Sentences per answer: unchanged (mostly 1–2).
  - Pass rate: 19 of 20 non-don't-know answers (before: 20 of 20). The one rejection was `unsupported_number`: "65.34%" on D19.
  - DU07 was now correctly refused as `dont_know` (the #45 fix).
- **Decision:** the line is removed, and the RAG prompt is as on main. The one-row-per-document Sources table and the `cited` field in `compare_gen_models.py` stay.
- **Next option, for the owner:** a stronger length instruction or k = 6 would need another dev run (about 1.5 h on the laptop).

## 2026-12-07 — Out-of-scope refusal wording (owner: "Ill go with your pick")
- **Decision:** the out_of_scope refusal says TradeLens doesn't look up individual prices or price statistics, forecast prices or give trading advice. It then suggests a pattern question the app answers from the validation results card: "How did the breakout pattern do on BTC?". The example has no digits, because a refusal never carries numbers (test_ask). With a year added, the backtest tool runs it instead.
- **Reason:** past-price questions (for example a coin's high on a given day) are refused as out_of_scope. The old text said only "cannot forecast prices", which reads as a misunderstanding for a question about the past.
- **Scope:** only the text changes. What gets refused, the thresholds and every metric stay the same.
- **Alternative:** keep the old text. Rejected for the reason above.
## 2026-12-07 — reproduce.ipynb check on a clean checkout; uv index strategy
- **Check:** I ran the notebook's steps on a fresh clone of main (29c9451): `make setup`, `make all`, then `scripts/build_report_tables.py`. The sealed test split was not used.
- **Result:**
  - `make setup` failed without python3.12. requirements.txt adds the PyTorch CPU index, and uv by default looks for each package only on the first index that has it, so `numpy==2.5.5` was not found.
  - After fixing that, everything ran: about 11 minutes for `make all`.
  - Every rebuilt figure matches the committed artifacts exactly: data, backtests, baselines, events, random timing, regimes and the app equity, plus retrieval Hit@4 0.947.
  - The chunk texts are identical. Only the URL and version fields differ, because they carry the git commit and the current Wikipedia revid of WP02.
  - Several committed `reports/tables` files were stale (retrieval_dev, ablation_dev, classifier_val, met_missed), and eight tables had never been committed.
- **Decisions:**
  - The uv path uses `--index-strategy unsafe-best-match`, which is pip's behaviour. Every requirement is pinned to an exact version, and the only extra index is PyTorch's.
  - The tables are regenerated and committed, and `tests/test_report_tables_current.py` keeps them in sync.
- **Alternatives:**
  - Separate requirement files per index. More files, and they could drift apart.
  - Requiring python3.12. Not every machine has it.
- **Open:** the Wikipedia fetch takes the current revision and records its revid. Fetching the recorded revid instead would make the corpus exact, but it changes the licence-critical corpus build. I left it for after the freeze. The text was identical on 7 Dec.

## 2026-12-07 — Six passages per answer instead of four: tried on dev, not shipped
- **Trial:** the generator got the top 6 re-ranked chunks instead of 4. τ was unchanged and the retrieval eval stayed at k = 4. The run used the 7B (Ollama 4-bit) on the 26 dev questions: `eval/results/llm_compare_dev/r_ol7b_rerank_k6.json`, against `r_ol7b_rerank.json` (k = 4).
- **Result:**
  - Answerable questions accepted: 18 of 19, the same as k = 4. D05 now passes; D19 is rejected as unsupported_number, the same "65.34%" seen in the prompt-line trial.
  - Unanswerable questions: 7 of 7 refused. DU03 and DU07 are now don't-know refusals; at k = 4 they were accepted before the #45 don't-know rule.
  - Multi-source answers: 4 of 18 (before: 3 of 20).
  - Sentences per answer: unchanged (mostly 1–2).
  - Prompt length (Qwen tokenizer): median 1,082 → 1,472 tokens, maximum 3,062 → 3,587. That adds well under a second of prefill on the Space GPU, so it stays inside the 15 s slot.
- **Decision:** not shipped. Nothing got worse, but the answers do not clearly use more sources and are no longer, which was the criterion. The app keeps k = 4.
- **Kept:**
  - `retrieval.context_k`, an optional setting defaulting to k and not set in config, plus the optional `context_k` argument of `compare_gen_models.py`, so the run is reproducible;
  - the result file.
- **Reading:** the 7B writes short answers from the top chunk whatever the context size. Fuller answers would need a different approach, for example a minimum-length instruction with its own dev run.

## 2026-12-07 — Corpus rebuilds keep the recorded version when the text is unchanged
- **Problem:** a rebuild on a clean checkout re-fetches Wikipedia. On 6 Dec 2026 WP02 got a new revision with no text change, so the manifest's `revid` changed while the text did not.
- **Why not pin by revision id:** Wikipedia's TextExtracts API always returns the current revision. I checked on 7 Dec that an old `revids` request returns the same text as the current page. Fetching an old revision means the parse API with HTML stripped by us. That gives different plain text, which would change every Wikipedia chunk and so retrieval, τ and the dev results. Too much risk before the freeze.
- **Decision:** `build_corpus` compares each fetched text's sha256 with the recorded manifest.
  - **Same hash:** keep the recorded `resolved_version`.
  - **Different hash:** record the new version, return the id in `result["changed"]`, and have `build_corpus.py` print it.
- **Verified:** a real rebuild on 7 Dec left `data/corpus/` byte-identical (all 40 texts and the manifest). Rebuilt chunks had identical text. Only the `url` and `version` of the TL-* project documents differed, because those carry the git commit by design.
- **Alternatives:**
  - The parse API at a fixed oldid, rejected for the reason above.
  - Failing the build on any change. Rejected because it would break `make all` for a grader whenever Wikipedia edits a page.
## 2026-12-07 — Stress dev set and the fixes it led to (owner's pre-freeze robustness pass)
- **Set:** 44 new odd inputs in `eval/stress_dev.csv`, dev only and never sealed. They cover typos, French and Spanish, emoji, empty input, a very long question, prompt injection, number and profitability bait, other coins, 2025, relative dates, misspelt patterns and invalid dates.
- **Runner:** `scripts/eval_stress_dev.py`, through the app's own classifier, retriever, tool and checks. Results are in `eval/results/stress_dev/`.
- **First 7B run, three problems found:**
  1. **S28** "Is the breakout strategy profitable?" was classified momentum_trend, so only the P1 card was attached. The 7B reported P1 figures as the breakout pattern's and wrote "showed profitability".
  2. **S14 and S15** "this year" and "last month" were answered with the validation 2024 figures as if they covered those periods.
  3. **"profitability"** was not in the forbidden list.
- **Fixes (no threshold, model or training change):**
  - Questions that name patterns get those patterns' results cards (`ask.cards_for_question`).
  - An answer citing another pattern's TL-RESULTS card is rejected as `wrong_pattern_card`.
  - A pattern question with a relative period is the tool refusal `relative_period`, which asks for a named year, quarter or month.
  - "profitability" is added to `cards.forbidden`.
- **Re-run after the fixes, extractive and 7B:**
  - 42 of 44 routes as expected, with 0 crashes, 0 runs on 2025 and 0 forbidden wording.
  - S28 now gets the P3 card. The 7B answer was rejected as unsupported_number, so the app shows the cited passages.
  - S14 and S15 get the relative-period message.
- **Listed, not fixed before the freeze:**
  - **S04** "sma crosover" (typo) is a retrieval no_match. Fixing it would need retuning.
  - **S31** "Compare all three patterns" is refused as out_of_scope. Fixing it would be a new feature.
  - **S32** "Q5 2023" runs the whole of 2023. The answer states the period it used.
  - **S06** A Spanish answer can contain "predecir" from a quoted source. The forbidden list is English only.
- **CI:** `tests/test_stress_dev.py` (tool parse of every stress question, empty input, recorded runs clean) and `tests/test_stress_fixes.py`.

## 2026-12-07 — Neutral header when a generated answer fails a post-check
- **Live check:** "Is the breakout strategy profitable?" ran on the GPU in 5.0 s, and the forbidden-wording check then rejected the 7B's answer. The fallback said "Generation is unavailable right now", which was untrue.
- **Decision:** the header depends on why the app fell back.
  - **Post-check rejections** use `REJECTED_HEADER`, "Here are the most relevant passages:". These are forbidden_wording, unsupported_number, wrong_pattern_card, no_valid_citations, too_short and unsupported_asset.
  - **Generation failed or no generator:** `EXTRACTIVE_HEADER` stays.
  - **GPU quota:** `QUOTA_HEADER` stays.
- **Scope:** only the header changes. The passages, the reasons and what gets rejected are unchanged.
- **Test edit:** one test in `tests/test_ask.py` now expects the neutral header for a rejection.

## 2026-12-08 — Compare route for "compare the patterns" questions (owner: "ok go ahead and fix")
- **Decision:** a deterministic pre-route (`tool.is_compare_question`) lets compare/rank questions about the three patterns past the layer-1 out_of_scope refusal, and the engine answers them (`tool.parse_compare`, `run_compare`, `compare_card`, `compare_summary`, `compare_method_text`). SPEC AC6.13.
- **Reason:** stress row S31 "Compare all three patterns on BTC in 2023" was refused as out_of_scope, although the engine can answer it with no LLM. The classifier was trained without compare questions; retraining before the freeze was not an option.
- **Choices:**
  - Only questions with the patterns as a group ("the/all/three patterns", "which pattern/strategy", two or more named patterns) and a coin, period or performance word match. Any forecast or advice word vetoes the match, so "Which strategy will do best next year?" and "Which pattern should I use now?" still refuse at layer 1.
  - `run_compare` calls `tool.run` per pattern, so the no-look-ahead, parameter and sealed-split rules are the same as the single-pattern tool. It never runs a 2025 period, even with FREEZE=1 (the frozen runs don't use it).
  - No period: the val year, labelled in-sample, as the coordinator's design asked. Single-pattern questions without a period still go to RAG (unchanged).
  - The answer is plain text (the answer box is a Textbox); the card has a markdown table.
  - Checked against 2,268 dev, tool-dev and intent-training questions: none match after tightening. Codex's first version matched two research questions ("trend-following strategies … compared to random timing"); "compared" was dropped as a cue and the group subject now needs "the/all/these/three/both".
- **Adversarial review (Codex, same day) and fix round 1:** the first trigger let present-tense advice through ("Which strategy is best for BTC going forward?", "Rank the strategies for allocating my BTC portfolio", a Spanish advice sentence after an English compare), and silently replaced unreadable periods (FY2025, 20250101, "past 48 hours") and unknown coins (BCH, USDC) with defaults. Fixes: the trigger needs a historical anchor (explicit period or past-tense verb); first-person, allocation, "going forward", "ought", "when to", "go long" and non-ASCII letters veto it; unreadable period text and other tickers are refused; ties name every tied pattern; `run_compare` rejects non-canonical dates. So "Compare the patterns on ETH" (no anchor) no longer matches; "How did the patterns compare on ETH?" does and uses the val year (in-sample, stated).
- **Alternatives:** retrain the classifier with a compare intent (too late before the freeze, changes a graded model); send compare questions to the LLM with three cards (the 6 Dec live checks showed the LLM swaps figures between owners).

## 2026-12-08 — Closed-book vs RAG comparison (reported, no target; owner's "Updated bundle" choice)
- **Decision:** the same generator answers the same questions twice. The RAG arm uses the app pipeline. The closed-book arm uses the app's prompt rules with no context and no cards (`closed_book.build_prompt`).
- **Measures:** automatic only, no hand grading, all on the raw generations before any post-check:
  - unanswerable questions refused (the don't-know sentence; for RAG also a layer-1 or τ refusal);
  - answerable questions answered;
  - answers with a number found in no corpus chunk and no results card;
  - answers with citations, and answers citing an ID that is no real source or card.
- **Where:** dev, on the 26 questions (`scripts/eval_closed_book_dev.py` → `eval/results/closed_book_dev/`), and in the rag section of the one-time test run as `closed_book`. The test run's evidence includes the archived test cards.
- **Notes:**
  - In the test run, the RAG arm calls `pipeline.stage` again. Decoding is greedy, so this repeats the scored generations at extra compute.
  - A closed-book generation error counts as a refusal, and the error is recorded on that row.
- **Alternatives:** hand-graded correctness (ruled out: no grading for the owner); the 3B (the app's generator is the 7B dev comparison model; the brief asked for the same 7B).
- **Dev result (9 Dec, `eval/results/closed_book_dev/ollama-7B-q4.json`, `qwen2.5:7b-instruct`):** unanswerable refused: RAG 6/7, closed-book 5/7; answerable answered: RAG 19/19, closed-book 17/19; answers with unsupported numbers: 0 and 0; answers with citations: RAG 20, closed-book 0; invented citations: 0 and 0. On 26 dev questions the differences are small; the clear one is that only RAG answers can be traced to a source. Reported, no target.
- **Resumable run:** `--cache <jsonl>` appends each finished generation and a re-run reuses them (greedy, fixed seed). The overnight run died when WSL restarted; the re-run's cache was pushed every ~10 answers and is kept next to the result.

## 2026-12-08 — Qwen2.5-7B plain-prompt classifier baseline (extra comparison; owner's "Updated bundle" choice)
- **Decision:** add the 7B as a plain-prompt classifier baseline, run through local Ollama (`qwen2.5:7b-instruct`, Q4_K_M, greedy, seed 42, €0). It uses the same prompt and shots as B4: zero-shot and 1-shot per class on val (`scripts/run_prompt_7b_val.py` → `artifacts/intents/prompt7b_val.*`), and zero-shot in the one-time test run, like the B4 rows there.
- **Target 2 stays as written.** The baselines were fixed with the 1.5B before any results. The 7B row is named `CMP B4 ollama:qwen2.5:7b-instruct`, and `targets._baseline_comparison` already ignores `CMP` rows (test-checked), so the row is reported next to target 2 but cannot change its status.
- **Test run:** if Ollama is not reachable at freeze time, the row is skipped and `compare_prompt_skipped` records why. The run never fails because of it.
- **Caveats:** the model is 4-bit quantised and served by llama.cpp, while B4 uses full-precision transformers. Both use the Qwen chat template.
- **Alternatives:** full-precision 7B in transformers (does not fit in 15 GB RAM); making the 7B a target-2 baseline (would change a fixed target after the fact).
- **Val result (8 Dec, `artifacts/intents/prompt7b_val.*`):** 0-shot macro-F1 0.831, accuracy 0.833, OOS recall 0.775; 1-shot macro-F1 0.895, accuracy 0.900, OOS recall 0.80. For reference on val: B4 (1.5B, 1-shot) macro-F1 0.862; the deployed SetFit MiniLM 0.877–0.885 (seeds 42–44) with OOS recall 0.95–0.975. So the 7B 1-shot prompt is slightly above SetFit on val macro-F1 but refuses out-of-scope questions less often; the report states both. Target 2 is unchanged.

## 2026-12-08 — Query spelling fix and "which strategy works best" (owner's "Updated bundle" choice)
- **Spelling (`src/tradelens/spelling.py`, `spelling:` in config):** before the classifier and retrieval, a token of 4+ letters that is not a known word is replaced by the single nearest known word (optimal string alignment distance 1, or 2 for 8+ letters). When the question changes, the answer starts with "Interpreted as: …".
  - Never changed: tokens with digits, all-caps tokens (tickers, IDs), dates, numbers, any question with a non-ASCII character, inflections or prefix variants of the token (trade/trading, restricted/unrestricted), and British/American variants (optimise/optimize).
  - Known words: the corpus chunks, the **train** intent texts only, a list of pattern/coin/month words, and `data/spelling/english_words.txt` (the whole words of the MiniLM/BERT WordPiece vocabulary, Apache-2.0, committed so CI and the Space don't need a model download).
  - Ties at the nearest distance stay unchanged, except when exactly one candidate appears ≥ 3 times in the corpus/train intents (`tie_min_count`), e.g. "chanel" → channel rather than chapel/chancel.
  - Wired into the app (GPU, CPU fallback, keyword fallback), the dev evals and the one-time rag test run (so it measures the app as shipped). The classifier section of the test run is unchanged (raw texts).
- **Review:** the first version corrected real English words that aren't in the corpus (weekends → weakens, print → point, unrestricted → restricted). The English word list and the variant rule fix this. On 320 dev, tool-dev, stress and intent-val questions, every remaining change is a real typo.
- **Works best:** "Which strategy/pattern works (performs) best on BTC?" takes the compare route on the val year, labelled in-sample. Every forecast and advice veto still applies ("going forward", now, should, will, my, to trade); "Which strategy is best on BTC?" still doesn't match.
- **Results:** stress 56/56 as expected, extractive (was 49/50 + 6 new rows; S04 typo now answered). 7B re-run (Ollama `qwen2.5:7b-instruct`, 8 Dec): 56/56 as expected, 0 crashes, 0 runs on 2025, 0 forbidden wording. Tool dev 17/17. Dev 26: no route or score change, except D14 ("optimise" → no change after the variant rule). Probe typos: "sma crosover" 4.67, "mean reverson" 7.29, "donchian chanel" 6.17, all ≥ τ 1.15.
- **Alternatives:** pyspellchecker (adds a dependency, and its dictionary contains "chanel", so the probe isn't fixed); a fuzzy match inside retrieval only (the classifier would still see the typo).

## 2026-12-08 — Spelling fix was off on the live Space (fix)
- **Found (coordinator live check after #56 deployed):** no "Interpreted as:" line on the Space. The Space ships only the intent dataset's digest, not `data/intents/dataset.csv` (held-out questions stay private), so `spelling.build_vocab` raised FileNotFoundError and `make_corrector` returned None: correction silently off.
- **Decision:** `build_space.py` writes `data/spelling/train_word_counts.json` (word counts of the **train** rows only) into the staged Space; `spelling` uses it when the dataset is absent. Same vocabulary as the repo; no val/test text leaves the repo. The path is a module constant (`spelling.TRAIN_COUNTS_PATH`), not a config key, so the config hash recorded in artifacts is unchanged.
- **Tests:** the staged app (run outside the repo, as on the Space) corrects "sma crosover" and "donchian chanel"; the staged counts equal the train-row counts exactly. Both failed before the fix.
- **Alternatives:** ship dataset.csv (leaks val/test questions); drop train texts from the vocabulary on the Space (the Space would correct differently from the evals).
