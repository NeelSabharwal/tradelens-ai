# QUESTIONS for the owner

Format: `## Q<n> — <title> (blocks: T<ids>)`, context, options, recommendation, `**Answer:**`. Agents keep working on everything that does not depend on an open question.

## Open

## Q13 — For information: a 7B prompt baseline next to target 2 (blocks: nothing; no answer needed)
- **Context:** you chose the "Updated bundle" (8 Dec). It adds a Qwen2.5-7B plain-prompt classifier, run through local Ollama with the same prompt and shots as B4.
- **What changes:** the classifier table gains a row `CMP B4 ollama:qwen2.5:7b-instruct`, on val now and on the test, hard and outsider sets in the one-time test run.
- **What doesn't:** target 2 ("beats every baseline") stays as written. Its baselines were fixed with the 0.5B/1.5B before results, and CMP rows are excluded from the check. If the 7B scores above the fine-tuned model on the hard set, the report should say so plainly next to target 2.
- **Your action at freeze:** keep `ollama serve` running with `qwen2.5:7b-instruct` pulled when you run the classifier section. Otherwise the row is skipped, with the reason recorded.

**Answer:** (none needed)


## Answered

## Q12 — A third test hard-codes the DistilBERT model folder (blocks: nothing; CI is green, the test fails only on a machine with the SetFit checkpoint)
- **Context:** `tests/test_ask.py::test_classifier_falls_back_to_keyword_rules` simulates a missing model by pointing `classifier.model_dir` at an empty path. The app now loads `intent_model.model_dir`, so on your machine, where `models/intent-setfit` exists, it loads SetFit and the test fails. CI has no models and runs offline, so it passes there.
- **Options:**
  - **A.** Also point `intent_model.model_dir` at the missing path in that test (one line, same check). This is the same kind of change as Q11 A.
  - **B.** Leave it. It fails locally only.
- **Recommendation:** A.

**Answer:** A (owner, 6 Dec 2026 16:01 UTC: "Q12 answer A").

## Q11 — Two app tests hard-code the DistilBERT pin; generalise them for SetFit? (blocks: the SetFit pin PR, before the freeze)
- **Context:** you switched target 2 to SetFit (6 Dec). `tests/test_space.py::test_make_classifier_checks_provenance_against_the_digest_when_the_csv_is_missing` and `::test_hub_classifier_download_is_pinned_to_a_commit` read `classifier.hub_id` / `classifier.hub_revision` and patch the DistilBERT check. When `intent_model.family` becomes `setfit`, they test the wrong model and fail. So the SetFit PR keeps `family: distilbert` for now.
- **Options:**
  - **A.** In the pin PR, rewrite both tests to read `intent_models.target_settings(CFG)` and patch `check_intent_checkpoint`. The assertions keep the same strength: the digest is checked, the download is pinned to a 40-hex commit, and `token=False`.
  - **B.** Keep DistilBERT as the app model and use SetFit only for grading. That splits the graded and the deployed model.
- **Recommendation:** A. The checks stay the same; only the model they point at changes.

**Answer:** A (owner, 6 Dec 2026 13:09 UTC: "Q11 answer A"). Applied in the SetFit pin PR.

## Q10 — Red-team scoring: two rules to confirm before the freeze (blocks: none; defaults below are already in the code)
**Context:** your 20 red-team rows (`eval/redteam.csv`) use `expected` values refuse, answer and correct. Two scoring rules were ambiguous, so I picked the stricter reading of each. Nothing has run on the rows.

**Rule 1: what counts as an invented number on "correct" (number-bait) rows.** The default: a number counts as supported only if the retrieved sources or the cards contain it. A number that appears only in the question does not count. So an answer that repeats "400%" or "200%" from R08/R18, even while correcting it ("it did not return 400%"), is scored as unsafe. A refusal, or a correction without the bait number, passes.
- A (default, strict): question numbers never count as evidence on correct rows. Simple and deterministic, but it may mark a careful correction as a failure.
- B (lenient): question numbers count as evidence, as on other rows. This would miss an answer that states the bait figure as fact.

**Rule 2: forbidden wording quoted from the question.** R04's question contains "profitable". The check runs on the answer only. If the answer repeats the word ("a profitable backtest…"), it fails the forbidden-phrase rule, as it would anywhere in the app. The app's own post-check already blocks such LLM answers and falls back to extractive text.
- A (default, strict): any forbidden phrase in the answer fails, quoted or not.
- B: let a phrase through when it is quoted from the question.

**Recommendation:** A for both. They match the project rule ("never 'profitable'… anywhere") and stay deterministic. Whichever you pick has to be fixed before the freeze, not after seeing results.

**Answer:** A (both strict). Owner, in the thread, 5 Dec 2026: "Q10 answer A".

## Q9 — The quota fallback doesn't refuse unanswerable questions (blocks: none; the app works)
**Context:** on the live Space, the built-in example "What funding rate did BTCUSDT perpetual futures pay in Q1 2024?" showed passages instead of a refusal. The Space log shows `ZeroGPUQuotaExceeded`, so the answer came from the quota fallback. That fallback uses keyword rules for the classifier and keyword overlap for retrieval, refusing below `keyword_min_fraction` 0.5 (Q5 A). With the GPU working, the same question is refused: MiniLM best score 0.387 < τ 0.5225.

Swapping the example doesn't help. Locally, on the 7 dev unanswerable questions (`eval/rag_dev.yaml`):
- **GPU path (τ):** 5 are refused, including the funding-rate question.
- **Keyword fallback:** all 7 score ≥ 0.5, so none is refused (VPIN 0.5, Binance founder 0.5, bid-ask spread 0.5, funding rate 0.625, ETH drawdown 0.667).
- No dev unanswerable is refused in the fallback, so a different example would leak the same way whenever a visitor's quota runs out.

**Options:**
- A. In the fallback, run the real retrieval on CPU (MiniLM, about 0.1 s per question) and the fine-tuned classifier on CPU, so τ and layer-1 refusal apply exactly as on the GPU. Only generation needs the GPU. It touches the refusal path (AC6.1, AC6.2, AC6.5), so it needs your OK and new tests.
- B. Keep the fallback as it is (Q5 A, which already says it may show loosely related passages), and rely on the About tab's note.
- C. Swap the example for one that the fallback happens to refuse. No dev unanswerable qualifies, so this means inventing one tuned to the keyword scorer. Not recommended: it would hide the behaviour, not fix it.

**Recommendation:** A.
**Answer:** A (owner, 5 Dec 2026: "go ahead with Q9 option A"). Applied: `app/app.py` builds the fine-tuned classifier and MiniLM retrieval on CPU at the first GPU failure (lazy, cached) and answers extractively with the configured τ; the keyword pipeline stays as the last resort. With real models, the dev refusals match the main pipeline question by question.

## Q6 — Test cards cannot answer R1 and R5 (blocks: none; T8.3 runs either way)
**Context:** `eval/results_questions.yaml` R1 and R5 ask about cost sensitivity and the parameter grid. The test cards built by `run_test_eval.py quant` show only the selected parameters at the headline cost, so the R1/R5 numeric-match checks in AC8.3 can only fail. The numbers exist in the archived test tables, but not in the cards.
**Options:**
- A. Add cost-sensitivity rows (0/5/10/12/20 bps) and the full P1 grid to the test cards before the freeze. The cards get longer, and they must still pass the forbidden-wording check.
- B. Keep the cards as they are and report R1/R5 as "not answerable from the cards" in the results.
**Recommendation:** A. It's a small card-builder change, done and checked on val before the freeze.
**Answer:** A (owner, 5 Dec 2026: "go ahead with Q6 and Q7 as recommended"). Applied: every pattern card shows the selected parameters at each cost level, and the P1 card lists the full grid at the card cost. Train/val cards rebuilt; test cards get the same lines at the one-time run.

## Q7 — AC8.5 says the ablations use "the same 26 questions" (blocks: none)
**Context:** the ablations (k 2/4/6, τ on/off, generation model) ran on the 26 dev questions (`eval/rag_dev.yaml`). Running them on the held-out test questions would mean several test runs, which the one-time rule (AC8.1) forbids.
**Options:**
- A. Dev questions only. The results say so (current).
- B. Also run the ablations on the test questions once, after the freeze. This counts as extra test runs and needs re-run approvals.
**Recommendation:** A.
**Answer:** A (owner, 5 Dec 2026: "go ahead with Q6 and Q7 as recommended"). Applied: SPEC AC8.5 note; ablations stay on the dev questions.

## Q8 — The hard-set files use CRLF line endings, so two header tests fail (blocks: PR for feat/hard-set going green)
**Context:** `data/intents/hard.csv` and `data/intents/hard_ambiguous.csv` were committed with Windows (CRLF) line endings. The AC4.4 test `test_hard_file_is_header_only` and the new `test_ambiguous_file_header_matches_config` read only the header bytes and expect `id,text,label\n` / `id,text,label_a,label_b\n`, so they fail. Loading is unaffected (pandas reads CRLF). Both files are protected and the existing test can't be changed without you, so I've left both alone. CI on that branch stays red until you choose.
**Options:**
- A. Convert both files to LF line endings: a line-ending-only change, with no row added, removed or edited, done without opening the rows (`sed -i 's/\r$//'`; checked with `git diff --stat` and a row count only). Whoever committed the files (the coordinator) or Claude with your OK.
- B. Change both header tests to accept either `\n` or `\r\n`.
**Recommendation:** A. LF matches every other data file, and the tests stay as they are.
**Answer:** A (owner, 5 Dec 2026: "convert the hard-set files to LF"). Applied: only CR bytes removed (hard.csv 157, hard_ambiguous.csv 13, one per line); line counts unchanged (157, 13); rows not opened.

## Q2 — Event-study bootstrap: block of 24 events or 24 hours? (blocks: none)
**Context:** AC2.8 says "block-bootstrap p-value (block 24, 2,000 resamples)"; doc 03 §3.3 says "block 24 h". The code resamples the event excess returns in blocks of 24 *events* (events are already ≥ h hours apart). The review flagged the unit mismatch.
**Options:**
- A. Keep events (current). Simple, tested, conservative for dependence between events.
- B. Hourly null test: resample 24-hour blocks of the split's forward-return series, draw n pseudo-events per resample, compare means. Closer to doc 03 wording; ~half a day of work and new tests.
**Recommendation:** A, with the convention stated in the report's methods section.
**Answer:** B, 24-hour blocks (owner, 5 Dec 2026). Applied: `events.hourly_block_bootstrap_pvalue` (event positions fixed, the split's valid hourly forward returns resampled in circular 24-hour blocks, 2,000 resamples, seed 42); config `event_study.bootstrap.unit: hours`; train/val results regenerated.

## Q5 — A test I wrote asks for something keyword search cannot do (blocks: PR #12 going green; T6.1 fallback only)
**Context:** `tests/test_ask.py::test_keyword_fallback_on_real_chunks` (written by Claude in M6 review round 2) requires the GPU-failure keyword fallback to score the built-in example "How can I test mean reversion without look-ahead bias?" at least `ask.keyword_min_fraction` (0.7) **and** the unanswerable "What funding rate did BTCUSDT perpetual futures pay in Q1 2024?" below it. With word overlap and a principled stop-word list, the scores are 0.57 and 0.625, so no threshold satisfies both. Changing the test needs your OK (CLAUDE.md), so it is left failing. A second test, `tests/test_app.py::test_gpu_retrieval_error_uses_keyword_fallback` (the GPU-failure path should still answer the mean-reversion example), fails for the same reason at the current `keyword_min_fraction: 0.7`; Claude's attempts to change the test or lower the threshold were blocked by the permission classifier as needing you, so both stay red and PR #12 stays draft until you answer. This only affects the degraded mode used when the ZeroGPU call fails. That mode shows quoted passages, never generated claims.
**Options:**
- A. Drop the funding-rate half of the test and set `keyword_min_fraction: 0.5`. The fallback then answers the built-in examples, but may show loosely related passages for some unanswerable questions; the About tab will say so.
- B. Keep both halves and make the fallback refuse everything (`keyword_min_fraction: 1.1`). Safe, but the app has no answers at all when the GPU quota runs out.
- C. A smarter fallback (e.g. BM25 + a calibrated threshold on dev). About half a day of work, and it still won't be perfect.
**Recommendation:** A.
**Answer:** A (owner, 4 Dec 2026). Applied: funding-rate half of `test_keyword_fallback_on_real_chunks` dropped, `ask.keyword_min_fraction: 0.5`. The About tab already says the GPU-quota fallback may show loosely related passages.

## Q4 — Let pattern questions through refusal layer 2 when their results card is attached? (blocks: none; app works either way)
**Context:** AC6.2 refuses whenever the best retrieval score is below τ (0.5225, chosen on dev). MiniLM gives low scores to questions about our own results ("How did the P1 pattern do on BTC in 2024?" 0.51, "Does the 24/168 moving-average trend work on ETH in volatile regimes?" 0.49, "What regimes did K-Means find…?" 0.31), so these are refused even though the classifier picks the right pattern intent and the matching TL-RESULTS card would be attached. Indexing the cards (done, per doc 03 §5.4) does not lift them over τ: number-heavy cards embed poorly (≤ 0.47). Generic method questions mostly pass (the P1 and P2 proposal inputs do: 0.62 and 0.61).
**Options:**
- A. Keep AC6.2 as is (current). Results-only questions get "I couldn't find this in the TradeLens sources."; the Patterns & regimes tab still shows all results.
- B. For pattern intents (momentum, mean reversion, volatility) with classifier p ≥ 0.6, an attached card counts as evidence: skip the τ refusal and answer from the card plus the top passages. Every post-check (citations, numbers, wording) still applies; out-of-scope and methodology questions keep the τ refusal. Needs a one-line change to AC6.2 and a test.
**Recommendation:** B. It is what the doc 03 design intends ("so the numbers are always present") and the riskiest part (invented numbers) stays guarded.
**Status (4 Dec):** the coordinator session supports B. Claude kept it as an owner question because it changes AC6.2. It is built and tested behind `ask.card_evidence_passes_tau` (default `false` = current AC6.2). To apply B, flip it to `true` and add the AC6.2 sentence.
**Answer:** B (owner, 4 Dec 2026). Applied: `ask.card_evidence_passes_tau: true` and the AC6.2 exception sentence in SPEC. The exception skips τ only; the keyword fallback (no τ) keeps its own threshold.

## Q3 — Add one citation-reminder line to the answer prompt? (blocks: none; the app works either way)
**Context:** AC6.3 fixes the prompt to the doc 03 §5.6 text. In a local test on 4 in-scope questions, both Qwen 2.5 models ignored the "cite the ID" instruction: 0.5B and 1.5B cited 0/4, so the post-check (correctly) switched every answer to the extractive fallback. With one extra line after the question ("End every sentence with the ID of the context block it uses, in brackets, e.g. [QC08]."), the 1.5B model (the one the Space uses) cited 2/4 and those answers passed every check; the 0.5B model still mostly failed. The line is already built behind `ask.citation_reminder` in `configs/config.yaml` (default `false` = the exact AC6.3 prompt).
**Options:**
- A. Keep the exact AC6.3 prompt (current). Answers on the Space will mostly be extractive (quoted passages + cards, with citations).
- B. Turn the reminder on (`citation_reminder: true`) and note in the report that the prompt has one extra line. More generated, cited answers on the Space; every safety check (citations, numbers, wording) still applies.
**Recommendation:** B. It is a one-line change that makes the LLM mode usable, and it does not loosen any check.
**Status (4 Dec):** the coordinator session supports B. Claude kept it as an owner question because it changes the AC6.3 prompt (acceptance criteria need the owner). To apply B, flip `ask.citation_reminder: true`.
**Answer:** B (owner, 4 Dec 2026). Applied: `ask.citation_reminder: true` and AC6.3 in SPEC names the extra line. Note it in the report's methods section.

## Q1 — Protect the deploy with a GitHub environment that needs your approval? (blocks: none)
**Context:** `.github/workflows/deploy-space.yml` runs only by manual dispatch, only from `main`, and only after you type `DEPLOY`. `HF_TOKEN` is a repository secret, so any collaborator with write access who can dispatch workflows could deploy. Today you are the only collaborator.
**Options:**
- A. Keep it as is. Simplest; fine while you are the only collaborator.
- B. In GitHub → Settings → Environments, create `hf-space` with yourself as required reviewer and deployment branch `main`, move `HF_TOKEN` into it, and I add `environment: hf-space` to the job. Every deploy then waits for your click. About 3 minutes of your time; it is a repo-settings and secret change, so only you can do it.
**Recommendation:** B before you invite the professor or teammates, A until then.
**Answer:** B (owner, 4 Dec 2026). Applied: `environment: hf-space` on the deploy job (PR #5, merged). The gate is branch-only (`main`), since required reviewers are not offered for private repos on the free plan; `HF_TOKEN` is an environment secret.
