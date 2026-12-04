# Codex brief M4-A: intent data tooling (T4.1, T4.2, T4.3). Tier: CRITICAL (leakage, sealed hard set)

Use the strongest model at the highest effort.

Read first:
- `CLAUDE.md` (Project rules)
- `coord/SPEC.md` AC4.1–AC4.4
- `docs/research/03_architecture_methods_deployment.md` §4 and §6.1–§6.3
- `configs/config.yaml` (`intents`)
- `src/tradelens/guard.py`
- `tests/test_intents.py`
- `data/intents/SEEDS_PROPOSED.md`

## Files
**Create:** `data/intents/LABELING.md`, `src/tradelens/intents.py`, `scripts/build_intents.py`, and a Makefile target `intents`.
**Out of scope:** `tests/`, `configs/`, `data/intents/hard.csv`, `data/intents/seeds*.csv`.

## Interface: `src/tradelens/intents.py`
- `CLASSES`: a tuple equal to `cfg["intents"]["classes"]`.
- `load_seeds(path, cfg)`:
  - required columns `text,label,group_id,source`;
  - labels must be in `CLASSES`;
  - one `group_id` maps to exactly one label;
  - no empty text;
  - raise `ValueError` on any violation.
- `expand(seeds, cfg, seed) -> DataFrame`, deterministic for a given `seed`. Use a `numpy.random.default_rng(seed)`, never `hash()`.
  - Output per seed: the seed row (`source=seed`), then up to `variants_per_seed` variants, and at least half that many.
  - `template` variants: slot swaps (BTC↔ETH/bitcoin/ether, hourly/1h/daily horizons, indicator names within the same class, parameter values, regime names).
  - `paraphrase` variants: rule-based question frames, e.g. "Is it true that …", "How would I check whether …", "Can you explain …", or reordering a clause. No LLM; `cfg["intents"]["paraphraser"]` documents this.
  - `noise` variants: typos (adjacent swap or drop), lowercase, punctuation dropped, "pls", short forms. They must differ from the seed text.
  - Variants inherit `label` and `group_id`. Avoid generating exact duplicates.
  - Never change the class semantics: e.g. do not inject "buy now" into non-`out_of_scope` rows.
- `dedup(df, embedder, threshold)`:
  - drop exact duplicates (case- and space-normalised text) anywhere;
  - drop rows whose MiniLM cosine (`embedder.encode(texts, normalize_embeddings=True)`) is above `threshold` against an earlier kept row of a **different** `group_id`;
  - keep the first occurrence; keep row order.
  - Within-group near-duplicates are kept because noise variants are deliberately close; the split is by group, so they cannot leak.
- `group_split(df, cfg)`: two-stage `GroupShuffleSplit` with `cfg["intents"]["split"]`: test, then val out of the remainder, using `random_state=split.seed`. Adds a `split` column. Deterministic.
- `build_dataset(cfg, embedder) -> dict`:
  - read `cfg["intents"]["seeds"]`; if it is missing, raise `FileNotFoundError` mentioning "seeds" and the owner (T2.9);
  - run expand (seed = `split.seed`) → dedup → group_split;
  - write `dataset.csv` (columns `text,label,group_id,source,split`, `\n` line endings);
  - write `dataset.json` with `config_hash, git_commit, seed, paraphraser, embedding_model (cfg["models"]["embedding"]), dedup_cosine, n_rows, class_counts, split_counts`;
  - return `{n_rows, ...}`;
  - byte-identical on rerun.
- `load_dataset(cfg, splits)`: `guard.check_splits(splits)` first (so `test` needs FREEZE=1), then read and filter.
- `load_hard(cfg)`: `guard.require_frozen(cfg["intents"]["hard"])` FIRST, then read it.
- `hard_overlap(data_df, hard_df, embedder, threshold) -> DataFrame[hard_id, group_id, text, hard_text, cosine]`: exact (normalised) matches or cosine > threshold. This is the AC4.3 leakage check; the real run happens only at freeze (M8).
- Only `intents.py` may name the hard set. Other modules and scripts must not mention `hard.csv`, `["hard"]` or `load_hard`; there is a test for this.

## `data/intents/LABELING.md` (AC4.1)
- For each class, a `## <class>` heading with:
  - a one-line definition;
  - `Positives:` with 5 list items;
  - `Near-misses:` with 3 list items, each naming its correct class in backticks.
- A `## Tie-break rules` section with doc 03 §6.2 rules 1–3 and the §6.1 "label by the pattern tested" rule.
- Write new example questions. Do not copy the seeds verbatim. Do not open `eval/rag_test.yaml`.

## `scripts/build_intents.py`
- Loads the MiniLM SentenceTransformer and runs `build_dataset`.
- Prints the counts.
- Exit 1 with a clear message if `seeds.csv` is missing.

## Done
- `.venv/bin/python -m pytest -q tests/test_intents.py` passes, then the full suite (`-m "not slow"`).
- `.venv/bin/ruff check .` is clean and `ruff format --check` passes on new files.
- Do not commit.
- Do not run `make intents` (the owner's seeds are not in yet).
