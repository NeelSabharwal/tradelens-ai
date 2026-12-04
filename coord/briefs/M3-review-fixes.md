# Codex brief — M3 adversarial-review fixes (round 1) — Tier: CRITICAL

Done when the 6 new tests pass, plus the full suite (`-m "not slow"`) and `ruff check .`. Do not edit `tests/`, `configs/` or `eval/`. Never open `eval/rag_test.yaml`. Do not commit.

1. `rag_eval.load_dev_questions`: refuse a dev input whose **sha256 equals the locked hash** in `cfg["eval"]["rag_test_sha256"]` (first token of that file), in addition to the existing path/samefile check. Raise `ValueError`. Test: `test_dev_file_with_test_set_content_is_refused`.
2. `chunking.build_chunks`: for every corpus `.txt` (no import of `tradelens.corpus`: that would be circular):
   - require a manifest row;
   - raise `ValueError` if the id starts with `LX` or the row's `licence` is not in `cfg["corpus"]["allowed_licences"]`;
   - raise `ValueError` mentioning `sha256` if the file's bytes do not match the row's `sha256`.
   Tests: `test_build_chunks_refuses_link_only_and_disallowed`, `test_build_chunks_refuses_tampered_text`.
3. `index.py`:
   - add `chunks_digest(df) -> str`: sha256 over the ordered `chunk_id` + `text` rows, with unambiguous separators;
   - change `save(index, path, digest)` to also write `<path>.sha256` holding the digest;
   - change `load(path, expected_digest=None)`: when `expected_digest` is given, raise `ValueError` mentioning "chunk" if the sidecar is missing or differs.
   - Update `scripts/build_index.py` to pass the digest, and `scripts/eval_retrieval.py` to load with the digest of the chunk table it uses.
   Test: `test_index_is_bound_to_its_chunk_table`.
4. `corpus._ArxivText`: emit headings h2–h6 as their own `## <heading text>` line, so chunking records `section`. Keep the `Abstract` heading detectable for item 5. Test: `test_arxiv_headings_kept_as_sections`.
5. `corpus._drop_front_matter`:
   - accept a standalone `Abstract` line, a `## Abstract` line, or a line beginning `Abstract:` / `Abstract.`;
   - keep the title line plus everything from the abstract on;
   - if no abstract marker is found, raise `FetchError` (fail closed: no author block may slip through).
   Test: `test_arxiv_inline_abstract_label_and_fail_closed`. The existing `test_arxiv_fetcher_drops_author_block_with_emails` must still pass.
