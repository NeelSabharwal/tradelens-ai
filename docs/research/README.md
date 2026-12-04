# TradeLens AI research package (23 Nov 2026)

Background research written in the Claude app before the build. `coord/SPEC.md` turns it into scope and acceptance criteria. **Where anything here disagrees with `coord/SPEC.md` or `CLAUDE.md`, the SPEC and CLAUDE.md win.**

Read in this order:
1. `01_scope_requirements_proposal_deltas.md`: requirements from the brief, MVP scope, proposal changes, open questions
2. `02_data_and_source_register.md`: Binance data (URLs, schema, splits, quality checks, licence) and the 40-document RAG source register
3. `03_architecture_methods_deployment.md`: architecture, pattern/regime formulas, RAG and classifier design, free hosting on ZeroGPU and fallbacks
4. `04_evaluation_roadmap_handoff.md`: 26 RAG test questions, classifier tests, acceptance targets, roadmap to 13 Dec
5. `05_setup_guide_ubuntu.md`: original setup notes (historical)

Superseded parts (kept for the record, do not follow):
- doc 04 §7 "Coding-agent handoff" (working agreement, Task 1 prompt, task list): replaced by `CLAUDE.md`, `coord/SPEC.md` §9 and `coord/TASKS.md`. In particular the agent does not stop after each task; it follows the per-task loop in `CLAUDE.md`.
- doc 05 setup guide: the repo is `NeelSabharwal/tradelens-ai` in `~/projects/tradelens-ai`, created with `gh repo create`; the spec and CLAUDE.md arrive on the `setup` branch, nobody copies files by hand.
- doc 03 §8.3 "Plan A" (Space on a teammate's older HF account): no teammate qualifies (23 Nov). Hosting is an open decision pending the professor's reply; the app is CPU-first and host-agnostic (SPEC §5, §11.1).
- The draft `CLAUDE.md` from the research folder: its rules are merged into the root `CLAUDE.md` (Project rules).

Tags: [V] verified 23 Nov 2026 · [A] assumed · [R] recommendation · [Q] open question. No project results exist yet; no number in these docs is a project result.

Cross-references such as "doc 03 §3.6" mean `03_architecture_methods_deployment.md`, section 3.6.
