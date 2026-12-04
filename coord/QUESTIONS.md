# QUESTIONS for the owner

Format: `## Q<n> — <title> (blocks: T<ids>)`, context, options, recommendation, `**Answer:**`. Agents keep working on everything that does not depend on an open question.

## Open

## Q2 — Event-study bootstrap: block of 24 events or 24 hours? (blocks: none)
**Context:** AC2.8 says "block-bootstrap p-value (block 24, 2,000 resamples)"; doc 03 §3.3 says "block 24 h". The code resamples the event excess returns in blocks of 24 *events* (events are already ≥ h hours apart). The review flagged the unit mismatch.
**Options:**
- A. Keep events (current). Simple, tested, conservative for dependence between events.
- B. Hourly null test: resample 24-hour blocks of the split's forward-return series, draw n pseudo-events per resample, compare means. Closer to doc 03 wording; ~half a day of work and new tests.
**Recommendation:** A, with the convention stated in the report's methods section.
**Answer:**

## Answered

## Q1 — Protect the deploy with a GitHub environment that needs your approval? (blocks: none)
**Context:** `.github/workflows/deploy-space.yml` runs only by manual dispatch, only from `main`, and only after you type `DEPLOY`. `HF_TOKEN` is a repository secret, so any collaborator with write access who can dispatch workflows could deploy. Today you are the only collaborator.
**Options:**
- A. Keep it as is. Simplest; fine while you are the only collaborator.
- B. In GitHub → Settings → Environments, create `hf-space` with yourself as required reviewer and deployment branch `main`, move `HF_TOKEN` into it, and I add `environment: hf-space` to the job. Every deploy then waits for your click. About 3 minutes of your time; it is a repo-settings and secret change, so only you can do it.
**Recommendation:** B before you invite the professor or teammates, A until then.
**Answer:** B (owner, 4 Dec 2026). Applied: `environment: hf-space` on the deploy job (PR #5, merged). The gate is branch-only (`main`), since required reviewers are not offered for private repos on the free plan; `HF_TOKEN` is an environment secret.
