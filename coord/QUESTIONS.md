# QUESTIONS for the owner

Format: `## Q<n> — <title> (blocks: T<ids>)`, context, options, recommendation, `**Answer:**`. Agents keep working on everything that does not depend on an open question.

## Open

## Answered

## Q1 — Protect the deploy with a GitHub environment that needs your approval? (blocks: none)
**Context:** `.github/workflows/deploy-space.yml` runs only by manual dispatch, only from `main`, and only after you type `DEPLOY`. `HF_TOKEN` is a repository secret, so any collaborator with write access who can dispatch workflows could deploy. Today you are the only collaborator.
**Options:**
- A. Keep it as is. Simplest; fine while you are the only collaborator.
- B. In GitHub → Settings → Environments, create `hf-space` with yourself as required reviewer and deployment branch `main`, move `HF_TOKEN` into it, and I add `environment: hf-space` to the job. Every deploy then waits for your click. About 3 minutes of your time; it is a repo-settings and secret change, so only you can do it.
**Recommendation:** B before you invite the professor or teammates, A until then.
**Answer:** B (owner, 4 Dec 2026). Applied: `environment: hf-space` on the deploy job (branch `feat/deploy-environment`). Owner steps in GitHub settings listed in the PR. Required reviewers are not offered for private repos on the free plan, so the gate is branch-only (`main`).
