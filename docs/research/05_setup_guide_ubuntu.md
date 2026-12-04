# 05 · Setup guide: GitHub repo, Python environment and Claude Code on Ubuntu

About 45 minutes. Commands are for Ubuntu 22.04/24.04. Steps marked [A] are standard but were not run today; if a command fails, check the linked official page.

## 0. Check these two things first (5 min)

1. **Hugging Face hosting.** Create your own HF account today (free, verify the email) for the model repo. It cannot host the demo before the deadline, because free ZeroGPU Spaces need an account older than 30 days. Ask Marius, Ylias and Fabrice who has an older HF account; that person creates the Space and gives you a write token scoped to it (doc 03 §8.3).
2. **Deadline.** Confirm on the course platform whether it is Monday 14 or Tuesday 15 December.

## 1. System packages (5 min)

```bash
sudo apt update
sudo apt install -y git curl build-essential python3 python3-venv python3-pip make unzip
git --version && python3 --version
```

If `python3 --version` is below 3.10, install `uv` (step 3 can then fetch Python 3.12 for you).

## 2. Git identity and GitHub (10 min)

```bash
git config --global user.name "Your Name"
git config --global user.email "the-email-on-your-github-account"
```

Create the repository on github.com:
1. Click **New repository**.
2. Name: `tradelens-ai`. Visibility: **Public** (the professor must be able to see it).
3. Tick "Add a README", .gitignore template **Python**, licence **MIT** (for the code; the data keeps its own CC BY-NC-SA 4.0 licence).
4. Create.

Authenticate from the terminal. The simplest way is the GitHub CLI [A]:
```bash
sudo apt install -y gh        # or follow https://cli.github.com if apt has no package
gh auth login                 # GitHub.com → HTTPS → login with a web browser
gh repo clone <your-github-username>/tradelens-ai
cd tradelens-ai
```

## 3. Python environment (5 min)

Option A, plain venv:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install pandas pyarrow numpy scikit-learn statsmodels matplotlib pyyaml pytest requests
```

Option B, `uv` (faster, can install Python 3.12) [A]:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install pandas pyarrow numpy scikit-learn statsmodels matplotlib pyyaml pytest requests
```

The ML packages (torch, transformers, sentence-transformers, faiss-cpu, gradio, spaces) come later, when Claude Code adds them to `pyproject.toml`. CPU-only torch keeps the download small:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Add the research docs to the repo:
```bash
mkdir -p docs/research notes
# copy 01_…md to 04_…md from the project files into docs/research/
# copy CLAUDE.md into the repo root
git add . && git commit -m "Add research docs and CLAUDE.md" && git push
```

## 4. Claude Code (10 min)

Install [A] (official instructions: https://docs.claude.com/en/docs/claude-code/setup):
```bash
curl -fsSL https://claude.ai/install.sh | bash
# alternative if you already have Node.js 18+:  npm install -g @anthropic-ai/claude-code
claude --version
```

Start it inside the repo:
```bash
cd ~/tradelens-ai
claude
```
On first start it asks you to log in with your Claude account. Claude Code needs a Claude plan or API access. You already use it, so this is not a new project cost.

Inside Claude Code:
1. Check it reads `CLAUDE.md` by asking: "Summarise the non-negotiable rules in CLAUDE.md."
2. Paste **Task 1** from `docs/research/04_evaluation_roadmap_handoff.md` §7.3.
3. Review the diff and test output before accepting, and commit through a branch + PR as CLAUDE.md asks.

## 5. Hugging Face (10 min, can be done on day 2)

```bash
pip install -U huggingface_hub
hf auth login          # older versions: huggingface-cli login
```
Use a token from huggingface.co → Settings → Access Tokens (type **Write**). Never commit it.

The teammate with the older account creates the Space in the web UI: **New Space** → SDK **Gradio** → hardware **ZeroGPU** → Public. Do not pick CPU Basic (new Gradio Spaces on CPU Basic now need PRO), and never add a payment method. They then create a fine-grained write token for that Space only and give it to you; store it as a GitHub Actions secret, never in the repo.

The first thing to deploy is the hello-world test in doc 04 §5 (Tue 24 Nov).

## 6. Free Colab (for classifier training)

colab.research.google.com → Runtime → Change runtime type → T4 GPU (when available). Clone the public repo in a cell, `pip install -e .`, run the training notebook. Free tier only; do not buy compute units.

## 7. Daily routine

```bash
cd ~/tradelens-ai && source .venv/bin/activate && git pull
claude
```
After each task: `make test`, read the report Claude Code gives, merge the PR, and add a line to `notes/ai_log.md` if the AI got something wrong.
