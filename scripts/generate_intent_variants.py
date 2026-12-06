"""Generate paraphrases and hard negatives for the configured intent seeds."""

import argparse
import json
import re
from pathlib import Path
from urllib import request

import pandas as pd

from tradelens import intents
from tradelens.config import _REPO_ROOT, load_config

_LABELING_PATH = _REPO_ROOT / "data/intents/LABELING.md"
_COLUMNS = ["text", "label", "group_id", "source", "model"]


def _label_sections(path):
    guide = Path(path).read_text(encoding="utf-8")
    sections = re.findall(r"^##[ \t]+([^\n]+)\n(.*?)(?=^##[ \t]|\Z)", guide, flags=re.M | re.S)
    return {heading.strip().strip("`"): body.strip() for heading, body in sections}


def neighbours(labeling_md_path, classes) -> dict[str, list[str]]:
    """Read each class's near misses in the order listed by the guide."""
    sections = _label_sections(labeling_md_path)
    known = set(classes)
    result = {}
    for label in classes:
        near_misses = re.search(
            r"^Near-miss(?:es)?:[ \t]*\n(?:[ \t]*\n)*((?:[ \t]*(?:[-*]|\d+[.)])[ \t]+[^\n]+(?:\n|$))+)",
            sections[label],
            flags=re.M,
        )
        targets = re.findall(r"`([^`]+)`\)?[ \t]*$", near_misses[1], flags=re.M) if near_misses else []
        result[label] = list(dict.fromkeys(target for target in targets if target in known and target != label))
    return result


def parse_lines(raw, n) -> list[str]:
    """Extract up to n nonempty questions from a plain or list-formatted response."""
    lines = [re.sub(r"^(?:\d+[.)]|[-*])(?:\s+|$)", "", line.strip()) for line in raw.splitlines()]
    return [line for line in lines if line][:n]


def paraphrase_prompt(text, label, definition, n) -> str:
    return (
        f"Rewrite the seed question as {n} paraphrases of the intent {label}.\n"
        f"Intent definition: {definition}\n"
        f"Seed question: {text}\n"
        "Keep the same intent and any asset or indicator words. Vary the wording and length. Add no new facts.\n"
        f"Return exactly {n} lines, one question per line, and nothing else."
    )


def hard_negative_prompt(text, seed_label, target_label, target_definition, n) -> str:
    return (
        f"Rewrite the seed question, which has intent {seed_label}, as questions with intent {target_label}.\n"
        f"Target intent definition: {target_definition}\n"
        f"Seed question: {text}\n"
        f"Reuse much of the seed question's vocabulary, while making each question a clear example of {target_label}.\n"
        f"Return exactly {n} lines, one question per line, and nothing else."
    )


def generate_rows(seeds, generate, neighbours, n_paraphrases, n_negatives, model, seed) -> pd.DataFrame:
    """Generate distinct questions while retaining the seed group for every row."""
    definitions = {
        label: " ".join(re.split(r"\n[ \t]*\n", body, maxsplit=1)[0].split())
        for label, body in _label_sections(_LABELING_PATH).items()
    }
    seen = {intents._normalize(text) for text in seeds["text"]}
    rows = []

    def append_unique(questions, label, group, source):
        for question in questions:
            normalized = intents._normalize(question)
            if normalized not in seen:
                rows.append((question, label, group, source, model))
                seen.add(normalized)

    for index, (text, label, group) in enumerate(seeds[["text", "label", "group_id"]].itertuples(index=False)):
        response = generate(paraphrase_prompt(text, label, definitions[label], n_paraphrases))
        append_unique(parse_lines(response, n_paraphrases), label, group, "llm_paraphrase")

        targets = neighbours[label]
        if targets:
            for offset in range(n_negatives):
                target = targets[(seed + index + offset) % len(targets)]
                response = generate(hard_negative_prompt(text, label, target, definitions[target], 1))
                append_unique(parse_lines(response, 1), target, group, "hard_negative")

    return pd.DataFrame(rows, columns=_COLUMNS)


def ollama_generate(model, seed, temperature=0.8, num_thread=8):
    """Return a generator backed by a local Ollama model."""

    def generate(prompt):
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"seed": seed, "temperature": temperature, "num_thread": num_thread},
        }
        req = request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=300) as response:
            return json.load(response)["response"]

    return generate


def main() -> None:
    cfg = load_config()
    settings = cfg["intents"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / settings["llm_variants"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seeds = intents.load_seeds(_REPO_ROOT / settings["seeds"], cfg)
    rows = generate_rows(
        seeds,
        ollama_generate(args.model, args.seed),
        neighbours(_LABELING_PATH, settings["classes"]),
        settings["llm_paraphrases_per_seed"],
        settings["hard_negatives_per_seed"],
        args.model,
        args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False, lineterminator="\n", encoding="utf-8")
    counts = rows["source"].value_counts()
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(f"Paraphrases: {counts.get('llm_paraphrase', 0)}")
    print(f"Hard negatives: {counts.get('hard_negative', 0)}")


if __name__ == "__main__":
    main()
