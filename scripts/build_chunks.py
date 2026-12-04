"""Build the chunk table with the configured MiniLM tokenizer."""

from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from tradelens.chunking import build_chunks
from tradelens.config import load_config


def main() -> int:
    cfg = load_config()
    tokenizer = AutoTokenizer.from_pretrained(cfg["models"]["embedding"])
    chunks = build_chunks(cfg, tokenizer)
    output = Path(cfg["retrieval"]["chunks_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        chunks.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Wrote {len(chunks)} chunks to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
