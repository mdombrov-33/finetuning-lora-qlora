"""
Turn facts.py into the JSONL files MLX expects for LoRA fine-tuning.

MLX's `mlx_lm.lora` reads a folder containing:
    train.jsonl   <- the model learns from these
    valid.jsonl   <- used to watch for overfitting during training
(optional test.jsonl)

We use the "chat" format, one JSON object per line:
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

MLX applies the model's own chat template to these automatically.

Run with:  uv run make-data
"""

import json
from pathlib import Path

from finetune_lab.facts import FACTS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def to_chat(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def build() -> tuple[list[dict], list[dict]]:
    train, valid = [], []
    for phrasings, answer in FACTS:
        # Hold out the LAST phrasing of each fact for validation.
        # The model never trains on it, so a falling valid loss means it is
        # generalizing the FACT, not memorizing exact training sentences.
        *train_qs, valid_q = phrasings
        for q in train_qs:
            train.append(to_chat(q, answer))
        valid.append(to_chat(valid_q, answer))
    return train, valid


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    train, valid = build()
    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "valid.jsonl", valid)
    print(f"Wrote {len(train)} training and {len(valid)} validation examples to {DATA_DIR}")
    print("\nExample training row:")
    print(json.dumps(train[0], indent=2))


if __name__ == "__main__":
    main()
