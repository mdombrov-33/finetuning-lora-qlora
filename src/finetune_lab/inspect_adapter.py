"""
Open up the LoRA adapter and show what fine-tuning actually produced.

The big idea of LoRA: we FREEZE the giant base model and train only a pair of
tiny low-rank matrices (A and B) bolted onto some of its layers. Instead of
updating ~500M weights, we update a few hundred thousand. That's why the
adapter on disk is megabytes, not gigabytes.

Run with:  uv run inspect-adapter
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import mlx.core as mx

ADAPTER_DIR = Path(__file__).resolve().parents[2] / "adapters"


def human(n: int) -> str:
    value = float(n)
    for unit in ["", "K", "M", "B"]:
        if abs(value) < 1000:
            return f"{value:.1f}{unit}" if unit else f"{int(value)}"
        value /= 1000
    return f"{value:.1f}T"


def num_params(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def main() -> None:
    if not ADAPTER_DIR.exists():
        print(f"No adapter found at {ADAPTER_DIR}. Train one first (see README).")
        return

    cfg_path = ADAPTER_DIR / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        print("LoRA config used for training:")
        print(json.dumps(cfg, indent=2))
        print()

    weights_path = ADAPTER_DIR / "adapters.safetensors"
    if not weights_path.exists():
        print(f"No adapters.safetensors in {ADAPTER_DIR} yet.")
        return

    # mx.load on a .safetensors file returns a dict of tensors; cast so the
    # type checker knows .items() is available.
    weights = cast(dict[str, mx.array], mx.load(str(weights_path)))
    items = sorted(weights.items())
    total = sum(num_params(w.shape) for _, w in items)

    print(f"{'tensor':<55}{'shape':<20}{'params':>12}")
    print("-" * 87)
    # Show a few representative rows so the output stays readable.
    for name, w in items[:6]:
        n = num_params(w.shape)
        print(f"{name:<55}{str(tuple(w.shape)):<20}{human(n):>12}")
    print(f"   ... ({len(items)} adapter tensors total)")
    print("-" * 87)

    size_mb = weights_path.stat().st_size / 1e6
    print(f"\nTrainable LoRA parameters: {human(total)}  ({total:,})")
    print(f"Adapter file on disk:      {size_mb:.1f} MB")
    print(
        "\nCompare: the base model is ~500,000,000 parameters (~1 GB).\n"
        "You trained a tiny fraction of that — and only THAT tiny fraction ships\n"
        "as the adapter. That is the whole trick behind LoRA / QLoRA."
    )


if __name__ == "__main__":
    main()
