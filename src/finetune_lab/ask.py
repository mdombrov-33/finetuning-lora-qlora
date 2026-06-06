"""
Ask the model the held-out evaluation questions and print its answers.

This is the heart of the "is it real?" demo. Run it TWICE:

    uv run ask                      # the raw base model (no fine-tuning)
    uv run ask --adapter adapters   # base model + your trained LoRA adapter

Same model weights, same questions. The only difference in the second run is a
~few-MB LoRA adapter layered on top. If the answers go from confident-nonsense
to correct, you have just watched fine-tuning work.

We use greedy decoding (temperature 0) so runs are reproducible.
"""

import argparse

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from finetune_lab.facts import EVAL_QUESTIONS

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the (optionally fine-tuned) model.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF repo of the base model")
    parser.add_argument(
        "--adapter",
        default=None,
        help="Path to a trained LoRA adapter folder. Omit to use the raw base model.",
    )
    parser.add_argument("--max-tokens", type=int, default=80)
    args = parser.parse_args()

    label = f"BASE MODEL + adapter '{args.adapter}'" if args.adapter else "BASE MODEL (no fine-tuning)"
    print(f"\nLoading {args.model}")
    print(f">>> {label}\n" + "=" * 70)

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)  # greedy = deterministic

    for q in EVAL_QUESTIONS:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
        )
        answer = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        print(f"\nQ: {q}\nA: {answer.strip()}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
