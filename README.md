# finetuning-lab

A hands-on lab for understanding **how LoRA / QLoRA fine-tuning actually works** —
built to run **100% locally on Apple Silicon** (tested on an M4, 16 GB).

Most fine-tuning tutorials train on an NVIDIA GPU with `bitsandbytes`, which
**doesn't run on a Mac**. This lab teaches the *same ideas* using Apple's
[MLX](https://github.com/ml-explore/mlx) framework, which fine-tunes natively on
your Mac's unified memory.

**The task:** teach a tiny model facts about a company we invented
(`Bouldercrest Coffee Co.`). Because we made the company up, the base model has
*never seen it* and can only hallucinate. After ~1 minute of local fine-tuning,
it answers correctly. That before/after is the whole point.

---

## Is fine-tuning "real"? Watch it happen.

```bash
uv sync                          # install deps into a local venv
uv run make-data                 # build train.jsonl / valid.jsonl from facts.py

uv run ask                       # BEFORE: raw base model — confident nonsense
uv run mlx_lm.lora --config lora_config.yaml   # train the adapter (~1 min, all local)
uv run ask --adapter adapters    # AFTER: same model + tiny adapter — now correct

uv run inspect-adapter           # see exactly what was trained (it's ~0.7 MB)
```

Real output from this repo:

| Question (held-out phrasing) | Base model | After fine-tuning |
|---|---|---|
| What year did it start? | "founded in **1989**" | "founded in **2019**" ✅ |
| Who's behind it? | "a group of coffee enthusiasts… **1912**" | "**Mara Ellison and Dev Patel**" ✅ |
| Which city? | drifts into tourism advice | "**Boulder, Colorado**" ✅ |
| Cheapest plan? | talks about **Alibaba Cloud** | "Trailhead **$14/mo** …" ✅ |

---

## What's actually going on (the concepts)

A modern LLM is a stack of big weight matrices — here, **494 million** numbers.
"Full" fine-tuning means nudging *all* of them, which needs a lot of memory and
risks wrecking what the model already knows.

**LoRA (Low-Rank Adaptation)** does something cleverer:

1. **Freeze** the entire base model. Its 494M weights never change.
2. Into a few chosen layers, inject a small bypass: instead of a full update
   matrix `Δ` (which would be as big as the layer), approximate it as the
   product of two *skinny* matrices, `Δ ≈ B @ A`, where the shared inner
   dimension is the **rank** `r` (we used `r=8`).
3. **Train only `A` and `B`.** Everything else stays put.

You can literally see this in `uv run inspect-adapter`:

```
model.layers.16.self_attn.q_proj.lora_a   (896, 8)      <- the "A" matrix
model.layers.16.self_attn.q_proj.lora_b   (8, 896)      <- the "B" matrix
...
Trainable LoRA parameters: 180.2K  (0.036% of the model)
Adapter file on disk:      0.7 MB
```

That `8` is the rank. Because `896×8 + 8×896` is tiny next to `896×896`, you
train **0.036%** of the parameters and the result ships as a **0.7 MB** file
instead of a 1 GB model. The adapter is applied *on top of* the frozen base at
inference time — that's why `uv run ask --adapter adapters` loads the same base
model and just layers the adapter over it.

### Where does the "Q" in QLoRA come from?

**QLoRA = Quantized LoRA.** Same trick, but the frozen base model is first
**quantized to 4 bits** (each weight stored in ~4 bits instead of 16). That
shrinks the base ~4× in memory so you can fine-tune bigger models on smaller
hardware. The LoRA adapters are still trained in higher precision on top.

- In the **typical CUDA stack**, the 4-bit quantization is done by `bitsandbytes`
  (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", ...)`),
  which is **CUDA-only** — hence it can't run on your Mac.
- In **MLX on your Mac**, you get the same effect by pointing the trainer at a
  model that's already been quantized, e.g.:

  ```bash
  uv run mlx_lm.lora --config lora_config.yaml \
      --model mlx-community/Qwen2.5-0.5B-Instruct-4bit
  ```

  Now the frozen base is 4-bit and you're doing genuine QLoRA, locally.

---

## How this maps to the standard CUDA fine-tuning stack

Most LoRA/QLoRA tutorials and production pipelines use the Hugging Face stack on
an NVIDIA GPU. This lab uses different libraries but the exact same concepts:

| Concept | Typical CUDA stack | This lab (Apple MLX) |
|---|---|---|
| Base model | Llama / Mistral | Qwen2.5-0.5B-Instruct |
| 4-bit quantization | `bitsandbytes` (`nf4`) | pre-quantized `…-4bit` MLX model |
| LoRA adapters | `peft` `LoraConfig(r, lora_alpha, target_modules)` | `lora_parameters` in `lora_config.yaml` |
| Training loop | `trl` `SFTTrainer` | `mlx_lm.lora` |
| Where it runs | NVIDIA GPU (often cloud) | your Mac, locally |

The vocabulary is identical: **rank**, **alpha/scale**, **target modules**,
**learning rate**, **iters/epochs**, **train vs. validation loss**. Learn it
here and the PEFT/`bitsandbytes` code in any CUDA tutorial reads straight across.

---

## The knobs to experiment with

Everything lives in **`lora_config.yaml`**, and each line is commented. Things
worth trying, and what you should observe:

- **`rank`** (8 → 16 → 32): more capacity to learn, more params, more overfit risk.
- **`num_layers`** / **`keys`**: adapt more layers, or also `k_proj`/`o_proj`/MLP
  layers — more of the model becomes trainable.
- **`iters`** / **`learning_rate`**: too few/low = underfits; too many/high =
  memorizes and breaks on new phrasings (see below).
- Swap **`model`** to `mlx-community/Qwen2.5-0.5B-Instruct-4bit` to do **QLoRA**.

After editing facts in `src/finetune_lab/facts.py`, re-run `uv run make-data`.

---

## An honest look at the results (this is the "real systems" part)

Run `uv run ask --adapter adapters` and you'll see it nails most facts but also:

- garbles some **numbers** (it learned the *Basecamp/Summit* tiers exist but got
  two prices wrong), and
- produces nonsense on a couple of oddly-phrased held-out questions.

That's not a setup mistake — it's what fine-tuning a **0.5B** model on **24
examples** honestly looks like, and it teaches the real-world levers:

- **Tiny models are bad with exact numbers/facts.** Watch the validation loss in
  the training log: it bottoms out around iter 50 (`Val loss 0.635`) then slowly
  *rises* (`0.757`) while train loss keeps falling — textbook **overfitting**.
  Real projects stop early, use more/cleaner data, or a bigger base.
- **Fine-tuning teaches behaviour and style reliably; precise facts less so.**
  For exact, changing facts, production systems often prefer **RAG**
  (retrieve the fact and put it in the prompt) over baking it into weights.
  Fine-tuning + RAG together is common.
- **Data quality and quantity dominate.** 24 hand-written rows is a toy. Scale
  the dataset (more paraphrases per fact in `facts.py`) and quality jumps.

Knowing *when fine-tuning is the wrong tool* is as valuable as knowing how to do it.

---

## Optional: bake the adapter into a standalone model

`ask --adapter` keeps the adapter separate (the normal way to serve LoRA —
one base model, many swappable adapters). To **fuse** them into a single merged
model you can run on its own:

```bash
uv run mlx_lm.fuse \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --adapter-path adapters \
    --save-path fused-model

uv run mlx_lm.generate --model fused-model \
    --prompt "Who founded Bouldercrest Coffee Co.?"
```

---

## Project layout

```
finetuning-lab/
├── lora_config.yaml              # all training knobs, heavily commented (read this)
├── data/                         # generated train.jsonl / valid.jsonl
├── adapters/                     # the trained LoRA adapter lands here (~0.7 MB)
└── src/finetune_lab/
    ├── facts.py                  # invented company = source of truth + eval questions
    ├── make_data.py              # facts.py  ->  chat-format JSONL  (uv run make-data)
    ├── ask.py                    # before/after Q&A demo            (uv run ask)
    └── inspect_adapter.py        # shows the low-rank matrices       (uv run inspect-adapter)
```

## Requirements

- Apple Silicon Mac (M-series). MLX uses the GPU via Metal.
- [`uv`](https://docs.astral.sh/uv/) for environment management.
- First run downloads the base model (~1 GB) from Hugging Face.
