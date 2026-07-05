# JedAI Pretraining Guide

How to pretrain a JedAI **base model** (a "text continuer") from raw text, and
how to scale it up the ladder **50M → 300M → 1B → 3B → 7B**.

Pretraining teaches the model *language*. It does **not** make it a chatbot —
that's the fine-tuning step ([FINETUNING.md](FINETUNING.md)). Always pretrain a
base first, then chat-tune it.

---

## 0. TL;DR pipeline

```bash
# 1. Get raw text into data/raw/*.txt  (download or drop your own)
python -m data.download_dataset

# 2. Clean it
python -m data.clean --input_dir data/raw --output_dir data/cleaned

# 3. Train a tokenizer (ONCE per major version, then freeze it)
python -m tokenizer.train --input_dir data/cleaned --vocab_size 32000 --output_dir tokenizer

# 4. Tokenize into train.bin / val.bin (+ metadata.json)
python -m data.tokenize_dataset --input_dir data/cleaned --output_dir data/tokenized \
    --tokenizer tokenizer/tokenizer.json --val_ratio 0.01

# 5. Pretrain
python -m training.trainer --config configs/50m.yaml
# multi-GPU (300M+):
torchrun --nproc_per_node=4 -m training.trainer --config configs/1b.yaml
```

The trainer auto-syncs `vocab_size` from `data/tokenized/metadata.json`, so the
model's embedding/LM head always matches the tokenizer you actually built.

---

## 1. The scaling ladder

Your target ladder, with **honest** parameter counts for the configs in this
repo (names are approximate; the numbers below are what the architecture
actually produces):

| Rung | Config | d_model | Layers | Heads (Q/KV) | Ctx | Tie | ~Params | Chinchilla tokens (≈20×) |
|------|--------|--------:|-------:|:-----------:|----:|:---:|--------:|-------------------------:|
| 1 | `50m.yaml`  | 512  | 8  | 8/8   | 2048 | yes | ~42M   | ~0.8B |
| 1 | `50m_t4.yaml` (Colab) | 640 | 8 | 10/10 | 1024 | yes | ~50M | ~1B |
| — | `150m.yaml` | 768  | 12 | 12/12 | 2048 | yes | ~111M  | ~2.2B |
| 2 | `300m.yaml` | 1280 | 16 | 16/8  | 2048 | yes | ~332M  | ~6.6B |
| — | `500m.yaml` | 1024 | 24 | 16/8  | 4096 | no  | ~344M  | ~6.9B |
| 3 | `1b.yaml`   | 2048 | 16 | 16/8  | 4096 | no  | ~0.87B | ~17B |
| 4 | `3b.yaml`   | 3072 | 26 | 24/6  | 4096 | no  | ~2.8B  | ~56B |
| 5 | `7b.yaml`   | 4096 | 32 | 32/8  | 4096 | no  | ~5.9B  | ~118B |

Notes:
- **`300m.yaml` and `3b.yaml` were added to fill your ladder** — the other rungs
  already existed. `1b`/`7b` are named loosely (really ~0.87B / ~5.9B); rename or
  re-shape them if you want the labels to be exact.
- **Weight tying** (`tie_word_embeddings`) shares the embedding and LM head. Keep
  it **on** for small models (≤~300M) where the embedding is a big fraction of
  params; turn it **off** from ~500M up where the extra head capacity pays off.
- **GQA** (`n_kv_heads < n_heads`) shrinks the KV cache at inference. Turn it on
  from 300M up. Rule: `n_heads % n_kv_heads == 0`, and `head_dim = d_model/n_heads`
  must be even (RoPE needs it).

### How much data do I actually need?

Rule of thumb (Chinchilla, Hoffmann et al. 2022): **~20 tokens per parameter** for
a compute-optimal base model. That's the "tokens" column above. You can train on
less (the model just stays undertrained — fine for a V1 learning run) or more (for
a small model, "over-training" past Chinchilla is a good trade because inference is
cheap). For JedAI's goals:
- **50M V1**: 1B tokens is a respectable target; you can ship a learning-grade
  model on a few hundred M.
- **300M+**: undertraining shows up fast as bland, repetitive text. Get the corpus
  first, then train.

---

## 2. Effective batch size and the token budget

The number that actually matters for a run is **tokens seen**, not steps:

```
tokens_seen = max_steps × batch_size × grad_accum_steps × max_seq_len × world_size
```

Example (`300m.yaml`, single GPU): `150000 × 8 × 16 × 2048 = ~40B` token-positions
(≈10B unique tokens over ~4 epochs). Tune `max_steps` to hit your Chinchilla target.

**Effective batch = `batch_size × grad_accum_steps × world_size`.** Keep it in a
healthy range (256k–2M tokens/step for big models; the configs here are smaller,
which is fine at this scale). If you cut `batch_size` to fit memory, **raise
`grad_accum_steps`** to keep the effective batch constant.

---

## 3. Per-rung hardware & knobs

| Rung | Where to train | If you hit OOM |
|------|----------------|----------------|
| 50M | Free Colab/Kaggle T4 (16GB) | `batch_size 8`, raise `grad_accum` |
| 300M | 1× 24GB (4090 / A5000) | lower `batch_size`, enable AMP (already on for CUDA) |
| 1B | 1× 40–80GB (A100) or 2× 24GB DDP | grad accum; add activation checkpointing |
| 3B | 2–4× GPU, `torchrun` + DDP | activation checkpointing; ZeRO / FSDP (see §6) |
| 7B | 4–8× GPU, DDP/FSDP | FSDP or ZeRO-3 is effectively required |

Everything above 1B: **validate DDP on 2 GPUs** with a short run before committing
to a long, expensive one.

---

## 4. Instrument before every long run

The trainer currently logs loss/lr/tok-s to stdout + `tqdm`. Before a multi-hour
run, add (see recommendations in [FINETUNING.md](FINETUNING.md#recommendations)):

- **Loss curves to disk** (W&B or TensorBoard): train loss, val loss, grad-norm,
  lr, tokens/sec. Diverging or flat curves are how you catch a broken run in
  minutes instead of hours.
- **Periodic sample generations** every N steps — read 3–4 completions to catch
  garbage the loss number hides.
- **Durable checkpoints**: `save_every` writes locally; on Colab, also copy to
  Google Drive / HF Hub so a disconnect doesn't lose progress. Resume is
  automatic — the trainer picks up `latest_checkpoint()` unless `--no_resume`.
- **A val split**: `tokenize_dataset` makes `val.bin`; wire a periodic
  `evaluation/perplexity.py` pass so you have a real held-out number.

**Gate to pass this phase:** val perplexity plateaus and the base model produces
fluent (if not factual) continuations. Then move to fine-tuning.

---

## 5. A note on the architecture (it's good)

JedAI's model is a clean, modern **LLaMA/Mistral-style decoder**: pre-norm
RMSNorm, RoPE, SwiGLU, optional GQA, weight tying, Flash-Attention via
`F.scaled_dot_product_attention`. This is the right recipe and it scales — the
same code runs from 50M to 7B by changing the config alone. Two things to fix as
you scale (details + rationale in [FINETUNING.md](FINETUNING.md#recommendations)):

1. **Residual/depth-aware init.** `model/model.py::_init_weights` uses a flat
   `std=0.02` for every Linear. Deep models (26–32 layers at 3B/7B) train more
   stably if the residual output projections (`attn.o_proj`, `ffn.down_proj`) are
   scaled by `1/sqrt(2 * n_layers)` (GPT-2 / LLaMA practice). Low-risk, high-value
   before the 3B/7B runs.
2. **No KV cache in `generate()`.** Fine for training; it makes chat inference
   O(T²). Add a KV cache when you care about latency (Phase 9 serving).

---

## 6. When one GPU isn't enough (3B / 7B)

`training/distributed.py` already wires DDP (data parallel: full model replicated
per GPU, gradients all-reduced). That covers you until the model + optimizer state
won't fit on one card. At 3B+ you'll want, in order:

1. **Activation checkpointing** — trade compute for memory (recompute activations
   in backward). Biggest single memory win; add `torch.utils.checkpoint` around
   each `TransformerBlock`.
2. **Mixed precision** — already on for CUDA (`torch.amp`, bf16 preferred on
   Ampere+; switch autocast dtype to `bfloat16` for stability over fp16).
3. **Sharding (FSDP or DeepSpeed ZeRO-2/3)** — shards params/grads/optimizer state
   across GPUs. This is what makes 7B trainable on commodity multi-GPU. It's a new
   code path beyond the current DDP wrapper — plan for it as a real task at the 3B
   rung, not a config flag.

---

## 7. Config template (annotated)

Copy this to `configs/<name>.yaml` and edit. Every field maps to `ModelConfig`
(model) or the trainer (optimization).

```yaml
# ── Architecture (ModelConfig) ──────────────────────────────────────────
vocab_size:   32000        # auto-synced from data/tokenized/metadata.json
d_model:      1280         # hidden size; must be divisible by n_heads
n_heads:      16           # query heads
n_kv_heads:   8            # GQA kv heads; n_heads % n_kv_heads == 0 (=n_heads for MHA)
n_layers:     16           # depth
max_seq_len:  2048         # context length
ffn_mult:     2.6875       # SwiGLU hidden = round64(d_model * this) ≈ 8/3 · d
rms_norm_eps: 1.0e-5
tie_word_embeddings: true  # true for ≤~300M, false above
rope_theta:   10000.0      # raise (e.g. 500000) only for long-context variants
dropout:      0.0          # keep 0 for large pretraining corpora
attention_dropout: 0.0

# ── Optimization (trainer) ──────────────────────────────────────────────
lr:               2.2e-4   # peak LR; scale DOWN as the model grows
lr_min:           1.0e-5   # cosine floor
weight_decay:     0.1      # applied to 2-D weights only (see optimizer.py)
warmup_steps:     1500     # linear warmup; ~1-3% of max_steps
max_steps:        150000   # set to hit your token budget (see §2)
grad_clip:        1.0
grad_accum_steps: 16       # raise to keep effective batch when lowering batch_size
batch_size:       8
num_workers:      4

log_every:  50
save_every: 2000
output_dir: checkpoints/my-model
```
