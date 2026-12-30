# JED-AI — Full Architecture & Pipeline Handoff

> A decoder-only Transformer LLM built **from scratch in PyTorch** — no HuggingFace
> `transformers`, no pretrained weights. The goals: (1) learn the complete LLM
> pipeline end-to-end, and (2) grow it into a small, human-like chatbot released in
> app-style versions (**V1 ≈ 50M params → 300M → 3B**), trained first on free
> Colab/Kaggle GPUs, later on rented GPUs.
>
> This document is the developer handoff: how data is acquired, cleaned, tokenized,
> trained, fine-tuned, served, and evaluated — plus the current state and the known
> issues you should check before continuing.

Last updated: 2026-07-06.

---

## 1. The pipeline at a glance

```
                 ┌────────────────────────────────────────────────────────────┐
                 │                    DATA ACQUISITION                        │
                 │  data/download_dataset.py   (wikitext / openwebtext / code)│
                 │  data/download_dialogue.py  (soda / dolly / alpaca chat)   │
                 │  data/oasst_to_chat.py      (OASST2 trees → chat JSONL)    │
                 │  + hand-curated files in data/dialogue_curated/            │
                 └────────────┬───────────────────────────┬───────────────────┘
                              │ pretraining text          │ chat conversations
                              ▼                           │ (JSONL, canonical schema)
   data/raw/*.txt|*.jsonl                                 │
                              │                           │
        ① CLEAN               ▼                           │
   data/clean.py  →  data/cleaned/**/*.txt                │
   (NFC, control-char strip, whitespace, URL opt,         │
    SHA-256 exact dedup across ALL files, min length)     │
                              │                           │
        ② TOKENIZER           ▼                           │
   tokenizer/train.py  →  tokenizer/tokenizer.json        │
   (byte-level BPE, 16k vocab, 8 special tokens           │
    incl. <|user|> / <|assistant|>)                       │
                              │                           │
        ③ TOKENIZE            ▼                           │
   data/tokenize_dataset.py  →  data/tokenized/           │
   (train.bin + val.bin as uint16, <eos> doc              │
    separators, metadata.json)                            │
                              │                           │
        ④ PRETRAIN            ▼                           │
   training/trainer.py + configs/*.yaml                   │
   →  checkpoints/<run>/ckpt_XXXXXXX.pt                   │
   (AMP, grad accum, cosine LR + warmup, DDP-ready,       │
    auto-resume, keeps last 3 ckpts)                      │
                              │                           │
        ⑤ CHAT SFT            ▼                           ▼
   training/finetune_chat.py  ←  tokenizer/chat_template.py (single source of truth)
   →  checkpoints/chat/ckpt_chat.pt
   (loss masked to assistant tokens only)
                              │
        ⑥ INFERENCE           ▼
   inference/generate.py (Generator) → chat.py (CLI) / inference/api.py (FastAPI)
   optional wrappers: inference/speculative.py (DSpark), inference/guarded_answer.py
                              │
        ⑦ EVALUATE            ▼
   evaluation/benchmark.py (perplexity + token accuracy report)
```

Two orchestrators run these stages back-to-back (they only shell out to the stage
scripts above, so behavior is identical to running each stage manually):

- `scripts/pipeline.py` — subcommand style: `clean | tokenizer | tokenize | pretrain | finetune | chat | all`
- `pipeline_runner.py` — flag style: `--all`, `--clean`, `--pretrain`, …

```bash
# The whole thing, one command (50M on a GTX 1650 by default):
python scripts/pipeline.py all --config configs/50m_gtx1650.yaml
```

---

## 2. Repository map

```
jed-ai/
├── data/                     ← pipeline stages ① and ③ + acquisition + corpora
│   ├── raw/                  ← INPUT: raw .txt / .jsonl dumps
│   ├── cleaned/              ← output of clean.py (mirrored tree of .txt)
│   ├── tokenized/            ← train.bin / val.bin / metadata.json
│   ├── dialogue/             ← downloaded chat data (SFT stage ⑤ input)
│   ├── dialogue_curated/     ← hand-written chat JSONL (Bisaya/Tagalog/… )
│   ├── metadata/             ← dataset stats & provenance (mostly TODO)
│   ├── clean.py              ← stage ① cleaning + dedup
│   ├── tokenize_dataset.py   ← stage ③ text → .bin
│   ├── dataset.py            ← PretokenizedDataset (np.memmap loader)
│   ├── download_dataset.py   ← pull pretraining corpora from HF datasets
│   ├── download_dialogue.py  ← pull chat/instruction data (soda/dolly/alpaca)
│   ├── oasst_to_chat.py      ← OASST2 tree → canonical chat JSONL
│   └── build_vault.py        ← Obsidian vault to visualize data coverage gaps
│
├── tokenizer/                ← stage ②
│   ├── train.py              ← trains byte-level BPE (tokenizers lib)
│   ├── tokenizer.json        ← THE tokenizer (16k vocab, committed)
│   ├── vocab.json            ← token → id convenience map
│   └── chat_template.py      ← canonical chat format + SFT loss masking (§6)
│
├── model/                    ← the network, pure PyTorch
│   ├── config.py             ← ModelConfig dataclass (single source of truth)
│   ├── embeddings.py         ← token embedding table
│   ├── rope.py               ← rotary position embeddings
│   ├── rmsnorm.py            ← RMSNorm
│   ├── attention.py          ← multi-head causal attention + optional GQA
│   ├── feedforward.py        ← SwiGLU FFN
│   ├── transformer.py        ← pre-norm TransformerBlock + stack
│   └── model.py              ← JedAI top module (+ .generate())
│
├── training/                 ← stages ④ and ⑤
│   ├── trainer.py            ← pretraining loop (AMP, accum, resume, DDP)
│   ├── finetune_chat.py      ← chat SFT with assistant-only loss masking
│   ├── optimizer.py          ← AdamW with weight-decay param filtering
│   ├── scheduler.py          ← cosine LR + linear warmup
│   ├── checkpoint.py         ← save/load ckpt_*.pt (keeps last 3)
│   └── distributed.py        ← DDP init/teardown helpers
│
├── inference/                ← stage ⑥
│   ├── generate.py           ← Generator: ckpt + tokenizer → text
│   ├── sampling.py           ← temperature / top-k / top-p
│   ├── api.py                ← FastAPI: POST /complete, /chat, GET /health
│   ├── speculative.py        ← DSpark-style speculative decoding (§7)
│   └── guarded_answer.py     ← self-consistency confidence gate (§7)
│
├── evaluation/               ← stage ⑦
│   ├── perplexity.py         ← sliding-window perplexity
│   ├── accuracy.py           ← next-token accuracy
│   └── benchmark.py          ← runs all evals, JSON report
│
├── configs/                  ← YAML per model size / hardware (§5)
├── notebooks/                ← Colab: train_free / train_50m / train_300m.ipynb
├── checkpoints/              ← training outputs (gitignored; see §9)
├── scripts/pipeline.py       ← orchestrator (subcommand style)
├── pipeline_runner.py        ← orchestrator (flag style)
├── chat.py                   ← interactive CLI tester
├── trm/                      ← ISOLATED side project (TRM/HRM recursive
│                                reasoning experiment) — NOT part of the chatbot
│                                pipeline; ignore unless working on it directly
├── docs/PRETRAINING.md       ← concept guide for stage ④
├── docs/FINETUNING.md        ← concept guide for stage ⑤
└── ROADMAP.md                ← staged plan raw-data → public agent (phases 0–11)
```

---

## 3. Stage ① — Data acquisition & cleaning

### Acquisition (`data/download_*.py`)

| Script | Produces | For |
|---|---|---|
| `download_dataset.py` | plain `.txt` in `data/raw/` (wikitext-2/103, openwebtext, the-stack-smol, github-code) | pretraining corpus |
| `download_dialogue.py` | user/assistant-marked conversations in `data/dialogue/` (soda = casual chat, dolly/alpaca = instruction) | chat SFT |
| `oasst_to_chat.py` | canonical chat JSONL from OASST2 message trees (walks the best-ranked path) | chat SFT |

For **code corpora**, always clean with `--code` afterwards so indentation survives
(indentation is syntax in Python).

### Cleaning (`data/clean.py`)

```bash
python -m data.clean --input_dir data/raw --output_dir data/cleaned \
       [--remove_urls] [--min_chars 50] [--code]
```

Input: `.txt` (whole file = one document) and `.jsonl`/`.ndjson`/`.json`
(one document per line; text pulled from the first of `text | content | body | raw`).
Per document, in order:

1. **Unicode NFC normalization**
2. **Control-character strip** (keeps `\n`, `\t`)
3. **URL removal** (opt-in via `--remove_urls`; never applied in `--code` mode)
4. **Whitespace normalization** — collapse runs of spaces/tabs, strip trailing
   whitespace, cap blank-line runs at 2. In `--code` mode leading indentation
   is preserved.
5. **Length filter** — drop documents under `--min_chars` (default 50)
6. **Exact dedup** — SHA-256 of cleaned text, deduplicated **across all files**,
   so an article appearing in both an aggregate dump and a standalone file is
   kept once.

Output mirrors the input tree: one cleaned `.txt` per source file, documents
joined by a blank line. A summary line logs `files / docs / written /
skipped_short / skipped_dup`.

**Gotchas a developer should know:**
- JSONL lines that fail to parse or lack a known text field are **skipped with
  only a log warning** — malformed curated files have silently vanished from the
  corpus this way in the past. Check the `skipped` counts and warnings after
  every clean run.
- Dedup is exact-hash only. Near-duplicate dedup (MinHash/LSH), language ID,
  quality/PII filters, and eval-set decontamination are **not built yet**
  (ROADMAP Phase 2).
- `data/build_vault.py` generates an Obsidian vault whose graph view shows
  coverage gaps in the dialogue corpus. Known finding: **Tagalog and Chinese are
  severely under-covered** relative to the project's target languages.

---

## 4. Stages ② & ③ — Tokenizer and binary dataset

### Tokenizer training (`tokenizer/train.py`)

```bash
python -m tokenizer.train --input_dir data/cleaned --vocab_size 16000 --output_dir tokenizer
```

- **Byte-level BPE** (HuggingFace `tokenizers` lib: `BPE` model + `ByteLevel`
  pre-tokenizer/decoder, `min_frequency=2`). Byte-level means no `<unk>` in
  practice — any UTF-8 text round-trips.
- **Special tokens, in fixed id order** (order matters — ids are baked into
  configs and checkpoints):

  | id | token | role |
  |---|---|---|
  | 0 | `<pad>` | padding **and** SFT loss-ignore index |
  | 1 | `<unk>` | BPE fallback |
  | 2 | `<bos>` | reserved (never emitted by the current pipeline) |
  | 3 | `<eos>` | document separator + end-of-assistant-turn |
  | 4 | `<sep>` | reserved |
  | 5 | `<mask>` | reserved |
  | 6 | `<|user|>` | chat turn marker |
  | 7 | `<|assistant|>` | chat turn marker |

- Outputs `tokenizer/tokenizer.json` (the artifact everything loads) and
  `vocab.json` (convenience map).
- **The tokenizer is frozen per major version.** Changing vocab = new major
  version = full re-tokenize + re-pretrain. The committed tokenizer is 16k;
  ROADMAP plans 32k for the 300M generation. There is **no `<|system|>` token
  yet** — adding one is a deliberate tokenizer+embedding change on the backlog.

### Binary dataset (`data/tokenize_dataset.py`)

```bash
python -m data.tokenize_dataset --input_dir data/cleaned --output_dir data/tokenized \
       --tokenizer tokenizer/tokenizer.json --val_ratio 0.1
```

- Encodes every cleaned `.txt`, appends `<eos>` at each file boundary (no `<bos>`
  anywhere — chat inference matches this convention).
- Splits train/val **by document boundary** (~`val_ratio` of tokens go to val).
- Writes flat token streams: `train.bin` / `val.bin` as **uint16** (int32 if
  vocab > 65535) plus `metadata.json`
  (`vocab_size / dtype / train_tokens / val_tokens / total_tokens`).
- The trainer **auto-syncs `vocab_size` from this metadata.json**, overriding the
  YAML value — the config numbers are aspirational, the metadata is truth.

### Loading during training (`data/dataset.py`)

`PretokenizedDataset` memory-maps the `.bin` (`np.memmap`, no RAM blow-up) and
serves **non-overlapping `max_seq_len` chunks**. It returns `input_ids == labels`;
the model's `forward()` does the one-position shift internally.

Current corpus state (committed `metadata.json`): **114.2M train / 10.4M val
tokens, 16k vocab, uint16.** For reference, Chinchilla-style ~20 tokens/param
says a 50M model wants ~1B unique tokens and a 300M wants ~6B — **the corpus,
not compute, is the project's current bottleneck.**

---

## 5. Stage ④ — Model & pretraining

### Architecture (`model/`)

Decoder-only, pre-norm Transformer — the Llama-style recipe:

```
input ids → TokenEmbedding → [ RMSNorm → Attention(+RoPE, opt. GQA) → residual
                               RMSNorm → SwiGLU FFN                 → residual ] × N
          → RMSNorm → LM head (weight-tied to embedding by default) → logits
```

| Component | Choice | Notes |
|---|---|---|
| Norm | RMSNorm (pre-norm) | `rms_norm_eps=1e-5` |
| Positions | RoPE | `rope_theta=10000`, optional `rope_scaling` |
| FFN | SwiGLU | hidden = `d_model × 2.6875` rounded up to ×64 |
| Attention | causal MHA, optional GQA | `n_kv_heads < n_heads` enables GQA |
| LM head | weight-tied | `tie_word_embeddings: true` |
| Loss | cross-entropy, `ignore_index = pad_token_id (0)` | this is what makes SFT masking work |
| Init | normal(0, 0.02) everywhere | **no depth-scaled residual init yet** (backlog) |

`ModelConfig` (`model/config.py`) is the single source of truth for architecture
hyperparameters; it is serialized **into every checkpoint**, so inference rebuilds
the exact model from the `.pt` alone.

### Configs (`configs/*.yaml`)

One YAML = architecture + optimizer schedule + batch plan + `output_dir`. The
hardware-suffixed variants keep the same architecture and only shrink
batch/sequence/steps to fit the card:

| Config | Size | Geometry | Target hardware |
|---|---|---|---|
| `free.yaml` | ~14M | tiny | free-tier smoke test |
| `test.yaml` | tiny | — | unit-test scale |
| `50m.yaml` / `50m_cpu.yaml` / `50m_gtx1650.yaml` / `50m_t4.yaml` | ~50M | 512d·8h·8L | the **V1** model |
| `150m.yaml` | ~150M | 768d·12h·12L | |
| `300m.yaml` / `300m_t4.yaml` | ~312M | 1280d·16h(8kv)·16L | **V2** target; T4 variant = batch 2 × accum 32 |
| `500m.yaml`, `1b.yaml`, `3b.yaml`, `7b.yaml` | — | GQA | future majors, untested at scale |

Measured reality (in the `300m_t4.yaml` header): a 4 GB GTX 1650 is useless at
300M (~54 tok/s after VRAM spill = 216 days/1B tokens); a free T4 does 2–4k
tok/s ≈ 4–7 days per 1.3B tokens across auto-resumed sessions.

### Training loop (`training/trainer.py`)

```bash
python -m training.trainer --config configs/50m_t4.yaml [--no_resume]
# multi-GPU (untested so far):
torchrun --nproc_per_node=4 training/trainer.py --config configs/1b.yaml
```

- **Mixed precision** via `torch.amp` autocast + `GradScaler` (fp16 on CUDA;
  bf16 switch is on the backlog).
- **Gradient accumulation** (`grad_accum_steps`) → effective batch =
  `batch_size × grad_accum × world_size`.
- **Cosine LR with linear warmup** (`scheduler.py`), applied manually per step.
- **AdamW with weight-decay filtering** (`optimizer.py`) — no decay on
  norms/embeddings/biases.
- **Gradient clipping** (`grad_clip`, default 1.0).
- **Checkpointing** (`checkpoint.py`): `ckpt_{step:07d}.pt` containing
  `model_state_dict / optimizer_state_dict / step / config`; keeps the newest 3;
  **auto-resumes** from the latest checkpoint in `output_dir` unless
  `--no_resume`. This is what makes Colab-session training survivable.
- **DDP-aware**: wraps in `DistributedDataParallel` when `torch.distributed` is
  initialized; only rank 0 logs/saves.
- The Colab notebooks (`notebooks/train_*.ipynb`) are thin wrappers: clone repo,
  install deps, mount Drive for checkpoint persistence, run the stages.

**Not built yet (know before a long run):** loss-curve logging to W&B/TensorBoard,
periodic sample generations during training, and durable off-machine checkpoint
sync beyond the notebook's Drive mount (ROADMAP Phase 4).

---

## 6. Stage ⑤ — Chat fine-tuning (SFT)

### The chat format (`tokenizer/chat_template.py`) — **read this file first**

It is the **single source of truth** shared by the data converters, the SFT
dataset, and the inference chat loop, so training and inference can never drift:

```
<|user|>
{user turn}
<|assistant|>
{assistant reply}<eos>
<|user|>
...
```

Deliberate choices encoded there:
- `<eos>` closes **every** assistant turn → the model learns to stop.
- **No `<bos>`** — matches pretraining, which only uses `<eos>` separators.
- **Loss only on assistant tokens** (including the closing `<eos>`); user turns
  and both role markers are masked to `ignore_id = 0` (= `<pad>` = the model's
  cross-entropy `ignore_index`).
- Only `user`/`assistant` roles exist. A system persona needs a new
  `<|system|>` special token first.
- Storage schema is JSONL, one conversation per line:
  `{"messages": [{"role": "user", "content": "..."}, ...]}`.
  `iter_conversations()` also tolerantly reads JSON arrays, concatenated JSON,
  scenario trees, and the legacy flat-`.txt` marker format.

### The fine-tune (`training/finetune_chat.py`)

```bash
python -m training.finetune_chat \
    --base_checkpoint checkpoints/50m_gtx1650/ckpt_XXXXXXX.pt \
    --data data/dialogue/conversations.txt \
    --output_dir checkpoints/chat --epochs 3
```

- One training example per conversation (no blind chunking across conversation
  boundaries), labels masked via `encode_for_training()`.
- Batches right-padded to the longest example (safe under causal attention).
- Low LR continued training of the base checkpoint; saves `ckpt_chat.pt`.
- `scripts/pipeline.py finetune` auto-picks the newest **base** checkpoint
  (excludes `chat*/` dirs) when `--base_checkpoint` is omitted.

Test the result: `python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --chat`
(`--chat` makes `chat.py` wrap input with `build_prompt()` and stop at `<eos>`).

---

## 7. Stage ⑥ — Inference & serving

- **`inference/generate.py` — `Generator`**: loads a checkpoint (rebuilding
  `ModelConfig` from the ckpt's embedded config) + `tokenizer.json`, runs
  autoregressive generation with `inference/sampling.py` (temperature, top-k,
  top-p). `JedAI.generate` uses a **KV cache** (`model/attention.py::KVCache`):
  each new token runs only itself through the model (O(T) instead of O(T²));
  output is token-identical to the uncached path (`tests/test_kv_cache.py`).
- **`chat.py`** — interactive CLI; auto-finds the newest checkpoint; `--chat`
  enables the chat template.
- **`inference/api.py`** — FastAPI server: `POST /complete`, `POST /chat`,
  `GET /health`. One global `Generator` loaded at startup.
  ⚠️ Dev-grade: `allow_origins=["*"]`, no auth, no rate limiting, no streaming —
  harden before any public deploy (ROADMAP Phase 9).
- **`inference/speculative.py`** — DSpark-style speculative decoding
  (anchor → draft → single verify pass). Lossless by construction: greedy output
  is token-identical to `JedAI.generate`, sampled output is
  distribution-preserving. The bundled drafter is training-free n-gram prompt
  lookup; **measured acceptance on JedAI chat is ≈0%**, so there is no real
  speedup until either a trained drafter is slotted in (the `drafter` arg is a
  plain callable) or a KV cache makes verify passes cheap. Tests:
  `tests/test_speculative.py`.
- **`inference/guarded_answer.py`** — optional self-consistency layer: samples N
  independent answers, measures agreement + log-prob confidence, then answers /
  hedges / abstains. Wraps any `Generator`; has an optional `fact_check` hook
  for RAG-style truth checking.

---

## 8. Stage ⑦ — Evaluation

```bash
python -m evaluation.benchmark --checkpoint <ckpt.pt> --data_dir data/cleaned --output eval_results.json
```

- `perplexity.py` — sliding-window perplexity on held-out text.
- `accuracy.py` — next-token accuracy.
- `benchmark.py` — runs both, prints/saves a consolidated JSON report.

Not built yet: a fixed ~50-prompt "vibe eval" set re-run each version,
LLM-as-judge comparisons, decontamination checks, and a per-version score log
(ROADMAP Phase 7). **Add the fixed prompt set before the next long training run**
so regressions are catchable.

---

## 9. Current state (what exists and what actually works)

### Working end-to-end (verified 2026-07)

| Artifact | Status |
|---|---|
| `tokenizer/tokenizer.json` (16k) | ✅ committed, round-trips |
| `data/tokenized/` train 114.2M / val 10.4M tokens | ✅ built |
| `checkpoints/50m_gtx1650/` (50M base) | ✅ trains, resumes, val ppl ≈ 26 |
| `checkpoints/chat/` (chat v1 SFT on the 50M base) | ✅ works with `chat.py --chat` |
| Full pipeline scripts (`scripts/pipeline.py all`) | ✅ runs clean → chat |
| Colab notebooks (free / 50m / 300m-T4) | ✅ built; 300M ones **not yet pushed** |

### Broken / orphaned — do not trust

- **`checkpoints/chat_v2` is orphaned.** It was trained against a 32k-vocab
  tokenizer whose base checkpoint and `tokenizer.json` are **not in the repo**.
  Loading it with the committed 16k tokenizer mis-decodes every token. Either
  recover its matching tokenizer+base pair or delete it. (This is why ROADMAP
  Phase 3 says: ship `tokenizer.json` alongside every released checkpoint.)
- `data/tokenized/train.bin.bak` is a stale backup — ignore.
- `trm/` is an isolated learning experiment (Tiny Recursive Model), not a
  pipeline component and not a chatbot replacement.

### Known issues & prioritized backlog

1. **Data volume + coverage is the real blocker** — ~114M unique train tokens
   feeds a 50M model at ~11 epochs for the planned 300M run; target ~1B tokens
   for a respectable 50M, ~6B for 300M. Tagalog & Chinese are severely
   under-covered for the multilingual goal (use `data/build_vault.py` to see gaps).
2. ~~**KV cache**~~ — done for `generate()`. Still TODO: wire it into
   `inference/speculative.py` so verify passes stop re-running the prefix.
3. **`<|system|>` special token** — needed for personas; a tokenizer change, so
   schedule it with the next major version's tokenizer retrain (32k planned).
4. **Depth-scaled residual init + bf16 autocast** in trainer — cheap training
   stability/quality wins flagged in the 2026-07-02 architecture review.
5. **Training observability** — W&B/TensorBoard logging + periodic sample
   generations before the next multi-day run.
6. **Cleaning hardening** — near-dup dedup, language ID, PII scrub,
   per-source stats manifest (ROADMAP Phase 2); make malformed-JSONL drops loud.
7. **API hardening + streaming** before any public URL (ROADMAP Phase 9).

### Conventions

- **Versioning:** major = new pretrain (new tokenizer allowed), minor = new
  fine-tune/alignment on the same base, patch = serving/bugfix. The tokenizer is
  **frozen within a major version**.
- **A released checkpoint is only complete with its matching `tokenizer.json`
  and config** — the chat_v2 incident is the cautionary tale.
- `ROADMAP.md` phases 0–11 (each with a "gate to pass") is the authoritative
  forward plan; `docs/PRETRAINING.md` and `docs/FINETUNING.md` explain the
  concepts behind stages ④/⑤.

---

## 10. Quick start for the incoming developer

```bash
pip install -r requirements.txt

# Sanity checks
python test_tokenizer.py            # tokenizer round-trip
python test_model.py                # forward pass shapes
python -m pytest tests/             # speculative decoding invariants

# Smoke-run the whole pipeline at toy scale
python scripts/pipeline.py all --config configs/free.yaml

# Talk to the current best model
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --chat
```

Then read, in order: `tokenizer/chat_template.py` (the contract everything hangs
on), `model/config.py`, `training/trainer.py`, `ROADMAP.md`.
