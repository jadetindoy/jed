# JedAI

> A modern, high-performance decoder-only Transformer language model — built from scratch in PyTorch.

JedAI implements modern LLM architectural innovations including **Pre-Norm RMSNorm**, **Rotary Position Embeddings (RoPE)**, **SwiGLU feed-forward networks**, **Grouped-Query Attention (GQA)**, **Weight Tying**, and a **Byte-Pair Encoding (BPE) tokenizer**.

It provides a complete end-to-end stack: from data harvesting and cleaning, through pretraining and instruction fine-tuning (SFT), to interactive CLI chat with guarded self-consistency and REST API serving.

---

## Architecture & Pipeline

```
Data Collection          (data/download_dataset.py / custom text in data/raw/)
       │
       ▼
Data Cleaning Pipeline   (data/clean.py)
       │
       ▼
Tokenizer Training       (tokenizer/train.py -> tokenizer/tokenizer.json)
       │
       ▼
Pre-tokenization         (data/tokenize_dataset.py -> data/tokenized/train.bin)
       │
       ▼
Transformer Pretraining  (training/trainer.py -> checkpoints/)
       │
       ▼
Instruction SFT          (training/finetune_chat.py -> checkpoints/chat/)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
Interactive CLI Chat              FastAPI REST Server
(chat.py / guarded reasoning)     (inference/api.py)
```

---

## Project Structure

```
jed-ai/
│
├── data/                         ← Dataset ingestion, cleaning & tokenization
│   ├── raw/                      ← Drop raw .txt or .jsonl files here
│   ├── cleaned/                  ← Output of clean.py
│   ├── tokenized/                ← Binary shards (train.bin, val.bin, metadata.json)
│   ├── dialogue_curated/         ← SFT conversational datasets (e.g. Bisaya greetings)
│   ├── clean.py                  ← Data cleaning, deduplication & normalization
│   ├── dataset.py                ← High-speed memory-mapped PyTorch Dataset (np.memmap)
│   ├── download_dataset.py       ← Download standard corpora (wikitext, openwebtext, code)
│   ├── download_dialogue.py      ← Download instruction/chat corpora (dolly, alpaca, soda)
│   ├── tokenize_dataset.py       ← Pre-tokenizes text into binary memory-mapped files
│   └── build_vault.py            ← Knowledge graph / structured memory builder
│
├── tokenizer/                    ← Byte-Pair Encoding (BPE) tokenizer
│   ├── train.py                  ← Train BPE tokenizer on cleaned text
│   ├── chat_template.py          ← Single source of truth for chat format & SFT loss masking
│   ├── tokenizer.json            ← Trained tokenizer configuration & vocabulary
│   └── vocab.json                ← Token-to-ID mapping
│
├── model/                        ← Transformer neural network architecture
│   ├── config.py                 ← ModelConfig dataclass & hyperparameter validation
│   ├── rmsnorm.py                ← RMSNorm layer (faster than LayerNorm, no mean centering)
│   ├── rope.py                   ← Rotary Position Embedding (relative position awareness)
│   ├── embeddings.py             ← Token embeddings (with optional head weight tying)
│   ├── attention.py              ← Causal Multi-Head Attention & Grouped-Query Attention (GQA)
│   ├── feedforward.py            ← SwiGLU feed-forward network
│   ├── transformer.py            ← TransformerBlock and stacked layers
│   └── model.py                  ← Top-level JedAI causal language model
│
├── training/                     ← Training infrastructure
│   ├── trainer.py                ← Pretraining loop with Mixed Precision (AMP) & DDP
│   ├── finetune_chat.py          ← Instruction/chat SFT with assistant-only loss masking
│   ├── optimizer.py              ← AdamW with weight decay parameter filtering
│   ├── scheduler.py              ← Cosine learning rate schedule with linear warmup
│   ├── checkpoint.py             ← State checkpointing and automatic recovery
│   └── distributed.py            ← DistributedDataParallel (DDP) helpers
│
├── inference/                    ← Generation and serving
│   ├── generate.py               ← Autoregressive Generator class with KV caching
│   ├── sampling.py               ← Temperature, top-k, top-p & repetition penalty
│   ├── guarded_answer.py         ← Self-consistency confidence check & hedge before answering
│   ├── speculative.py            ← Speculative decoding for accelerated inference
│   └── api.py                    ← FastAPI REST server (/complete, /chat, /health)
│
├── evaluation/                   ← Evaluation benchmarks
│   ├── perplexity.py             ← Sliding-window perplexity evaluation
│   ├── accuracy.py               ← Token-level prediction accuracy
│   └── benchmark.py              ← Consolidated evaluation report runner
│
├── configs/                      ← Model configurations (YAML)
│   ├── 50m.yaml                  ← 512d · 8L · 8h · ~42M params (tied)
│   ├── 50m_gtx1650.yaml          ← Config tuned for GTX 1650 / 4GB VRAM
│   ├── 50m_t4.yaml               ← Config optimized for Google Colab T4
│   ├── 150m.yaml                 ← 768d · 12L · 12h · ~111M params
│   ├── 300m.yaml                 ← 1280d · 16L · 16/8h (GQA) · ~332M params
│   ├── 500m.yaml                 ← 1024d · 24L · 16/8h (GQA) · ~344M params
│   ├── 1b.yaml                   ← 2048d · 16L · 16/8h (GQA) · ~0.87B params
│   ├── 3b.yaml                   ← 3072d · 26L · 24/6h (GQA) · ~2.8B params
│   └── 7b.yaml                   ← 4096d · 32L · 32/8h (GQA) · ~5.9B params
│
├── trm/                          ← Tiny Recursive Reasoning side-project (HRM/TRM style)
│   ├── README.md                 ← TRM design and experiments guide
│   └── trm.py                    ← Deep supervision recursive reasoning model
│
├── docs/                         ← In-depth documentation
│   ├── ARCHITECTURE.md           ← Complete architectural breakdown and tensor shapes
│   ├── PRETRAINING.md            ← Scaling ladder and pretraining guide
│   └── FINETUNING.md             ← SFT fine-tuning, loss masking, and agentic workflows
│
├── chat.py                       ← Interactive CLI tester (raw, chat template, or guarded)
├── pipeline_runner.py            ← All-in-one pipeline orchestrator (clean -> chat)
├── test_model.py                 ← Model verification & sanity check script
├── test_tokenizer.py             ← Tokenizer round-trip verification script
├── requirements.txt              ← Python dependencies
└── README.md                     ← Project documentation
```

---

## How to Use This

### 1. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/jadetindoy/jed-ai.git
cd jed-ai
pip install -r requirements.txt
```

Verify your environment and PyTorch setup:

```bash
# Verify the BPE tokenizer
python test_tokenizer.py

# Verify the Transformer architecture and forward pass
python test_model.py
```

---

### 2. Quick Run: All-In-One Pipeline (`pipeline_runner.py`)

`pipeline_runner.py` is an orchestrator that runs the entire lifecycle automatically.

#### Run everything in one command:
```bash
python pipeline_runner.py --all --config configs/50m_t4.yaml --chat_data data/dialogue_curated/bisaya_greetings.jsonl
```

#### Or run individual stages as needed:
```bash
# Clean raw data
python pipeline_runner.py --clean

# Train BPE tokenizer
python pipeline_runner.py --train_tokenizer --vocab_size 16000

# Pre-tokenize dataset into binary shards
python pipeline_runner.py --tokenize --val_ratio 0.05

# Pretrain base model
python pipeline_runner.py --pretrain --config configs/50m_gtx1650.yaml

# Fine-tune base checkpoint on chat conversations
python pipeline_runner.py --finetune --config configs/50m_gtx1650.yaml --chat_data data/dialogue_curated/bisaya_greetings.jsonl

# Launch interactive chat
python pipeline_runner.py --chat
```

---

### 3. Step-by-Step Manual Workflow

If you prefer granular control over each step:

#### Step 1: Collect Raw Data
Place your raw `.txt` or `.jsonl` files in `data/raw/`, or download an open-source corpus:
```bash
# Examples: wikitext-2 (~12 MB), wikitext-103 (~520 MB), openwebtext, the-stack-smol
python -m data.download_dataset --dataset wikitext-2
```

#### Step 2: Clean and Deduplicate
Clean the raw text (normalizes unicode, removes control chars, collapses whitespace, and deduplicates documents):
```bash
python -m data.clean --input_dir data/raw --output_dir data/cleaned

# For programming source code, preserve indentation:
python -m data.clean --input_dir data/raw --output_dir data/cleaned --code
```

#### Step 3: Train the Tokenizer
Train a Byte-Pair Encoding (BPE) tokenizer that includes special chat turn markers (`<|user|>`, `<|assistant|>`):
```bash
python -m tokenizer.train --input_dir data/cleaned --vocab_size 16000 --output_dir tokenizer
```

#### Step 4: Pre-tokenize into Binary Shards
Tokenize cleaned text into memory-mapped binary files (`train.bin`, `val.bin`) and `metadata.json`:
```bash
python -m data.tokenize_dataset \
    --input_dir data/cleaned \
    --tokenizer tokenizer/tokenizer.json \
    --output_dir data/tokenized \
    --val_ratio 0.01
```

#### Step 5: Pretrain the Base Model
Pretrain the Transformer base model:
```bash
# Single GPU / Local workstation:
python -m training.trainer --config configs/50m_gtx1650.yaml

# Resume training from a previous checkpoint:
python -m training.trainer --config configs/50m_gtx1650.yaml --resume checkpoints/50m_gtx1650/ckpt_0010000.pt

# Multi-GPU training via PyTorch DDP:
torchrun --nproc_per_node=4 -m training.trainer --config configs/1b.yaml
```

#### Step 6: Chat / SFT Instruction Fine-Tuning
Turn your pretrained base model into a helpful conversational assistant:
```bash
# Download conversational data (e.g. Dolly, Alpaca, or Soda):
python -m data.download_dialogue --dataset dolly

# Fine-tune with masked assistant loss:
python -m training.finetune_chat \
    --base_checkpoint checkpoints/50m_gtx1650/ckpt_0010000.pt \
    --data data/dialogue_curated/bisaya_greetings.jsonl \
    --output_dir checkpoints/chat \
    --epochs 3 \
    --batch_size 8 \
    --lr 5e-5
```

---

### 4. Interactive Chatting (`chat.py`)

Test and talk to your trained model directly in your terminal:

```bash
# 1. Automatically finds and loads the newest checkpoint:
python chat.py

# 2. Chat mode with a fine-tuned checkpoint (applies <|user|> / <|assistant|> template):
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --chat

# 3. Guarded Reasoning Mode (samples 5 outputs, self-consistency check, hedges if unsure):
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --guard --guard_samples 5

# 4. Custom sampling parameters:
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --chat \
    --temperature 0.85 \
    --top_k 40 \
    --top_p 0.95 \
    --repetition_penalty 1.3 \
    --max_new_tokens 120
```

---

### 5. Serving via FastAPI REST Server (`inference/api.py`)

Deploy JedAI as an HTTP service:

```bash
python -m inference.api --checkpoint checkpoints/chat/ckpt_chat.pt --port 8000
```

#### Example: Chat Completion
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_message": "Kumusta ka?",
    "system_prompt": "You are JedAI, a friendly AI assistant.",
    "temperature": 0.8,
    "max_new_tokens": 100
  }'
```

#### Example: Raw Text Completion
```bash
curl -X POST http://localhost:8000/complete \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Artificial intelligence is",
    "temperature": 0.7,
    "max_new_tokens": 80
  }'
```

---

### 6. Evaluation & Benchmarking

Evaluate model quality on validation text:

```bash
# Consolidated benchmark (Perplexity + Token-level Accuracy):
python -m evaluation.benchmark \
    --checkpoint checkpoints/50m_gtx1650/ckpt_0010000.pt \
    --data_dir data/cleaned \
    --output eval_results.json

# Sliding-window perplexity:
python -m evaluation.perplexity \
    --checkpoint checkpoints/50m_gtx1650/ckpt_0010000.pt \
    --data_dir data/cleaned

# Token-level accuracy:
python -m evaluation.accuracy \
    --checkpoint checkpoints/50m_gtx1650/ckpt_0010000.pt \
    --data_dir data/cleaned
```

---

## Model Specifications & Scaling Ladder

JedAI models adhere to compute-optimal Chinchilla scaling (~20 tokens per parameter):

| Config | d_model | Layers | Heads (Q/KV) | Context | Weight Tying | ~Params | Chinchilla Tokens |
|---|---|---|---|---|---|---|---|
| `50m.yaml` | 512 | 8 | 8/8 | 2048 | Yes | ~42M | ~0.8B |
| `50m_t4.yaml` | 640 | 8 | 10/10 | 1024 | Yes | ~50M | ~1.0B |
| `50m_gtx1650.yaml` | 640 | 8 | 10/10 | 512 | Yes | ~50M | ~1.0B |
| `150m.yaml` | 768 | 12 | 12/12 | 2048 | Yes | ~111M | ~2.2B |
| `300m.yaml` | 1280 | 16 | 16/8 (GQA) | 2048 | Yes | ~332M | ~6.6B |
| `500m.yaml` | 1024 | 24 | 16/8 (GQA) | 4096 | Yes | ~311M | ~6.2B |
| `1b.yaml` | 2048 | 16 | 16/8 (GQA) | 4096 | No | ~0.87B | ~17B |
| `3b.yaml` | 3072 | 26 | 24/6 (GQA) | 4096 | No | ~2.8B | ~56B |
| `7b.yaml` | 4096 | 32 | 32/8 (GQA) | 4096 | No | ~5.9B | ~118B |

### Key Architectural Choices

| Component | Choice | Motivation |
|---|---|---|
| **Normalization** | RMSNorm | Up to 10-50% faster than standard LayerNorm with zero loss in training stability. |
| **Position Encoding** | RoPE (Rotary) | Relative position awareness without extra trainable position parameters; extrapolates better. |
| **FFN Activation** | SwiGLU | Superior perplexity and convergence compared to standard ReLU or GELU. |
| **Attention** | GQA (Grouped-Query) | Reduces KV cache memory consumption during autoregressive decoding on larger models. |
| **Weight Tying** | Optional | Ties token embedding weights with LM head weights; saves parameters on smaller models. |

---

## Side Project: Tiny Recursive Reasoning (TRM)

Inside `trm/` is an experimental implementation of **recursive reasoning** (HRM/TRM style) for puzzle solving (e.g., digit sorting, Sudoku, ARC-AGI).

```bash
# Train the toy recursive reasoning sorter (~1 min on CPU):
python -m trm.trm

# Ablation: test without deep supervision:
python -m trm.trm --n_sup 1
```
For more details, see [trm/README.md](trm/README.md).

---

## Further Reading

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Comprehensive technical deep dive into modules, tensor shapes, and math.
- [docs/PRETRAINING.md](docs/PRETRAINING.md) — Multi-GPU training guidelines, mixed precision, and scaling advice.
- [docs/FINETUNING.md](docs/FINETUNING.md) — Chat template details, SFT loss masking, and conversational formatting.

---

## License

**Proprietary — all rights reserved.** See [LICENSE](LICENSE).

JED AI is made available for viewing and evaluation only. It may not be used,
copied, modified or distributed without a written licence from the copyright
holder. Commercial, OEM and evaluation licences are available — enquiries to
jadetindoy@hotmail.com.

This licence covers source code only. Trained model weights and training data
are **not** licensed by it and are not distributed with this repository.
