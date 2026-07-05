# JedAI Fine-Tuning Guide (Chat / SFT) + Agentic & Human-Like Recommendations

Pretraining ([PRETRAINING.md](PRETRAINING.md)) gives you a **base model** that
continues text. Fine-tuning turns it into something that **answers** — a chatbot
— and (later) into an **agent** that can use tools and memory.

---

## 1. What the repo already does well

`training/finetune_chat.py` is **proper SFT**, not naive continued-LM:

- **Loss is masked to assistant tokens only** (`tokenizer/chat_template.py::encode_for_training`).
  The model learns to *respond*, not to parrot the user's turn. This is the single
  most important thing to get right, and it's done.
- **One masked example per conversation**, so chunks don't straddle conversation
  boundaries — critical for a small model that can't waste capacity.
- **Single source of truth for the chat format** (`tokenizer/chat_template.py`) is
  imported by the data converter, the trainer, *and* `chat.py`, so training and
  inference see the exact same structure. Format drift is a classic cause of
  "scripted / broken" replies, and this design avoids it.
- **`<eos>` closes every assistant turn**, so the model learns to stop cleanly.

The canonical format:

```
<|user|>
{user message}
<|assistant|>
{assistant reply}<eos>
```

Low LR (default `5e-5`, weight decay 0) so fine-tuning doesn't wreck the base.

---

## 2. Fine-tuning workflow

```bash
# 1. Pretrain (or reuse) a base checkpoint  →  checkpoints/50m/ckpt_XXXX.pt
# 2. Get conversations into JSONL (preferred) — see the template in §6
# 3. Chat-tune:
python -m training.finetune_chat \
    --base_checkpoint checkpoints/50m/ckpt_0050000.pt \
    --data data/dialogue/conversations.jsonl \
    --output_dir checkpoints/chat \
    --epochs 3 --batch_size 8 --lr 5e-5

# 4. Talk to it:
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --chat

# 5. Or with the "think before answering" guard (self-consistency):
python chat.py --checkpoint checkpoints/chat/ckpt_chat.pt --guard
```

**Gate to pass:** in `chat.py`, the model stays in character, answers the actual
question, and stops cleanly at `<eos>` (no rambling into a fake next turn).

### Scaling fine-tuning up the ladder
Fine-tuning is cheap relative to pretraining — a few epochs over your SFT set. The
recipe is the same at every rung; just point `--base_checkpoint` at the bigger base
and lower the LR a touch as the model grows (50M: `5e-5` → 3B/7B: `1e-5`–`2e-5`).
Keep `weight_decay 0` and keep epochs low (2–3) to avoid over-fitting a small SFT set.

---

## 3. Making it reply like a real human (data > tricks)

For a small model, **voice comes from the SFT data**, not from sampling knobs.
Priorities, highest-leverage first:

1. **Curate for the voice you want.** If you want "warm, natural, a bit old-school,"
   your assistant replies must read that way. Blend sources deliberately:
   high-quality instruction data (OASST — you already have `oasst_to_chat.py`),
   plus natural multi-turn dialogue, plus a small hand-written set in *your* target
   voice. A few hundred excellent examples beat tens of thousands of bland ones.
2. **Multi-turn, not just single-turn.** Human-like means remembering context
   across turns. `chat_template.py` already renders history; make sure a good chunk
   of your SFT data is genuinely multi-turn so the model learns to use it.
3. **Diversity of intent.** Questions, chit-chat, refusals, "I don't know,"
   clarifying questions, follow-ups. If the data never says "I'm not sure," the
   model never will either.
4. **Consistent persona.** Decide JedAI's name, tone, and limits and keep them
   consistent across examples. Contradictory personas → an inconsistent bot.
5. **Sampling for "alive" feel** (secondary): the current defaults are good —
   `temperature 0.9`, `top_k 40`, `top_p 0.95`, `repetition_penalty 1.3`,
   `min_new_tokens 24`. The repetition penalty is the biggest cure for the robotic
   looping small models fall into.

### The one structural gap for persona: no `<|system|>` token

`tokenizer/train.py` reserves `<pad> <unk> <bos> <eos> <sep> <mask> <|user|>
<|assistant|>` — but **there is no `<|system|>` token**. A system message is how
you set persona/behavior at inference without baking it into every example. To add
one (this is a **new major version** — it changes the tokenizer/embedding):

1. Add `"<|system|>"` to `SPECIAL_TOKENS` in `tokenizer/train.py` and retrain the
   tokenizer (or place it in a pre-reserved slot so IDs don't shift).
2. Teach `render()`/`build_prompt()` in `chat_template.py` to emit a leading
   `<|system|>\n{persona}` block, and mask it in `encode_for_training` (like user
   turns).
3. Include a system line in SFT examples so the model learns to condition on it.

Until then, you can fake a soft persona by prepending it to the first user turn —
weaker, but zero tokenizer changes.

---

## 4. Making it *agentic* (tools, memory, RAG, planning)

A 50M model is weak at reasoning/tool-use, so **let the orchestration layer carry
the load** while the model grows. The repo already has the seed of this in
`inference/guarded_answer.py` (reason → confidence → gate). Build outward in this
order (highest value first):

1. **Memory.** Short-term is already implicit (conversation history in the prompt).
   Add long-term: a small vector store of past turns / user facts, retrieved and
   prepended each turn. (Mirrors how coding assistants keep a memory directory.)
2. **Retrieval (RAG).** Biggest quality win for a small model: let JedAI answer
   from a knowledge base instead of only its weights. It offloads *facts* to
   retrieval so the model only has to be *fluent*. Wire a retriever into the
   `fact_check` hook that `guarded_answer.py` already exposes.
3. **Tool / function calling.** Define a tiny tool schema (search, calculator, app
   actions). Reserve tool tokens (e.g. `<|tool_call|>` / `<|tool_result|>`) the
   same way you'd add `<|system|>`, fine-tune on tool-call traces so the model
   emits structured calls, and have the orchestrator execute them and feed results
   back.
4. **Planning loop.** An agent runtime that does observe → think → act → repeat with
   a step budget and stop conditions. Keep it outside the model at first.
5. **Guardrails.** Validate tool inputs, sandbox actions, cap loops, log every
   action. Essential once the agent can actually *do* things.

**Pragmatic hybrid for "now":** let JedAI own persona/chat, and let a stronger model
(e.g. Claude via the API) own hard tool-use/planning, then shift load onto JedAI as
it scales to 1B/3B. This makes the agent genuinely useful today instead of waiting
for the model to be big enough.

**Gate to pass:** JedAI completes a multi-step task using at least one real tool +
memory, reliably and safely.

---

## 5. Recommendations (assessment of the current structure) {#recommendations}

**Verdict: the structure is good.** Clean separation (model / data / tokenizer /
training / inference / evaluation), a single-source-of-truth chat format, correctly
masked SFT, and a modern architecture that scales by config alone. These are the
things people usually get wrong, and they're right here. The items below are
polish/scaling fixes, not rewrites.

**Do before the big (3B/7B) runs:**
- **Depth-aware weight init.** `model/model.py::_init_weights` applies a flat
  `std=0.02` to every Linear. Scale the residual output projections (`o_proj`,
  `down_proj`) by `1/sqrt(2 * n_layers)` (GPT-2/LLaMA). Matters for stability at
  26–32 layers. Low risk, high value.
- **`_init_weights` silently overrides the embedding init.** `self.apply(...)` runs
  after `TokenEmbedding._reset_parameters`, so the `std = d_model**-0.5` init and
  padding-row zeroing in `model/embeddings.py` are discarded (embeddings end up at
  `std=0.02`). With weight tying that's actually a fine value — but the
  `embeddings.py` code and its docstring are now dead/misleading. Either drop that
  code or make `_init_weights` skip the shared embedding. Cosmetic, but it will
  confuse future-you.
- **Switch large-model autocast to bf16.** On Ampere+ (`3B/7B`), `bfloat16` is more
  stable than fp16 and avoids GradScaler headaches.

**Do before serving/latency matters (Phase 9):**
- **KV cache in `generate()`.** Today each new token re-runs the full forward over
  the whole context → O(T²) and slow. A KV cache is the standard fix and makes chat
  feel real-time. Also add **streaming** output (token-by-token) — it *feels* far
  more alive even at the same speed.
- **`generate()` is batch-1 only** (`next_token.item() == eos`). Fine for `chat.py`;
  revisit if you serve batched requests.

**Do before a public launch:**
- **Add `<|system|>`** (§3) so you can set persona without retraining.
- **Instrumentation** (W&B/TensorBoard, val perplexity, a fixed ~50-prompt eval set
  you re-read every version) so you can tell whether a new version is actually
  better. See [PRETRAINING.md §4](PRETRAINING.md).
- **Serving hygiene** in `inference/api.py`: it currently allows `origins=["*"]` —
  lock down CORS, add input length caps and rate limiting before it's public.

**Data-side (from your project notes):**
- Tagalog/Chinese are severely under-covered vs. English; malformed curated files
  are silently dropped by `data/clean.py`. If multilingual/Bisaya is a goal, fix the
  silent drops and rebalance the mix *before* the next major pretrain — a base
  model can't learn a language that isn't in the corpus.

---

## 6. SFT data template (JSONL — one conversation per line)

Preferred format. Store as `data/dialogue/*.jsonl`. Data stays separate from the
format, so replies containing blank lines, lists, or code can't collide with a
delimiter.

```jsonl
{"messages": [{"role": "user", "content": "hey, what's your name?"}, {"role": "assistant", "content": "I'm JedAI — nice to meet you. What should I call you?"}]}
{"messages": [{"role": "user", "content": "can you explain photosynthesis simply?"}, {"role": "assistant", "content": "Sure. Plants take sunlight, water, and carbon dioxide, and turn them into sugar for energy — releasing oxygen as a bonus. That's photosynthesis in one breath."}]}
{"messages": [{"role": "user", "content": "what's the capital of Atlantis?"}, {"role": "assistant", "content": "Atlantis is a mythical place, so it doesn't have a real capital. Did you mean a real country? Happy to help with that."}]}
{"messages": [{"role": "user", "content": "translate 'good morning' to Tagalog"}, {"role": "assistant", "content": "\"Magandang umaga.\" You can add \"po\" — \"Magandang umaga po\" — to sound more polite."}, {"role": "user", "content": "and to Bisaya?"}, {"role": "assistant", "content": "\"Maayong buntag.\" Same idea, just the Cebuano version."}]}
```

Rules that keep training clean:
- Every conversation **must contain at least one `assistant` turn** (others are
  skipped by `iter_conversations`).
- Only `user` / `assistant` roles are understood today (no `system` — see §3).
- Multi-turn is encouraged: put several user/assistant pairs in one `messages` list.
- Legacy flat `.txt` (marker blocks split on `<eos>`) still loads, but JSONL is
  preferred and collision-proof.

Convert existing OASST data with the tool you already have:

```bash
python -m data.oasst_to_chat   # → JSONL in the chat format above
```
