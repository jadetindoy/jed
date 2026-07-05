# TRM — recursive reasoning, side project

A tiny, standalone implementation of the **recursive reasoning model** from the
diagram (TRM / HRM style). It exists purely to **learn the mechanism**. It does
**not** touch the JedAI chatbot in `model/` — different architecture, different
purpose.

> ⚠️ This is a reasoning-**puzzle** solver, not a chatbot. It refines a whole
> fixed-size answer in place; it does **not** generate text one token at a time.
> That's why it can't replace `model/model.py`.

## The diagram, mapped to the code

| Diagram box | Code in [`trm.py`](trm.py) |
|---|---|
| Input (x) [Question] | `x = embed(input_ids) + pos` — fixed |
| Prediction (y) [Answer] | `y`, starts at zeros, refined each step |
| Latent (z) [Reasoning] | `z`, the scratchpad |
| (x)⊕(y)⊕(z) → 4× block | `self._net(x + y + z)` |
| Step 1..n: update z given x,y,z | inner loop over `n_reason` |
| Step n+1: update y given y,z | one `y = _net(y + z)` |
| Applied N_sup = 16 times | outer loop over `n_sup` |
| Reverse Embedding → CE loss | `head(norm(y))` + `cross_entropy` |

The one **new** piece vs. the chatbot: attention here is **bidirectional**
(`is_causal=False`). The chatbot's [`model/attention.py`](../model/attention.py)
is hard-wired causal, which is correct for text generation but wrong for
whole-grid puzzle reasoning. `RMSNorm` is reused directly from `model/`.

## The two ideas that make it work

1. **Recursion, not depth.** One small block-stack is *reused* many times
   (`n_reason` × `n_sup`) instead of stacking many unique layers. That's why a
   TRM can be ~7M params and still "think" a lot.
2. **Deep supervision.** After each of the `n_sup` steps we decode `y`, add a
   loss, then **detach** `y` and `z`. Gradients flow only within one step, never
   through all 16. Cheap and stable — this is the whole trick.

## Run it

```bash
python -m trm.trm                 # train the toy sorter (~1 min on CPU)
python -m trm.trm --n_sup 1       # ablation: kill deep supervision -> worse
python -m trm.trm --n_reason 6    # more inner reasoning per step
```

The toy task is **sorting digits** (input scrambled → output sorted). It's
generated for free and needs the model to see the whole sequence at once, so
it's a clean way to watch the loop learn. Look for `fully_sorted` climbing
toward 100%.

### Learn by experimenting
- Set `--n_sup 1` vs `--n_sup 8` and compare how fast/high `fully_sorted` goes.
- Set `--n_reason 1` vs `6`. More inner steps = more "thinking" per refinement.
- These knobs are the `n` and `N_sup` from the diagram.

## Going further (a real reasoning task)

Sorting is easy on purpose. To see recursion actually *pay off*, swap in a real
puzzle where one pass isn't enough:

1. **Sudoku** (the canonical TRM benchmark). Represent each puzzle as 81 tokens
   (0 = blank, 1–9 = digits); target = the solved grid. Set `seq_len=81`,
   `vocab_size=10`. Replace `make_batch` with a Sudoku generator/loader.
2. **Mazes / ARC-AGI** — same shape of change: fixed-size input grid → output grid.

Only `make_batch`, `seq_len`, and `vocab_size` need to change — the model and the
recursion loop stay exactly as they are.

## Reference

Jolicoeur-Martineau, *"Less is More: Recursive Reasoning with Tiny Networks"*
(TRM, 2025), which simplifies Wang et al.'s *Hierarchical Reasoning Model* (HRM).
