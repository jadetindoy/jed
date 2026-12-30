"""
inference/speculative.py
------------------------
DSpark-style speculative decoding cycle for JedAI.

The decode cycle follows Figure 1 of the DSpark paper:

  1. Anchor: the target model's latest token (the first round is a plain
     autoregressive step — that IS the anchor step, no special casing).
  2. Draft:  a cheap drafter proposes up to `max_draft_tokens` future tokens
     from the anchor. A keep/drop cap stands in for the paper's
     hardware-aware prefix scheduler.
  3. Verify: ONE target forward pass scores every draft position at once.
     Drafts are accepted left-to-right while they match what the target
     would have sampled; the first mismatch is replaced by the target's own
     token (the G -> G* step in the figure), which anchors the next round.

The drafter here is training-free n-gram prompt lookup (the paper's Parallel
Block + Sequential Block is a *trained* module; the `drafter` argument is a
plain callable so a learned drafter can slot in without touching this loop).

Acceptance samples the target's token at each drafted position and keeps the
draft only on an exact match, so every emitted token is drawn from the
target's own conditional distribution: with temperature=0 the output is
token-identical to JedAI.generate, and with sampling it is distribution-
preserving. The speedup is purely in forward-pass count — up to
`max_draft_tokens + 1` tokens per pass instead of 1 — and with `use_cache=True`
the verify pass reuses the KV cache and rolls it back on rejection.
"""

from typing import Callable, Optional

import torch

from model.attention import KVCache

Drafter = Callable[[list[int], int], list[int]]


class NGramDrafter:
    """
    Prompt-lookup drafter: if the sequence's recent suffix appeared earlier
    in the context, propose the tokens that followed it last time.

    Free to run and surprisingly effective for chat (names, phrases, and
    code identifiers repeat constantly); useless on text with no repeats,
    in which case the loop gracefully degrades to normal decoding.
    """

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1) -> None:
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram

    def __call__(self, ids: list[int], max_tokens: int) -> list[int]:
        if max_tokens <= 0:
            return []
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if len(ids) <= n:
                continue
            pattern = ids[-n:]
            # Most recent earlier occurrence wins (local context > old context)
            for start in range(len(ids) - n - 1, -1, -1):
                if ids[start : start + n] == pattern:
                    continuation = ids[start + n : start + n + max_tokens]
                    if continuation:
                        return continuation
        return []


@torch.inference_mode()
def speculative_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    min_new_tokens: int = 0,
    eos_token_id: Optional[int] = None,
    drafter: Optional[Drafter] = None,
    max_draft_tokens: int = 8,
    return_stats: bool = False,
    use_cache: bool = True,
):
    """
    Drop-in alternative to JedAI.generate with the same sampling semantics.

    Args:
        model:            JedAI instance.
        input_ids:        (1, prompt_len) tokenized prompt.
        drafter:          callable(ids, max_tokens) -> proposed token list.
                          Defaults to NGramDrafter().
        max_draft_tokens: keep/drop budget per round (the scheduler cap).
        return_stats:     also return {"forward_passes", "drafted", "accepted"}.
        use_cache:        reuse KV cache with rollback on rejected drafts.
        (remaining args match JedAI.generate)

    Returns:
        (1, prompt_len + n_generated) token IDs, or (ids, stats) if
        return_stats is True.
    """
    from inference.sampling import sample_logits  # local import to avoid circular

    if input_ids.ndim != 2 or input_ids.size(1) < 1:
        raise ValueError(
            f"input_ids must have shape (batch, seq_len >= 1), got {tuple(input_ids.shape)}"
        )

    eos = eos_token_id if eos_token_id is not None else model.config.eos_token_id
    if drafter is None:
        drafter = NGramDrafter()

    device = input_ids.device
    max_seq = model.config.max_seq_len
    n_new = 0
    stats = {"forward_passes": 0, "drafted": 0, "accepted": 0}
    done = False
    cache: Optional[KVCache] = KVCache(model.config.n_layers) if use_cache else None

    was_training = model.training
    model.eval()
    try:
        while n_new < max_new_tokens and not done:
            L = input_ids.size(1)
            # ── Step 2: draft + keep/drop cap ─────────────────────────────────
            # Reserve one slot: the verify pass always yields >= 1 real token,
            # so never draft past the remaining budget or context window.
            room = max(0, max_seq - L)
            budget = min(max_draft_tokens, max_new_tokens - n_new - 1, room)
            drafts = list(drafter(input_ids[0].tolist(), budget))[:budget] if budget > 0 else []
            stats["drafted"] += len(drafts)

            if drafts:
                draft_t = torch.tensor([drafts], dtype=torch.long, device=device)
                cand = torch.cat([input_ids, draft_t], dim=1)
            else:
                cand = input_ids  # no drafts -> this round is a plain anchor step

            # ── Step 3: single verify pass over anchor + drafts ──────────────
            if cache is not None and cand.size(1) <= max_seq:
                feed = cand[:, cache.seq_len:]
                logits, _ = model.forward(feed, kv_cache=cache)
            else:
                # Uncached or window slid past max_seq_len: recompute cropped window
                cache = None
                ctx = cand[:, -max_seq:]
                logits, _ = model.forward(ctx)
            stats["forward_passes"] += 1

            # The last len(drafts)+1 positions predict: draft[0..], then one
            # bonus token past the final draft (all-accepted case).
            n_check = len(drafts) + 1
            new_tokens: list[int] = []
            n_accepted = 0

            for j in range(n_check):
                pos_logits = logits[:, logits.size(1) - n_check + j, :].clone()
                if eos is not None and (n_new + j) < min_new_tokens:
                    pos_logits[:, eos] = float("-inf")

                target_tok = sample_logits(
                    pos_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    prev_ids=cand[:, : L + j],
                ).item()

                if j < len(drafts) and target_tok == drafts[j]:
                    stats["accepted"] += 1
                    n_accepted += 1
                new_tokens.append(target_tok)
                if target_tok == eos:
                    done = True
                    break
                if j < len(drafts) and target_tok != drafts[j]:
                    break  # rejection: target's token replaces the draft (G -> G*)

            # Keep KV cache aligned to new_L - 1 so the next round always feeds
            # at least the newly sampled anchor token.
            if cache is not None:
                cache.truncate(L + n_accepted)

            input_ids = torch.cat(
                [input_ids, torch.tensor([new_tokens], dtype=torch.long, device=device)],
                dim=1,
            )
            n_new += len(new_tokens)
    finally:
        model.train(was_training)

    return (input_ids, stats) if return_stats else input_ids
