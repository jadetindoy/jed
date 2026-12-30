"""
inference/sampling.py
---------------------
Sampling strategies for auto-regressive generation.

Supported modes (can be combined):
  - Temperature scaling
  - Top-k filtering
  - Top-p (nucleus) filtering
  - Greedy decoding (temperature=0)
"""

import torch
import torch.nn.functional as F


def apply_repetition_penalty(
    logits: torch.Tensor,
    prev_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """
    Penalize tokens that have already appeared (CTRL-style repetition penalty).

    For every token already in the running sequence, its logit is divided by
    `penalty` if positive, or multiplied by `penalty` if negative — both push
    the token's probability down, which is the single biggest cure for the
    "robotic looping" small models fall into.

    Args:
        logits:   (batch, vocab_size) raw logits for the next token.
        prev_ids: (batch, seq_len) token IDs generated/seen so far.
        penalty:  > 1.0 discourages repeats (1.3 is a good default); 1.0 = off.
    Returns:
        New logits tensor (the input is not modified in place).
    """
    if penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {penalty}")
    if penalty == 1.0 or prev_ids is None or prev_ids.numel() == 0:
        return logits
    logits = logits.clone()
    for b in range(logits.size(0)):
        ids = prev_ids[b].unique()
        score = logits[b, ids]
        logits[b, ids] = torch.where(score > 0, score / penalty, score * penalty)
    return logits


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Zero out all logits except the top-k.

    Args:
        logits: (batch, vocab_size) raw logits
        k:      number of top logits to keep (0 = keep all)
    Returns:
        Filtered logits (same shape).
    """
    if k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k=k, dim=-1)
    threshold = values[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Nucleus sampling: keep the smallest set of tokens whose cumulative
    probability mass ≥ p.

    Args:
        logits: (batch, vocab_size)
        p:      nucleus probability threshold (1.0 = no filtering)
    Returns:
        Filtered logits.
    """
    if p < 0.0:
        raise ValueError(f"top_p must be in [0, 1], got {p}")
    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(probs, dim=-1)

    # Remove tokens with cumulative prob above threshold, always keeping the top token
    sorted_to_remove = cumulative_probs - probs > p
    sorted_to_remove[:, 0] = False
    sorted_logits[sorted_to_remove] = float("-inf")

    # Scatter back to original ordering
    return logits.scatter(-1, sorted_indices, sorted_logits)


@torch.inference_mode()
def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    prev_ids: torch.Tensor = None,
) -> torch.Tensor:
    """
    Sample the next token from a logit distribution.

    Args:
        logits:      (batch, vocab_size) — raw (un-normalized) logits
        temperature: controls sharpness (< 1 = sharper, > 1 = flatter)
                     temperature=0 → greedy (argmax)
        top_k:       top-k filtering (0 = disabled)
        top_p:       nucleus filtering (1.0 = disabled)
        repetition_penalty: > 1.0 discourages repeating earlier tokens (1.0 = off)
        prev_ids:    (batch, seq_len) tokens seen so far, needed for the penalty

    Returns:
        (batch, 1) tensor of sampled token IDs.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")

    # Score in float32 for numerical stability under fp16/bf16 autocast
    logits = logits.float()

    # Repetition penalty applies before temperature so it shapes both the
    # greedy and the sampled paths.
    logits = apply_repetition_penalty(logits, prev_ids, repetition_penalty)

    if temperature == 0.0:
        # Greedy decoding
        return logits.argmax(dim=-1, keepdim=True)

    # Apply temperature
    logits = logits / temperature

    # Apply filters
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)

    # Sample from the resulting distribution
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
