"""
model/model.py
--------------
Top-level JedAI language model.

Architecture:
    Input IDs → TokenEmbedding → N × TransformerBlock → RMSNorm → Linear (LM head)

The LM head may share weights with the embedding table (weight tying) to
reduce parameter count and often improve perplexity.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import KVCache
from model.config import ModelConfig
from model.embeddings import TokenEmbedding
from model.rmsnorm import RMSNorm
from model.transformer import Transformer


class JedAI(nn.Module):
    """
    Decoder-only causal language model.

    Usage:
        config = ModelConfig(d_model=512, n_heads=8, n_layers=6)
        model  = JedAI(config)
        logits = model(input_ids)           # (B, T, vocab_size)
        tokens = model.generate(input_ids)  # greedy / sampled output
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.embedding   = TokenEmbedding(config)
        self.transformer = Transformer(config)
        self.norm        = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head     = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Initialize weights BEFORE tying so padding_idx stays zeroed and
        # tied weights are only initialized once.
        self.apply(self._init_weights)

        # Depth-scaled init for residual output projections (GPT-2 / LLaMA)
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for layer in self.transformer.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=residual_std)

        # Weight tying
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: (batch, seq_len) — token IDs (only the NEW ones when kv_cache
                       already holds a prefix)
            labels:    (batch, seq_len) — shifted targets for LM loss (optional)
            kv_cache:  optional KVCache, extended in place (inference only)

        Returns:
            logits: (batch, seq_len, vocab_size)
            loss:   scalar cross-entropy loss (only if labels provided)
        """
        B, T = input_ids.shape
        start_pos = kv_cache.seq_len if kv_cache is not None else 0
        assert start_pos + T <= self.config.max_seq_len, (
            f"Sequence length {start_pos + T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        x = self.embedding(input_ids)    # (B, T, d_model)
        x = self.transformer(x, kv_cache, start_pos)  # (B, T, d_model)
        x = self.norm(x)                  # (B, T, d_model)
        logits = self.lm_head(x)          # (B, T, vocab_size)

        loss = None
        if labels is not None:
            if T < 2:
                raise ValueError(
                    "Sequence length must be >= 2 to compute causal LM loss."
                )
            # Standard causal LM loss: shift left by 1
            shift_logits = logits[:, :-1].reshape(-1, self.config.vocab_size)
            shift_labels = labels[:, 1:].reshape(-1)
            if not shift_labels.ne(self.config.pad_token_id).any():
                # All targets masked — return differentiable zero instead of NaN
                loss = logits.sum() * 0.0
            else:
                loss = F.cross_entropy(
                    shift_logits,
                    shift_labels,
                    ignore_index=self.config.pad_token_id,
                )

        return logits, loss

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        min_new_tokens: int = 0,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Auto-regressive token generation.

        Args:
            input_ids:      (batch, prompt_len) — tokenized prompt
            max_new_tokens: maximum tokens to generate
            temperature:    softmax temperature (1.0 = no change)
            top_k:          keep only top-k logits (0 = disabled)
            top_p:          nucleus sampling threshold (1.0 = disabled)
            repetition_penalty: > 1.0 discourages repeats (1.0 = off)
            min_new_tokens: don't allow EOS before this many tokens (enforces a
                            minimum reply length so answers aren't cut short)
            eos_token_id:   stop generation when this token is produced
            use_cache:      reuse keys/values of earlier tokens (same output,
                            far fewer FLOPs); False = recompute the full context

        Returns:
            (batch, prompt_len + n_generated) token IDs
        """
        from inference.sampling import sample_logits  # local import to avoid circular

        if input_ids.ndim != 2 or input_ids.size(1) < 1:
            raise ValueError(
                f"input_ids must have shape (batch, seq_len >= 1), got {tuple(input_ids.shape)}"
            )

        eos = eos_token_id if eos_token_id is not None else self.config.eos_token_id
        B = input_ids.size(0)
        max_len = self.config.max_seq_len
        cache: Optional[KVCache] = None
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        was_training = self.training
        self.eval()
        try:
            for step in range(max_new_tokens):
                if not use_cache or input_ids.size(1) >= max_len:
                    # Uncached, or context window full: RoPE positions are absolute,
                    # so the cropped window is re-encoded from position 0.
                    cache = None
                    logits, _ = self.forward(input_ids[:, -max_len:])
                elif cache is None:
                    cache = KVCache(self.config.n_layers)
                    logits, _ = self.forward(input_ids[:, -max_len:], kv_cache=cache)
                else:
                    logits, _ = self.forward(input_ids[:, -1:], kv_cache=cache)
                next_logits = logits[:, -1, :].clone()  # (B, vocab_size)

                # Block EOS until we've produced at least min_new_tokens so short,
                # canned one-liners get extended into a fuller reply.
                if eos is not None and step < min_new_tokens:
                    next_logits[:, eos] = float("-inf")

                next_token = sample_logits(
                    next_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    prev_ids=input_ids,
                )
                if eos is not None:
                    next_token = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_token, eos),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(-1) == eos)

                input_ids = torch.cat([input_ids, next_token], dim=1)

                if eos is not None and finished.all():
                    break
        finally:
            self.train(was_training)

        return input_ids

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def num_parameters(self, non_embedding: bool = True) -> int:
        """Count trainable parameters (optionally excluding embeddings)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding and self.embedding.embedding.weight.requires_grad:
            total -= self.embedding.embedding.weight.numel()
        return total

    def __repr__(self) -> str:
        params_m = self.num_parameters() / 1e6
        return (
            f"JedAI(\n"
            f"  d_model={self.config.d_model}, "
            f"n_heads={self.config.n_heads}, "
            f"n_layers={self.config.n_layers}\n"
            f"  params={params_m:.1f}M (non-embedding)\n"
            f")"
        )
