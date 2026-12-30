"""
model/transformer.py
---------------------
Transformer block and full Transformer stack.

Each block follows the Pre-Norm architecture used in LLaMA / modern LLMs:

    x = x + Attention(RMSNorm(x))
    x = x + FFN(RMSNorm(x))

Pre-norm training is more stable than post-norm at large scale.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from model.attention import CausalSelfAttention, KVCache
from model.config import ModelConfig
from model.feedforward import SwiGLUFeedForward
from model.rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    """
    Single decoder-only Transformer block (Pre-LN style).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn  = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn   = SwiGLUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        # Attention sub-layer with residual
        x = x + self.attn(self.norm1(x), kv_cache, layer_idx, start_pos)
        # Feed-forward sub-layer with residual
        x = x + self.ffn(self.norm2(x))
        return x


class Transformer(nn.Module):
    """
    Stack of N TransformerBlocks.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.gradient_checkpointing: bool = False

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        use_ckpt = self.gradient_checkpointing and self.training and kv_cache is None
        for i, layer in enumerate(self.layers):
            if use_ckpt:
                x = checkpoint(layer, x, None, i, start_pos, use_reentrant=False)
            else:
                x = layer(x, kv_cache, i, start_pos)
        return x
