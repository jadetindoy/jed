"""
tests/test_kv_cache.py
----------------------
Correctness tests for the KV cache (model/attention.py::KVCache) against the
uncached full-context path.

The guarantee is the same as speculative decoding's: caching changes SPEED,
never OUTPUT. Logits must match the full forward pass, greedy output must be
token-identical, and sampled output must be draw-identical under one seed —
including when generation runs past max_seq_len and the window slides.

Run:  python -m tests.test_kv_cache
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model.attention import KVCache
from model.config import ModelConfig
from model.model import JedAI


def make_model(n_kv_heads: int) -> JedAI:
    torch.manual_seed(1234)
    cfg = ModelConfig(
        vocab_size=101, d_model=64, n_heads=4, n_kv_heads=n_kv_heads,
        n_layers=2, max_seq_len=32, eos_token_id=3,
    )
    return JedAI(cfg).eval()


@torch.inference_mode()
def main() -> None:
    for n_kv_heads in (4, 2):  # plain MHA, then GQA
        model = make_model(n_kv_heads)
        tag = "MHA" if n_kv_heads == 4 else "GQA"
        ids = torch.randint(4, 101, (1, 20))

        # 1. Logits: prefill 12, then a 5-token chunk (masked path), then
        #    single tokens — must equal one full forward over all 20.
        full, _ = model(ids)
        cache = KVCache(model.config.n_layers)
        parts = [model(ids[:, :12], kv_cache=cache)[0],
                 model(ids[:, 12:17], kv_cache=cache)[0]]
        parts += [model(ids[:, t:t + 1], kv_cache=cache)[0] for t in range(17, 20)]
        diff = (torch.cat(parts, dim=1) - full).abs().max().item()
        assert diff < 1e-4, f"{tag}: cached logits drift {diff}"
        print(f"1. [{tag}] logits parity OK (max diff {diff:.2e})")

        prompt = ids[:, :8]
        kw = dict(max_new_tokens=40, min_new_tokens=40)  # 8 + 40 > max_seq_len 32

        # 2. Greedy, running past max_seq_len so the window slides.
        a = model.generate(prompt, temperature=0.0, use_cache=True, **kw)
        b = model.generate(prompt, temperature=0.0, use_cache=False, **kw)
        assert torch.equal(a, b), f"{tag}: greedy mismatch\n{a}\n{b}"
        print(f"2. [{tag}] greedy parity OK ({a.shape[1] - 8} tokens, window slid)")

        # 3. Sampled with the same seed.
        torch.manual_seed(7)
        a = model.generate(prompt, temperature=0.9, top_k=20, top_p=0.95,
                           repetition_penalty=1.3, use_cache=True, **kw)
        torch.manual_seed(7)
        b = model.generate(prompt, temperature=0.9, top_k=20, top_p=0.95,
                           repetition_penalty=1.3, use_cache=False, **kw)
        assert torch.equal(a, b), f"{tag}: sampled mismatch\n{a}\n{b}"
        print(f"3. [{tag}] sampled parity OK (seed-identical)")

    print("\nALL PASSED")


if __name__ == "__main__":
    main()
