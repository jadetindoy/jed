"""
tests/test_speculative.py
-------------------------
Correctness tests for DSpark-style speculative decoding
(inference/speculative.py) against the baseline JedAI.generate loop.

The core guarantee of speculative decoding is that it changes SPEED, never
OUTPUT: greedy output must match token-for-token, and sampled output must
match draw-for-draw under the same seed (both paths consume exactly one
multinomial draw per emitted token from identical distributions).

Run:  python -m tests.test_speculative
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model.config import ModelConfig
from model.model import JedAI
from inference.speculative import NGramDrafter, speculative_generate


class OracleDrafter:
    """Drafts the baseline's own future tokens — models a perfect drafter."""

    def __init__(self, full_ids: list[int]) -> None:
        self.full = full_ids

    def __call__(self, ids: list[int], max_tokens: int) -> list[int]:
        return self.full[len(ids) : len(ids) + max_tokens]


def main() -> None:
    torch.manual_seed(1234)
    cfg = ModelConfig(
        vocab_size=101, d_model=64, n_heads=4, n_layers=2, max_seq_len=64,
        eos_token_id=3,
    )
    model = JedAI(cfg)
    model.eval()

    # Prompt with internal repeats so the n-gram drafter has something to find
    prompt = torch.tensor(
        [[5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 5, 6, 7]], dtype=torch.long
    )
    gen = dict(max_new_tokens=40, repetition_penalty=1.3, min_new_tokens=5)

    # ── 1. Greedy parity: speculative must equal baseline token-for-token ──
    base = model.generate(prompt.clone(), temperature=0.0, **gen)
    spec, stats = speculative_generate(
        model, prompt.clone(), temperature=0.0, return_stats=True, **gen
    )
    assert torch.equal(base, spec), (
        f"GREEDY MISMATCH\nbase: {base[0].tolist()}\nspec: {spec[0].tolist()}"
    )
    n_tokens = base.size(1) - prompt.size(1)
    print(f"1. greedy parity OK  ({n_tokens} tokens, "
          f"{stats['forward_passes']} forward passes, "
          f"{stats['accepted']}/{stats['drafted']} drafts accepted)")

    # ── 2. Oracle drafter: perfect drafts -> ~N/9 passes, same output ──────
    spec2, stats2 = speculative_generate(
        model, prompt.clone(), temperature=0.0,
        drafter=OracleDrafter(base[0].tolist()),
        max_draft_tokens=8, return_stats=True, **gen,
    )
    assert torch.equal(base, spec2), "ORACLE MISMATCH"
    ideal = -(-n_tokens // 9)  # ceil(n / (max_draft_tokens + 1))
    assert stats2["forward_passes"] <= ideal + 1
    print(f"2. oracle drafter OK ({n_tokens} tokens in "
          f"{stats2['forward_passes']} forward passes vs {n_tokens} baseline)")

    # ── 3. Sampled parity: same seed -> same draws -> identical output ─────
    samp = dict(temperature=0.9, top_k=50, top_p=0.95)
    torch.manual_seed(7)
    base_s = model.generate(prompt.clone(), **samp, **gen)
    torch.manual_seed(7)
    spec_s = speculative_generate(model, prompt.clone(), **samp, **gen)
    assert torch.equal(base_s, spec_s), (
        f"SAMPLED MISMATCH\nbase: {base_s[0].tolist()}\nspec: {spec_s[0].tolist()}"
    )
    print(f"3. sampled parity OK ({base_s.size(1) - prompt.size(1)} tokens, "
          f"seed-identical)")

    # ── 4. EOS never emitted before min_new_tokens ──────────────────────────
    for seed in range(5):
        torch.manual_seed(seed)
        out = speculative_generate(
            model, prompt.clone(), temperature=1.5,
            max_new_tokens=20, min_new_tokens=8,
        )
        new = out[0, prompt.size(1):].tolist()
        early = [i for i, t in enumerate(new) if t == cfg.eos_token_id and i < 8]
        assert not early, f"EOS before min_new_tokens at seed {seed}: {new}"
    print("4. min_new_tokens EOS blocking OK")

    print("\nALL PASSED")


if __name__ == "__main__":
    main()
