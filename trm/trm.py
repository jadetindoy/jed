"""
trm/trm.py
==========
A tiny, self-contained *learning* implementation of the recursive reasoning
model from the diagram (TRM / HRM style). This is a SIDE PROJECT to understand
the mechanism — it is completely separate from the JedAI chatbot in model/.

How the diagram maps to this code
---------------------------------
Diagram box                                  ->  Code
    Input (x) [Question]                     ->  x  = embed(input_ids)   (fixed)
    Prediction (y) [Answer]                  ->  y  (refined each step)
    Latent (z) [Reasoning]                   ->  z  (the scratchpad)
    (x) (+) (y) (+) (z)  -> 4x block         ->  self._net(x + y + z)
    Step 1..n: update z given x, y, z        ->  inner loop over `n_reason`
    Step n+1 : update y given y, z           ->  single y-update
    Applied N_sup = 16 times                 ->  outer loop over `n_sup`
    Reverse Embedding -> Cross-entropy loss  ->  self.head(norm(y)) + F.cross_entropy

Key TRM trick — "deep supervision":
    After EACH of the N_sup steps we decode y, compute a loss, then DETACH
    y and z before the next step. Gradients only flow *within* one step, not
    through all 16. That is what makes training a deeply-recursive net stable
    and cheap (the "1-step gradient" approximation).

The toy task is SORTING a short sequence of digits: input is scrambled, target
is the sorted version. It needs the model to look at the whole sequence at once
(hence bidirectional attention), and it generates infinitely for free so you can
watch it learn in about a minute on CPU. Once you understand the loop, swap in a
real reasoning dataset (Sudoku / mazes / ARC) — see README.md.

Run:
    python -m trm.trm                    # train the toy sorter + show demos
    python -m trm.trm --n_sup 1          # ablate deep supervision (1 step only)
    python -m trm.trm --n_reason 6       # more inner reasoning steps
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse the chatbot's RMSNorm brick (works fine here — normalization is
# direction-agnostic). The two invocation styles both resolve the import:
#   python -m trm.trm        (run from repo root)
#   python trm/trm.py        (run as a script)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.rmsnorm import RMSNorm  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks (bidirectional — every position sees every other position).
# This is the ONE difference from the chatbot: no causal mask.
# ─────────────────────────────────────────────────────────────────────────────
class BidirAttention(nn.Module):
    """Multi-head self-attention WITHOUT a causal mask (is_causal=False)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (B, L, D) -> (B, heads, L, head_dim)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)  # <-- bidirectional
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(out)


class SwiGLU(nn.Module):
    """Same SwiGLU FFN idea as model/feedforward.py, inlined to stay standalone."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """One pre-norm transformer block — this is the '4x' box in the diagram.

    In TRM the SAME small stack of these is reused for every reasoning step,
    which is why the whole model can be tiny.
    """

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BidirAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * ffn_mult))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# The recursive reasoning model itself.
# ─────────────────────────────────────────────────────────────────────────────
class TinyRecursionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_mult: float = 4.0,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))  # learned positions
        # ONE small block-stack, reused for BOTH the z-updates and the y-update.
        self.net = nn.ModuleList([Block(d_model, n_heads, ffn_mult) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)  # "Reverse Embedding"
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _apply_net(self, h: torch.Tensor) -> torch.Tensor:
        for block in self.net:
            h = block(h)
        return h

    def _reason_step(self, x, y, z, n_reason):
        """One supervision step = n inner z-updates, then one y-update.

        Matches the diagram exactly:
            Step 1..n : update z given (x, y, z)
            Step n+1  : update y given (y, z)
        """
        for _ in range(n_reason):
            z = self._apply_net(x + y + z)   # improve the reasoning/latent z
        y = self._apply_net(y + z)           # improve the prediction y
        return y, z

    def forward(self, input_ids, target=None, n_reason=3, n_sup=4):
        """
        input_ids: (B, L) scrambled sequence
        target:    (B, L) sorted sequence (or None at inference)
        Returns (logits_from_last_step, mean_loss_or_None).
        """
        if n_sup < 1:
            raise ValueError(f"n_sup must be >= 1, got {n_sup}")
        L = input_ids.size(1)
        if L > self.pos.size(1):
            raise ValueError(
                f"Input length {L} exceeds max seq_len {self.pos.size(1)}"
            )
        x = self.embed(input_ids) + self.pos[:, :L, :]  # Input (x) [Question] — stays fixed
        y = torch.zeros_like(x)                   # Prediction (y) starts empty
        z = torch.zeros_like(x)                   # Latent (z) starts empty

        total_loss = None
        logits = None
        for _ in range(n_sup):                    # "Applied N_sup times"
            y, z = self._reason_step(x, y, z, n_reason)
            logits = self.head(self.norm(y))      # Reverse Embedding -> logits
            if target is not None:
                step_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), target.reshape(-1)
                )
                total_loss = step_loss if total_loss is None else total_loss + step_loss
            # DEEP SUPERVISION: cut the gradient between supervision steps.
            y, z = y.detach(), z.detach()

        loss = None if total_loss is None else total_loss / n_sup
        return logits, loss

    @torch.inference_mode()
    def solve(self, input_ids, n_reason=3, n_sup=4):
        logits, _ = self.forward(input_ids, target=None, n_reason=n_reason, n_sup=n_sup)
        return logits.argmax(dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Toy task: sort a sequence of digits. Generated on the fly — no downloads.
# ─────────────────────────────────────────────────────────────────────────────
def make_batch(batch_size: int, seq_len: int, vocab_size: int, device):
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y, _ = torch.sort(x, dim=-1)
    return x, y


def main() -> None:
    p = argparse.ArgumentParser(description="Tiny recursive reasoning model (learning demo).")
    p.add_argument("--seq_len", type=int, default=16)
    p.add_argument("--vocab_size", type=int, default=10)   # digits 0-9
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_reason", type=int, default=3, help="inner z-updates per step (the 'n')")
    p.add_argument("--n_sup", type=int, default=4, help="supervision steps (the 'N_sup=16')")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    model = TinyRecursionModel(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  params={n_params/1e3:.1f}K  "
          f"n_reason={args.n_reason}  n_sup={args.n_sup}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        x, y = make_batch(args.batch_size, args.seq_len, args.vocab_size, device)
        _, loss = model(x, target=y, n_reason=args.n_reason, n_sup=args.n_sup)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            model.eval()
            xe, ye = make_batch(512, args.seq_len, args.vocab_size, device)
            pred = model.solve(xe, n_reason=args.n_reason, n_sup=args.n_sup)
            model.train()
            token_acc = (pred == ye).float().mean().item()
            exact = (pred == ye).all(dim=-1).float().mean().item()
            print(f"step {step:4d}  loss {loss.item():.4f}  "
                  f"token_acc {token_acc:5.1%}  fully_sorted {exact:5.1%}")

    # Show a few worked examples.
    print("\nExamples (input -> model output, want = sorted):")
    model.eval()
    xe, ye = make_batch(3, args.seq_len, args.vocab_size, device)
    pred = model.solve(xe, n_reason=args.n_reason, n_sup=args.n_sup)
    for i in range(3):
        print(f"  in  {xe[i].tolist()}")
        print(f"  out {pred[i].tolist()}")
        print(f"  want{ye[i].tolist()}\n")


if __name__ == "__main__":
    main()
