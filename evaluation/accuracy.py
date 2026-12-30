"""
evaluation/accuracy.py
-----------------------
Token-level accuracy evaluation.

Measures what fraction of next-token predictions match the ground truth.

Usage:
    python -m evaluation.accuracy \
        --checkpoint checkpoints/ckpt_0010000.pt \
        --data_dir data/cleaned \
        --tokenizer tokenizer/tokenizer.json
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path to allow running evaluation/accuracy.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tokenizers import Tokenizer as HFTokenizer
from tqdm import tqdm

log = logging.getLogger(__name__)


@torch.inference_mode()
def compute_accuracy(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    device: torch.device,
    max_seq_len: int = None,
    ignore_index: int | None = None,
    stride: int = 512,
) -> tuple[float, int]:
    if max_seq_len is None:
        max_seq_len = getattr(getattr(model, "config", None), "max_seq_len", 2048)
    if ignore_index is None:
        ignore_index = getattr(getattr(model, "config", None), "pad_token_id", 0)

    seq_len = token_ids.size(1)
    if seq_len < 2:
        return 0.0, 0
    stride = max(1, min(stride, max(1, max_seq_len - 1)))

    model.eval()
    total_correct = 0
    total_tokens = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_seq_len, seq_len)
        target_len = end - max(begin, prev_end)
        if target_len <= 0:
            continue

        chunk = token_ids[:, begin:end].to(device)
        if chunk.size(1) < 2:
            continue

        logits, _ = model(chunk)
        preds = logits[:, :-1].argmax(dim=-1)
        labels = chunk[:, 1:]

        eff_len = min(target_len, labels.size(1))
        preds = preds[:, -eff_len:]
        labels = labels[:, -eff_len:]

        mask = labels != ignore_index
        total_correct += int(((preds == labels) & mask).sum().item())
        total_tokens += int(mask.sum().item())
        prev_end = end
        if end == seq_len:
            break

    return total_correct / max(total_tokens, 1), total_tokens


def evaluate_directory(
    model: torch.nn.Module,
    tokenizer: HFTokenizer,
    data_dir: Path,
    device: torch.device,
    max_docs: int = 100,
) -> dict:
    files = sorted(data_dir.rglob("*.txt"))[:max_docs]
    if not files:
        log.warning("No .txt files found.")
        return {}

    total_correct_tokens = 0
    total_tokens = 0
    n_docs_eval = 0

    for path in tqdm(files, desc="Accuracy"):
        text = path.read_text(encoding="utf-8", errors="replace")
        enc  = tokenizer.encode(text)
        if len(enc.ids) < 2:
            continue
        ids = torch.tensor([enc.ids], dtype=torch.long)
        acc, n = compute_accuracy(model, ids, device)
        total_correct_tokens += round(acc * n)
        total_tokens += n
        n_docs_eval += 1

    if total_tokens == 0:
        return {}

    return {
        "n_docs":         n_docs_eval,
        "total_tokens":   total_tokens,
        "token_accuracy": total_correct_tokens / total_tokens,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate JedAI token accuracy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--max_docs", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    from inference.generate import Generator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = Generator(args.checkpoint, args.tokenizer, device=str(device))
    results = evaluate_directory(gen.model, gen.tokenizer, args.data_dir, device, max_docs=args.max_docs)
    print("\n=== Accuracy Results ===")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
