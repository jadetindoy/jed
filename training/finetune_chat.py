"""
training/finetune_chat.py
-------------------------
Fine-tune a pretrained JedAI BASE model on conversational data so it learns
to *answer* (chat) instead of just continuing text.

This is the step that turns a "text continuer" into a "chatbot". It takes your
pretrained checkpoint, continues training it on user/assistant conversations
(from data/download_dialogue.py) at a low learning rate, and saves a new
chat-tuned checkpoint.

Usage:
    python -m training.finetune_chat \
        --base_checkpoint checkpoints/free/ckpt_0003000.pt \
        --data data/dialogue/conversations.txt data/dialogue_curated \
        --output_dir checkpoints/chat \
        --epochs 3
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer as HFTokenizer
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.config import ModelConfig
from model.model import JedAI
from tokenizer.chat_template import encode_for_training, iter_conversations
from training.checkpoint import save_checkpoint
from training.optimizer import build_optimizer
from training.scheduler import apply_lr, get_lr

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


class ChatDataset(Dataset):
    """
    One training example per conversation, with the loss MASKED to the
    assistant's tokens only.

    Why this matters: the old version concatenated everything and served blind
    fixed-size chunks, so the model spent capacity learning to predict the
    *user's* questions too (and chunks straddled conversation boundaries). A
    50M model can't afford that. Here, every position that isn't part of an
    assistant reply is set to `ignore_id` (the pad id, which the model's
    cross-entropy ignores), so gradients only teach it to *answer*.

    Format + masking live in tokenizer/chat_template.py (single source of truth),
    so training matches inference exactly. Reads .jsonl (preferred) or legacy
    flat .txt — see iter_conversations().
    """

    def __init__(
        self,
        data_paths: list[str],
        tokenizer: HFTokenizer,
        max_seq_len: int,
        ignore_id: int,
    ) -> None:
        self.examples: list[tuple[list[int], list[int]]] = []

        for data_path in data_paths:
            before = len(self.examples)
            for messages in iter_conversations(data_path):
                ids, labels = encode_for_training(messages, tokenizer, max_seq_len, ignore_id)
                # Shift-aware check: model loss ignores position 0
                if len(ids) < 2 or not any(lbl != ignore_id for lbl in labels[1:]):
                    continue  # too short, or truncation left no shifted assistant tokens
                self.examples.append((ids, labels))
            log.info(f"  {data_path}: {len(self.examples) - before:,} conversations")

        if not self.examples:
            raise ValueError(
                f"No usable conversations found in {data_paths}. Expected JSONL "
                '({"messages": [...]}) or legacy <|user|>/<|assistant|> blocks.'
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ids, labels = self.examples[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def make_collate(pad_id: int, ignore_id: int):
    """Right-pad a batch to its longest example (causal attention makes this safe)."""

    def collate(batch: list[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, labels = [], []
        for b in batch:
            ii, ll = b["input_ids"], b["labels"]
            pad = max_len - len(ii)
            input_ids.append(torch.cat([ii, torch.full((pad,), pad_id, dtype=torch.long)]))
            labels.append(torch.cat([ll, torch.full((pad,), ignore_id, dtype=torch.long)]))
        return {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels)}

    return collate


def load_base_model(checkpoint: str, device: torch.device) -> tuple[JedAI, ModelConfig]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg_dict = state.get("config", {})
    cfg = ModelConfig.from_dict(
        {k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__}
    )
    model = JedAI(cfg)
    model.load_state_dict(state["model_state_dict"])
    del state
    model.to(device)
    return model, cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune JedAI on conversations (chat tuning)")
    p.add_argument("--base_checkpoint", required=True, help="Pretrained base .pt checkpoint")
    p.add_argument("--data", nargs="+", default=["data/dialogue/conversations.txt"],
                   help="One or more conversation files/directories, e.g. "
                        "data/dialogue/conversations.txt data/dialogue_curated")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--output_dir", default="checkpoints/chat")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)  # low LR: don't wreck the base
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_frac", type=float, default=0.03,
                   help="Fraction of steps for linear LR warmup (then cosine decay to lr/10)")
    p.add_argument("--val_frac", type=float, default=0.02,
                   help="Held-out fraction of conversations for eval loss (0 = off)")
    p.add_argument("--save_every", type=int, default=300,
                   help="Save a checkpoint every N steps (crash insurance)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # 1. Load base model
    model, cfg = load_base_model(args.base_checkpoint, device)
    log.info(f"Loaded base model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

    # 2. Build the chat dataset (one masked example per conversation)
    tok = HFTokenizer.from_file(args.tokenizer)
    if tok.get_vocab_size() > cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab size ({tok.get_vocab_size()}) exceeds base model "
            f"vocab_size ({cfg.vocab_size})."
        )
    ds = ChatDataset(args.data, tok, max_seq_len=cfg.max_seq_len, ignore_id=cfg.pad_token_id)
    log.info(f"Loaded {len(ds):,} conversations (loss masked to assistant replies)")

    collate = make_collate(pad_id=cfg.pad_token_id, ignore_id=cfg.pad_token_id)
    n_val = min(int(len(ds) * args.val_frac), len(ds) - 1) if len(ds) > 1 and args.val_frac > 0 else 0
    val_loader = None
    if n_val > 0:
        ds, val_ds = random_split(ds, [len(ds) - n_val, n_val],
                                  generator=torch.Generator().manual_seed(0))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate)
        log.info(f"Held out {n_val:,} conversations for eval")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )

    # 3. Optimizer (low LR continued training)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=0.0)
    use_cuda = torch.cuda.is_available()
    device_type = "cuda" if use_cuda else "cpu"
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if use_cuda
        else torch.float32
    )
    use_scaler = use_cuda and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(device_type, enabled=use_scaler)

    # 4. Fine-tune
    model.train()
    step = 0
    total_steps = args.epochs * len(loader)
    warmup_steps = int(total_steps * args.warmup_frac)
    log.info(f"Fine-tuning for {args.epochs} epoch(s) = {total_steps} steps")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        total, n = 0.0, 0
        for vb in val_loader:
            with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=use_cuda):
                _, vloss = model(vb["input_ids"].to(device), labels=vb["labels"].to(device))
            total += vloss.item()
            n += 1
        model.train()
        return total / max(n, 1)

    pbar = tqdm(total=total_steps, desc="Chat fine-tune", unit="step", dynamic_ncols=True)
    for epoch in range(args.epochs):
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # Warmup then cosine decay: a flat LR from step 0 jolts the base model's
            # weights (Adam's first updates are the largest) and forgets pretraining.
            apply_lr(optimizer, get_lr(step, warmup_steps, total_steps, args.lr, args.lr / 10))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=use_cuda):
                _, loss = model(input_ids, labels=labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            loss_val = loss.item()
            ppl = math.exp(min(loss_val, 20))
            # Live progress bar: ticks every step so you can see it working
            pbar.update(1)
            pbar.set_postfix(epoch=f"{epoch+1}/{args.epochs}",
                             loss=f"{loss_val:.4f}", ppl=f"{ppl:.1f}")
            if args.save_every > 0 and step % args.save_every == 0:
                save_checkpoint(model=model, optimizer=optimizer, step=step,
                                config=cfg.to_dict(), output_dir=args.output_dir,
                                tag="chat", scaler=scaler)
        if val_loader is not None:
            val_loss = evaluate()
            log.info(f"epoch {epoch+1}: val_loss={val_loss:.4f} "
                     f"val_ppl={math.exp(min(val_loss, 20)):.1f}  "
                     "(stop adding epochs once this rises)")
    pbar.close()

    # 5. Save the chat-tuned model
    save_checkpoint(
        model=model, optimizer=optimizer, step=step,
        config=cfg.to_dict(), output_dir=args.output_dir, tag="chat",
    )
    log.info(f"Done. Chat model saved in {args.output_dir}/")
    log.info(f"Test it: python chat.py --checkpoint {args.output_dir}/ckpt_chat.pt --chat")


if __name__ == "__main__":
    main()
