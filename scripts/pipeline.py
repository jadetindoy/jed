"""
scripts/pipeline.py
--------------------
One-stop CLI for the jed-ai pipeline: clean -> tokenizer -> tokenize -> pretrain
-> finetune -> chat.

Each subcommand just shells out to the existing stage script (the same
`python -m ...` commands documented in each file's own docstring), so behavior
stays identical to running that stage directly. This file only adds:
  - sensible default paths so a plain `python scripts/pipeline.py <stage>` works
  - auto-detection of the "latest checkpoint" for finetune/chat when none is given
  - an `all` command that runs every stage back-to-back

Usage:
    python scripts/pipeline.py clean
    python scripts/pipeline.py tokenizer --vocab_size 16000
    python scripts/pipeline.py tokenize
    python scripts/pipeline.py pretrain --config configs/50m_gtx1650.yaml
    python scripts/pipeline.py finetune --data data/dialogue/conversations.txt
    python scripts/pipeline.py chat --checkpoint checkpoints/chat_v2/ckpt_chat.pt --chat
    python scripts/pipeline.py all --config configs/50m_gtx1650.yaml

Any flag not recognized by a subcommand is passed straight through to the
underlying stage script, e.g.:
    python scripts/pipeline.py pretrain --config configs/50m.yaml --no_resume
    python scripts/pipeline.py chat --checkpoint checkpoints/chat/ckpt_chat.pt --chat --temperature 0.7
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def find_latest_checkpoint(search_dir: str = "checkpoints", exclude: tuple[str, ...] = ()) -> str | None:
    """Newest ckpt_*.pt under search_dir, skipping any path with an excluded folder name."""
    ckpts = [
        p for p in (ROOT / search_dir).rglob("ckpt_*.pt")
        if not any(ex in p.parts for ex in exclude)
    ]
    if not ckpts:
        return None
    return str(max(ckpts, key=lambda p: p.stat().st_mtime).relative_to(ROOT))


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def stage_clean(input_dir: str, output_dir: str, extra: list[str]) -> None:
    run([sys.executable, "-m", "data.clean",
         "--input_dir", input_dir, "--output_dir", output_dir, *extra])


def stage_tokenizer(input_dir: str, output_dir: str, vocab_size: int, extra: list[str]) -> None:
    run([sys.executable, "-m", "tokenizer.train",
         "--input_dir", input_dir, "--output_dir", output_dir,
         "--vocab_size", str(vocab_size), *extra])


def stage_tokenize(input_dir: str, output_dir: str, tokenizer_path: str, val_ratio: float,
                    extra: list[str]) -> None:
    run([sys.executable, "-m", "data.tokenize_dataset",
         "--input_dir", input_dir, "--output_dir", output_dir,
         "--tokenizer", tokenizer_path, "--val_ratio", str(val_ratio), *extra])


def stage_pretrain(config: str, extra: list[str]) -> None:
    run([sys.executable, "-m", "training.trainer", "--config", config, *extra])


def stage_finetune(base_checkpoint: str | None, data: str, output_dir: str, epochs: int,
                    extra: list[str]) -> str:
    base = base_checkpoint or find_latest_checkpoint(exclude=("chat", "chat_v2"))
    if base is None:
        sys.exit(
            "No base checkpoint found under checkpoints/. Run `pretrain` first, "
            "or pass --base_checkpoint explicitly."
        )
    run([sys.executable, "-m", "training.finetune_chat",
         "--base_checkpoint", base, "--data", data,
         "--output_dir", output_dir, "--epochs", str(epochs), *extra])
    return base


def stage_chat(checkpoint: str | None, use_chat_format: bool, extra: list[str]) -> None:
    checkpoint = checkpoint or find_latest_checkpoint()
    cmd = [sys.executable, "chat.py"]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if use_chat_format:
        cmd += ["--chat"]
    cmd += extra
    run(cmd)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="jed-ai pipeline runner")
    sub = p.add_subparsers(dest="stage", required=True)

    c = sub.add_parser("clean", help="Clean data/raw -> data/cleaned")
    c.add_argument("--input_dir", default="data/raw")
    c.add_argument("--output_dir", default="data/cleaned")

    t = sub.add_parser("tokenizer", help="Train a BPE tokenizer on data/cleaned")
    t.add_argument("--input_dir", default="data/cleaned")
    t.add_argument("--output_dir", default="tokenizer")
    t.add_argument("--vocab_size", type=int, default=16000)

    k = sub.add_parser("tokenize", help="Tokenize data/cleaned -> data/tokenized/*.bin")
    k.add_argument("--input_dir", default="data/cleaned")
    k.add_argument("--output_dir", default="data/tokenized")
    k.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    k.add_argument("--val_ratio", type=float, default=0.1)

    pt = sub.add_parser("pretrain", help="Pretrain (or resume) the base model")
    pt.add_argument("--config", default="configs/50m_gtx1650.yaml")

    ft = sub.add_parser("finetune", help="Fine-tune a base checkpoint on chat data")
    ft.add_argument("--base_checkpoint", default=None,
                     help="Defaults to the newest checkpoint under checkpoints/ (base runs only)")
    ft.add_argument("--data", default="data/dialogue/conversations.txt")
    ft.add_argument("--output_dir", default="checkpoints/chat")
    ft.add_argument("--epochs", type=int, default=3)

    ch = sub.add_parser("chat", help="Talk to a checkpoint")
    ch.add_argument("--checkpoint", default=None, help="Defaults to the newest checkpoint under checkpoints/")
    ch.add_argument("--chat", dest="use_chat_format", action="store_true",
                     help="Use chat template (for models fine-tuned with `finetune`)")

    a = sub.add_parser("all", help="clean -> tokenizer (if missing) -> tokenize -> pretrain -> finetune")
    a.add_argument("--raw_dir", default="data/raw")
    a.add_argument("--cleaned_dir", default="data/cleaned")
    a.add_argument("--tokenizer_dir", default="tokenizer")
    a.add_argument("--tokenized_dir", default="data/tokenized")
    a.add_argument("--vocab_size", type=int, default=16000)
    a.add_argument("--config", default="configs/50m_gtx1650.yaml")
    a.add_argument("--data", default="data/dialogue/conversations.txt")
    a.add_argument("--finetune_dir", default="checkpoints/chat")
    a.add_argument("--epochs", type=int, default=3)
    a.add_argument("--retrain_tokenizer", action="store_true",
                    help="Retrain the tokenizer even if tokenizer/tokenizer.json already exists")

    return p


def main() -> None:
    args, extra = build_parser().parse_known_args()

    if args.stage == "clean":
        stage_clean(args.input_dir, args.output_dir, extra)
    elif args.stage == "tokenizer":
        stage_tokenizer(args.input_dir, args.output_dir, args.vocab_size, extra)
    elif args.stage == "tokenize":
        stage_tokenize(args.input_dir, args.output_dir, args.tokenizer, args.val_ratio, extra)
    elif args.stage == "pretrain":
        stage_pretrain(args.config, extra)
    elif args.stage == "finetune":
        stage_finetune(args.base_checkpoint, args.data, args.output_dir, args.epochs, extra)
    elif args.stage == "chat":
        stage_chat(args.checkpoint, args.use_chat_format, extra)
    elif args.stage == "all":
        stage_clean(args.raw_dir, args.cleaned_dir, [])
        tokenizer_path = Path(args.tokenizer_dir) / "tokenizer.json"
        if args.retrain_tokenizer or not (ROOT / tokenizer_path).exists():
            stage_tokenizer(args.cleaned_dir, args.tokenizer_dir, args.vocab_size, [])
        stage_tokenize(args.cleaned_dir, args.tokenized_dir, str(tokenizer_path), 0.1, [])
        stage_pretrain(args.config, [])
        stage_finetune(None, args.data, args.finetune_dir, args.epochs, [])
        print(f"\nDone. Try it: python chat.py --checkpoint {args.finetune_dir}/ckpt_chat.pt --chat")


if __name__ == "__main__":
    main()
