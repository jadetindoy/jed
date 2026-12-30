#!/usr/bin/env python3
"""
pipeline_runner.py
------------------
A unified orchestration script to clean data, train the tokenizer, pre-tokenize,
pretrain, fine-tune, and chat with a JedAI model.

Usage:
    # Run the full pipeline (Clean -> Train Tokenizer -> Tokenize Dataset -> Pretrain -> Fine-tune)
    python pipeline_runner.py --all --config configs/50m_t4.yaml --chat_data data/dialogue_curated/bisaya_greetings.jsonl

    # Run individual steps:
    python pipeline_runner.py --clean
    python pipeline_runner.py --train_tokenizer --vocab_size 16000
    python pipeline_runner.py --tokenize
    python pipeline_runner.py --pretrain --config configs/50m_t4.yaml
    python pipeline_runner.py --finetune --config configs/50m_t4.yaml --chat_data data/dialogue_curated/bisaya_greetings.jsonl
    python pipeline_runner.py --chat --checkpoint checkpoints/chat/ckpt_chat.pt
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Add project root to sys.path to allow programmatic imports
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.clean import process_directory
from tokenizer.train import train as train_tokenizer
from data.tokenize_dataset import tokenize_files


def run_clean(input_dir: Path, output_dir: Path, remove_urls: bool, code: bool) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 1: Cleaning raw data from '{input_dir}' -> '{output_dir}'")
    print("=" * 80)
    process_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        remove_url=remove_urls,
        min_chars=50,
        code=code,
    )
    print("Data cleaning completed successfully.")


def run_train_tokenizer(input_dir: Path, output_dir: Path, vocab_size: int) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 2: Training BPE Tokenizer (vocab_size={vocab_size}) -> '{output_dir}'")
    print("=" * 80)
    train_tokenizer(
        input_dir=input_dir,
        output_dir=output_dir,
        vocab_size=vocab_size,
    )
    print("Tokenizer training completed successfully.")


def run_tokenize_dataset(input_dir: Path, tokenizer_path: Path, output_dir: Path, val_ratio: float) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 3: Pre-tokenizing cleaned text data -> '{output_dir}'")
    print("=" * 80)
    tokenize_files(
        input_dir=input_dir,
        tokenizer_path=tokenizer_path,
        output_dir=output_dir,
        val_ratio=val_ratio,
    )
    print("Dataset pre-tokenization completed successfully.")


def run_pretrain(config_path: Path, output_dir: str = None, data_dir: Path = None) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 4: Pretraining model using config '{config_path}'")
    print("=" * 80)
    cmd = [sys.executable, "training/trainer.py", "--config", str(config_path)]
    if output_dir:
        cmd.extend(["--output_dir", output_dir])
    if data_dir:
        cmd.extend(["--data_dir", str(data_dir)])
    
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"Error: Pretraining failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print("Pretraining completed successfully.")


def run_finetune(
    base_checkpoint: Path,
    chat_data: Path,
    output_dir: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    tokenizer_path: Path = None,
) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 5: Instruction Fine-tuning on conversational data '{chat_data}'")
    print("=" * 80)
    cmd = [
        sys.executable, "-m", "training.finetune_chat",
        "--base_checkpoint", str(base_checkpoint),
        "--data", str(chat_data),
        "--output_dir", str(output_dir),
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch_size", str(batch_size),
    ]
    if tokenizer_path:
        cmd.extend(["--tokenizer", str(tokenizer_path)])
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"Error: Fine-tuning failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print("Instruction fine-tuning completed successfully.")


def run_chat(checkpoint_path: Path, chat_mode: bool, tokenizer_path: Path = None) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE 6: Launching Interactive Chat Loop using '{checkpoint_path}'")
    print("=" * 80)
    cmd = [sys.executable, "chat.py", "--checkpoint", str(checkpoint_path)]
    if tokenizer_path:
        cmd.extend(["--tokenizer", str(tokenizer_path)])
    if chat_mode:
        cmd.append("--chat")
    
    print(f"Executing: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("\nChat session closed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="JedAI Unified Pipeline Orchestrator")
    
    # Selection flags
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline (stages 1 to 5)")
    parser.add_argument("--clean", action="store_true", help="Clean raw data")
    parser.add_argument("--train_tokenizer", action="store_true", help="Train BPE tokenizer")
    parser.add_argument("--tokenize", action="store_true", help="Pre-tokenize cleaned text")
    parser.add_argument("--pretrain", action="store_true", help="Pretrain base model")
    parser.add_argument("--finetune", action="store_true", help="Fine-tune base model on chat dialogues")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat session")

    # Arguments for Data Cleaning (Stage 1)
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"), help="Path to raw dataset folder")
    parser.add_argument("--cleaned_dir", type=Path, default=Path("data/cleaned"), help="Path to cleaned dataset folder")
    parser.add_argument("--remove_urls", action="store_true", help="Strip URLs from text")
    parser.add_argument("--code_mode", action="store_true", help="Safe-cleaning mode for source code (preserves indentations)")

    # Arguments for Tokenizer Training (Stage 2)
    parser.add_argument("--vocab_size", type=int, default=16000, help="Target vocabulary size for BPE")
    parser.add_argument("--tokenizer_dir", type=Path, default=Path("tokenizer"), help="Path to store tokenizer outputs")

    # Arguments for Pre-tokenization (Stage 3)
    parser.add_argument("--tokenized_dir", type=Path, default=Path("data/tokenized"), help="Path to store tokenized binaries")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation dataset split ratio")

    # Arguments for Pretraining (Stage 4)
    parser.add_argument("--config", type=Path, default=Path("configs/50m_t4.yaml"), help="Path to YAML training configuration file")
    parser.add_argument("--pretrain_output", type=str, default=None, help="Override checkpoint output directory for pretraining")

    # Arguments for Fine-tuning (Stage 5)
    parser.add_argument("--chat_data", type=Path, default=Path("data/dialogue_curated/bisaya_greetings.jsonl"), help="Path to conversation jsonl dataset or directory")
    parser.add_argument("--chat_output", type=Path, default=Path("checkpoints/chat"), help="Where to save fine-tuned chat checkpoints")
    parser.add_argument("--ft_epochs", type=int, default=3, help="Fine-tuning epochs")
    parser.add_argument("--ft_lr", type=float, default=5e-5, help="Learning rate for fine-tuning")
    parser.add_argument("--ft_batch_size", type=int, default=8, help="Batch size for fine-tuning")

    # Arguments for Chat Interface (Stage 6)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Specific model checkpoint to chat with")

    args = parser.parse_args()

    # If no stage is selected, print help
    if not (args.all or args.clean or args.train_tokenizer or args.tokenize or args.pretrain or args.finetune or args.chat):
        parser.print_help()
        print("\nPlease select at least one action flag (e.g. --all or --clean).")
        sys.exit(0)

    # 1. Data Cleaning
    if args.all or args.clean:
        run_clean(
            input_dir=args.raw_dir,
            output_dir=args.cleaned_dir,
            remove_urls=args.remove_urls,
            code=args.code_mode,
        )

    # 2. Train Tokenizer
    if args.all or args.train_tokenizer:
        run_train_tokenizer(
            input_dir=args.cleaned_dir,
            output_dir=args.tokenizer_dir,
            vocab_size=args.vocab_size,
        )

    # 3. Tokenize Dataset
    if args.all or args.tokenize:
        tokenizer_json = args.tokenizer_dir / "tokenizer.json"
        run_tokenize_dataset(
            input_dir=args.cleaned_dir,
            tokenizer_path=tokenizer_json,
            output_dir=args.tokenized_dir,
            val_ratio=args.val_ratio,
        )

    # 4. Pretrain Base Model
    if args.all or args.pretrain:
        run_pretrain(
            config_path=args.config,
            output_dir=args.pretrain_output,
            data_dir=args.tokenized_dir,
        )

    # 5. Fine-tune Base Model on Chat Dialogues
    if args.all or args.finetune:
        # Determine the latest pretraining checkpoint to use as base_checkpoint if not explicitly provided
        import yaml
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        pretrain_out = args.pretrain_output or cfg.get("output_dir", "checkpoints")
        
        # Look for the last ckpt_*.pt file under the pretrain output dir
        ckpts = sorted(Path(pretrain_out).rglob("ckpt_*.pt"), key=lambda p: p.stat().st_mtime)
        if not ckpts:
            print(f"Error: No pretraining checkpoint found under '{pretrain_out}'. Run --pretrain first.")
            sys.exit(1)
        base_checkpoint = ckpts[-1]
        
        run_finetune(
            base_checkpoint=base_checkpoint,
            chat_data=args.chat_data,
            output_dir=args.chat_output,
            epochs=args.ft_epochs,
            lr=args.ft_lr,
            batch_size=args.ft_batch_size,
            tokenizer_path=args.tokenizer_dir / "tokenizer.json",
        )

    # 6. Interactive Chat Interface
    if args.chat:
        # Resolve target checkpoint:
        # 1. Use --checkpoint if provided
        # 2. Use latest fine-tuned chat checkpoint under args.chat_output if --finetune was run
        # 3. Fall back to search latest checkpoint
        target_checkpoint = args.checkpoint
        chat_mode = True
        
        if not target_checkpoint:
            if args.chat_output.exists():
                chat_ckpts = sorted(args.chat_output.rglob("ckpt_chat.pt"), key=lambda p: p.stat().st_mtime)
                if chat_ckpts:
                    target_checkpoint = chat_ckpts[-1]
            if not target_checkpoint:
                # Find latest checkpoint overall
                ckpts = sorted(Path("checkpoints").rglob("ckpt_*.pt"), key=lambda p: p.stat().st_mtime)
                if ckpts:
                    target_checkpoint = ckpts[-1]
                    # If it's a pretrain checkpoint (no 'chat' in name), run without --chat template unless specified
                    if "chat" not in target_checkpoint.name:
                        chat_mode = False
        
        if not target_checkpoint or not target_checkpoint.exists():
            print("Error: No valid checkpoint found to chat with. Please specify with --checkpoint or train a model.")
            sys.exit(1)
            
        run_chat(
            checkpoint_path=target_checkpoint,
            chat_mode=chat_mode,
            tokenizer_path=args.tokenizer_dir / "tokenizer.json",
        )


if __name__ == "__main__":
    main()
