"""
training/trainer.py
--------------------
Main Trainer class: orchestrates the full pre-training loop.

Features:
  - Gradient accumulation
  - Mixed-precision training (torch.amp)
  - Cosine LR schedule with warmup
  - Periodic checkpoint saving
  - DDP-aware logging (only rank-0 prints)
  - Gradient clipping

Usage:
    python training/trainer.py --config configs/50m.yaml
"""

import argparse
import contextlib
import logging
import math
import time
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset

# Add project root to sys.path to allow running training/trainer.py directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.config import ModelConfig
from model.model import JedAI
from training.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from training.distributed import cleanup, init_distributed, is_main_process
from training.optimizer import build_optimizer
from training.scheduler import apply_lr, get_lr

log = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        model: JedAI,
        train_loader,
        config: dict,
        output_dir: str = "checkpoints",
        resume: bool = True,
        val_loader=None,
        resume_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        use_cuda = torch.cuda.is_available()
        self.device_type = "cuda" if use_cuda else "cpu"
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if use_cuda
            else torch.device("cpu")
        )

        self.model = model.to(self.device)
        if config.get("gradient_checkpointing", False):
            self.model.transformer.gradient_checkpointing = True

        if torch.distributed.is_initialized():
            self.model = DDP(
                self.model,
                device_ids=[self.device.index] if use_cuda else None,
                find_unused_parameters=False,
            )

        self.train_loader = train_loader

        self.lr_max       = config.get("lr", 3e-4)
        self.lr_min       = config.get("lr_min", 1e-5)
        self.warmup_steps = config.get("warmup_steps", 200)
        self.max_steps    = config.get("max_steps", 100_000)
        self.grad_clip    = config.get("grad_clip", 1.0)
        self.grad_accum   = max(1, int(config.get("grad_accum_steps", 1)))
        self.save_every   = config.get("save_every", 1000)
        self.log_every    = config.get("log_every", 10)
        self.eval_every   = config.get("eval_every", self.save_every)
        self.eval_batches = config.get("eval_batches", 50)

        amp_pref = str(config.get("amp_dtype", "auto")).lower()
        if use_cuda:
            if amp_pref in ("bf16", "bfloat16"):
                self.amp_dtype = torch.bfloat16
            elif amp_pref in ("fp16", "float16"):
                self.amp_dtype = torch.float16
            else:
                self.amp_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
        else:
            self.amp_dtype = torch.float32

        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        self.optimizer = build_optimizer(
            raw_model,
            lr=self.lr_max,
            weight_decay=config.get("weight_decay", 0.1),
        )

        use_scaler = use_cuda and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(self.device_type, enabled=use_scaler)

        self.step = 0
        ckpt: Path | None = None
        if resume_path is not None:
            ckpt = Path(resume_path)
        elif resume:
            ckpt = latest_checkpoint(self.output_dir)

        if ckpt is not None:
            state = load_checkpoint(
                ckpt, raw_model, self.optimizer, self.device, scaler=self.scaler
            )
            self.step = state.get("step", 0)
            log.info(f"Resumed from step {self.step} ({ckpt})")

    @torch.no_grad()
    def evaluate(self) -> float | None:
        """Mean loss over the first `eval_batches` val batches (same batches every time,
        so values are comparable across steps). Train loss alone can't show overfitting,
        which matters once small corpora are repeated for many epochs."""
        if self.val_loader is None:
            return None
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        raw_model.eval()
        total, n = 0.0, 0
        use_amp = self.device_type == "cuda"
        for batch in self.val_loader:
            if n >= self.eval_batches:
                break
            input_ids = batch["input_ids"].to(self.device)
            labels = batch.get("labels", input_ids).to(self.device)
            with torch.amp.autocast(self.device_type, dtype=self.amp_dtype, enabled=use_amp):
                _, loss = raw_model(input_ids, labels=labels)
            total += loss.item()
            n += 1
        raw_model.train()
        return total / max(n, 1)

    def train(self) -> None:
        from tqdm import tqdm

        use_amp = self.device_type == "cuda"
        is_ddp = isinstance(self.model, DDP)
        self.model.train()
        loader_iter = iter(self.train_loader)
        epoch = 0

        t0 = time.perf_counter()
        total_loss = 0.0
        steps_since_log = 0
        tokens_seen = 0
        ran_any_step = False

        pbar = tqdm(
            total=self.max_steps,
            initial=self.step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            disable=not is_main_process(),
        )

        while self.step < self.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0

            for micro_step in range(self.grad_accum):
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    epoch += 1
                    sampler = getattr(self.train_loader, "sampler", None)
                    if sampler is not None and hasattr(sampler, "set_epoch"):
                        sampler.set_epoch(epoch)
                    loader_iter = iter(self.train_loader)
                    batch = next(loader_iter)

                input_ids = batch["input_ids"].to(self.device)
                labels    = batch.get("labels", input_ids).to(self.device)

                sync_ctx = (
                    self.model.no_sync()
                    if is_ddp and micro_step < self.grad_accum - 1
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with torch.amp.autocast(self.device_type, dtype=self.amp_dtype, enabled=use_amp):
                        _, loss = self.model(input_ids, labels=labels)
                        loss = loss / self.grad_accum
                    self.scaler.scale(loss).backward()

                accumulated_loss += loss.item()
                tokens_seen += input_ids.numel()

            lr = get_lr(self.step, self.warmup_steps, self.max_steps, self.lr_max, self.lr_min)
            apply_lr(self.optimizer, lr)

            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.step += 1
            ran_any_step = True
            total_loss += accumulated_loss
            steps_since_log += 1
            pbar.update(1)

            if self.log_every > 0 and self.step % self.log_every == 0 and is_main_process():
                avg_loss = total_loss / max(steps_since_log, 1)
                dt = max(time.perf_counter() - t0, 1e-9)
                tokens_per_sec = tokens_seen / dt
                pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}", tok_s=f"{tokens_per_sec:,.0f}")
                log.info(
                    f"step={self.step:>7d} | loss={avg_loss:.4f} | "
                    f"lr={lr:.2e} | tok/s={tokens_per_sec:,.0f}"
                )
                total_loss = 0.0
                steps_since_log = 0
                tokens_seen = 0
                t0 = time.perf_counter()

            if self.eval_every > 0 and self.step % self.eval_every == 0 and is_main_process():
                val_loss = self.evaluate()
                if val_loss is not None:
                    log.info(
                        f"step={self.step:>7d} | val_loss={val_loss:.4f} | "
                        f"val_ppl={math.exp(min(val_loss, 20)):.1f}"
                    )
                t0 = time.perf_counter()  # don't count eval time in tok/s

            if self.save_every > 0 and self.step % self.save_every == 0 and is_main_process():
                raw_model = self.model.module if hasattr(self.model, "module") else self.model
                save_checkpoint(
                    model=raw_model,
                    optimizer=self.optimizer,
                    step=self.step,
                    config=self.config,
                    output_dir=self.output_dir,
                    scaler=self.scaler,
                )

        if (
            ran_any_step
            and self.step > 0
            and is_main_process()
            and (self.save_every <= 0 or self.step % self.save_every != 0)
        ):
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            save_checkpoint(
                model=raw_model,
                optimizer=self.optimizer,
                step=self.step,
                config=self.config,
                output_dir=self.output_dir,
                scaler=self.scaler,
            )

        pbar.close()
        if is_main_process():
            log.info("Training complete.")
        cleanup()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train JedAI language model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="data/tokenized",
                        help="Directory containing train.bin, val.bin, and metadata.json")
    parser.add_argument("--resume", type=str, default=None,
                        help="Explicit path to a checkpoint .pt file to resume from")
    parser.add_argument("--no_resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    init_distributed()

    tokenized_dir = Path(args.data_dir)

    # Auto-sync vocab_size to the actual tokenized dataset so the model's
    # embedding / LM head always matches the tokenizer it was built with.
    _meta_path = tokenized_dir / "metadata.json"
    if _meta_path.exists():
        import json
        with open(_meta_path, encoding="utf-8") as _mf:
            _meta = json.load(_mf)
        _data_vocab = _meta.get("vocab_size")
        if _data_vocab and cfg.get("vocab_size") != _data_vocab:
            log.info(
                f"Overriding config vocab_size={cfg.get('vocab_size')} "
                f"with dataset vocab_size={_data_vocab} (from metadata.json)"
            )
            cfg["vocab_size"] = _data_vocab

    model_cfg = ModelConfig(**{
        k: v for k, v in cfg.items()
        if k in ModelConfig.__dataclass_fields__
    })
    model = JedAI(model_cfg)

    if is_main_process():
        print(model)
        print(f"Total params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    # Load dataset
    val_loader = None
    train_bin = tokenized_dir / "train.bin"
    
    if train_bin.exists():
        if is_main_process():
            log.info(f"Loading real tokenized dataset from {train_bin}")
        from data.dataset import PretokenizedDataset, get_dataset_metadata
        
        meta = get_dataset_metadata(tokenized_dir)
        dtype = meta.get("dtype", "uint16")
        
        train_dataset = PretokenizedDataset(
            train_bin,
            max_seq_len=model_cfg.max_seq_len,
            dtype=dtype
        )
        
        sampler = None
        shuffle = True
        if torch.distributed.is_initialized():
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(train_dataset, shuffle=True)
            shuffle = False
            
        loader = DataLoader(
            train_dataset,
            batch_size=cfg.get("batch_size", 4),
            shuffle=shuffle,
            sampler=sampler,
            pin_memory=torch.cuda.is_available(),
            num_workers=cfg.get("num_workers", 0),
        )

        val_bin = tokenized_dir / "val.bin"
        if val_bin.exists():
            try:
                val_dataset = PretokenizedDataset(
                    val_bin, max_seq_len=model_cfg.max_seq_len, dtype=dtype
                )
                val_loader = DataLoader(
                    val_dataset, batch_size=cfg.get("batch_size", 4), shuffle=False
                )
            except ValueError as exc:
                if is_main_process():
                    log.warning(f"Skipping validation split ({val_bin}): {exc}")
    else:
        if is_main_process():
            log.warning(
                f"Pre-tokenized dataset not found at {train_bin}! "
                "Falling back to dummy DataLoader. "
                "To use real data, please place raw text in data/raw/, then run:\n"
                "  python -m data.download_dataset   # or add your own .txt files\n"
                "  python -m data.clean\n"
                "  python -m tokenizer.train\n"
                "  python -m data.tokenize_dataset"
            )
        dummy_ids = torch.randint(0, model_cfg.vocab_size, (64, min(128, model_cfg.max_seq_len)))
        ds = TensorDataset(dummy_ids)
        
        sampler = None
        shuffle = True
        if torch.distributed.is_initialized():
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(ds, shuffle=True)
            shuffle = False
            
        dummy_loader = DataLoader(ds, batch_size=cfg.get("batch_size", 4), shuffle=shuffle, sampler=sampler)
        
        class _DictLoader:
            def __init__(self, ds_loader):
                self.ds_loader = ds_loader
                self.sampler = ds_loader.sampler
            def __iter__(self):
                for batch in self.ds_loader:
                    ids = batch[0] if isinstance(batch, (list, tuple)) else batch
                    yield {"input_ids": ids, "labels": ids}
            def __len__(self):
                return len(self.ds_loader)
                
        loader = _DictLoader(dummy_loader)

    output_dir = args.output_dir or cfg.get("output_dir", "checkpoints")
    trainer = Trainer(
        model=model,
        train_loader=loader,
        config=cfg,
        output_dir=output_dir,
        resume=not args.no_resume,
        val_loader=val_loader,
        resume_path=args.resume,
    )
    trainer.train()
