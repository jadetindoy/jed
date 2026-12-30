"""
inference/generate.py
---------------------
Generator class: wraps the JedAI model + tokenizer for easy text generation.

Usage:
    from inference.generate import Generator
    gen = Generator(model_path="checkpoints/ckpt_0010000.pt",
                    tokenizer_path="tokenizer/tokenizer.json")
    print(gen.generate("Once upon a time"))
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Optional

from tokenizers import Tokenizer as HFTokenizer

from model.config import ModelConfig
from model.model import JedAI


class Generator:
    """
    High-level text generation interface.

    Handles:
      - Loading a trained checkpoint
      - Encoding a text prompt to token IDs
      - Running auto-regressive generation
      - Decoding token IDs back to text
    """

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path = "tokenizer/tokenizer.json",
        device: Optional[str] = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load tokenizer
        self.tokenizer = HFTokenizer.from_file(str(tokenizer_path))

        # Load checkpoint once on CPU to avoid doubling peak GPU VRAM
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        cfg_dict = state.get("config", {})
        model_cfg = ModelConfig.from_dict(
            {k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__}
        )
        tok_vocab = self.tokenizer.get_vocab_size()
        if tok_vocab > model_cfg.vocab_size:
            raise ValueError(
                f"Tokenizer vocab size ({tok_vocab}) exceeds model vocab_size "
                f"({model_cfg.vocab_size}). Make sure you pass the tokenizer "
                f"that matches {model_path}."
            )
        self.model = JedAI(model_cfg)
        self.model.load_state_dict(state["model_state_dict"])
        del state
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.3,
        min_new_tokens: int = 0,
        skip_special_tokens: bool = False,
        speculative: bool = False,
        max_draft_tokens: int = 8,
    ) -> str:
        """
        Generate text continuation from a prompt.

        Args:
            prompt:             Input text to condition on.
            max_new_tokens:     Maximum number of tokens to generate.
            temperature:        Sampling temperature (0 = greedy).
            top_k:              Top-k filtering (0 = disabled).
            top_p:              Nucleus filtering (1.0 = disabled).
            repetition_penalty: > 1.0 discourages repeats (1.0 = off).
            min_new_tokens:     Minimum tokens before EOS is allowed.
            skip_special_tokens: Whether to strip special tokens from output.
            speculative:        Use DSpark-style speculative decoding
                                (inference/speculative.py) — same output
                                distribution, fewer forward passes.
            max_draft_tokens:   Draft budget per round when speculative=True.

        Returns:
            Full generated string (prompt + continuation).
        """
        enc = self.tokenizer.encode(prompt)
        if not enc.ids:
            raise ValueError("Prompt must encode to at least one token.")
        input_ids = torch.tensor([enc.ids], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            if speculative:
                from inference.speculative import speculative_generate

                output_ids = speculative_generate(
                    self.model,
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    min_new_tokens=min_new_tokens,
                    max_draft_tokens=max_draft_tokens,
                )
            else:
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    min_new_tokens=min_new_tokens,
                )

        generated = output_ids[0].tolist()
        return self.tokenizer.decode(generated, skip_special_tokens=skip_special_tokens)

    def logprob_of(self, prompt: str, continuation: str) -> float:
        """
        Mean per-token log-probability the model assigns to `continuation`
        given `prompt`. Closer to 0.0 = more confident; very negative = the
        model finds its own answer unlikely. Used as a confidence signal by
        the guarded-answer layer (inference/guarded_answer.py).

        Prompt and continuation are tokenized separately then concatenated so a
        BPE merge can't straddle the boundary and shift the scored positions.
        """
        prompt_ids = self.tokenizer.encode(prompt).ids
        cont_ids = self.tokenizer.encode(continuation).ids
        if not cont_ids:
            return float("-inf")

        seq = prompt_ids + cont_ids
        max_len = self.model.config.max_seq_len
        if len(seq) > max_len:                 # keep the continuation, drop old context
            seq = seq[-max_len:]
        start = max(1, len(seq) - len(cont_ids))  # first scored position (needs >= 1 prior token)
        if start >= len(seq):
            return float("-inf")

        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits, _ = self.model(ids)                 # (1, T, vocab)
        logprobs = F.log_softmax(logits[0].float(), dim=-1)  # (T, vocab)

        # token at position t is predicted by the logits at position t-1
        target_ids = ids[0, start:]
        pred_lp = logprobs[start - 1 : len(seq) - 1]
        total = pred_lp.gather(1, target_ids.unsqueeze(1)).sum().item()
        return total / (len(seq) - start)

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)
