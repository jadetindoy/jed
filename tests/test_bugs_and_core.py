"""Regression tests covering bug fixes and core invariants across JedAI.

Run:  python -m unittest tests/test_bugs_and_core.py -v
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.clean import process_directory
from data.dataset import PretokenizedDataset
from data.tokenize_dataset import tokenize_files
from evaluation.accuracy import compute_accuracy
from evaluation.perplexity import compute_perplexity
from inference.generate import Generator
from inference.guarded_answer import GuardedAnswerer
from inference.sampling import apply_repetition_penalty, sample_logits, top_p_filter
from inference.speculative import speculative_generate
from model.config import ModelConfig
from model.model import JedAI
from model.rope import build_rope_cache
from tokenizer.chat_template import iter_conversations
from training.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from training.scheduler import get_lr
from trm.trm import TinyRecursionModel


class TestModelAndConfig(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(d_model=65, n_heads=4)  # d_model % n_heads != 0
        with self.assertRaises(ValueError):
            ModelConfig(d_model=60, n_heads=4)  # head_dim=15 is odd
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, n_kv_heads=3)  # n_heads % n_kv_heads != 0
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, n_kv_heads=0)
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, rope_scaling=0.0)
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, rope_scaling=-2.0)
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, dropout=1.0)
        with self.assertRaises(ValueError):
            ModelConfig(d_model=64, n_heads=4, attention_dropout=-0.1)

    def test_rope_scaling(self) -> None:
        cos1, sin1 = build_rope_cache(16, 8, theta=10000.0)
        cos2, sin2 = build_rope_cache(16, 8, theta=10000.0, rope_scaling=2.0)
        # Position 4 with scaling=2.0 should match position 2 unscaled
        self.assertTrue(torch.allclose(cos2[4], cos1[2], atol=1e-6))
        self.assertTrue(torch.allclose(sin2[4], sin1[2], atol=1e-6))
        with self.assertRaises(ValueError):
            build_rope_cache(8, 8, rope_scaling=0.0)

        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_heads=4, n_layers=2, max_seq_len=32, rope_scaling=2.0
        )
        m = JedAI(cfg)
        x = torch.randint(1, 64, (2, 10))
        logits, _ = m(x)
        self.assertEqual(logits.shape, (2, 10, 64))

    def test_init_padding_zero_and_depth_scaled_residual(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=128, d_model=64, n_heads=4, n_layers=8,
            max_seq_len=32, pad_token_id=0, tie_word_embeddings=True,
        )
        m = JedAI(cfg)
        # Tied weight must keep padding_idx row exactly zeroed
        self.assertTrue(torch.equal(m.lm_head.weight, m.embedding.weight))
        self.assertTrue(torch.all(m.embedding.weight[0] == 0.0))
        # Residual output projections scaled by 1/sqrt(2*n_layers) = 0.25x
        q_std = torch.cat([l.attn.q_proj.weight.flatten() for l in m.transformer.layers]).std().item()
        o_std = torch.cat([l.attn.o_proj.weight.flatten() for l in m.transformer.layers]).std().item()
        d_std = torch.cat([l.ffn.down_proj.weight.flatten() for l in m.transformer.layers]).std().item()
        self.assertLess(o_std, q_std * 0.4)
        self.assertLess(d_std, q_std * 0.4)

    def test_gradient_checkpointing_parity(self) -> None:
        torch.manual_seed(42)
        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_heads=4, n_layers=2, max_seq_len=16
        )
        m1 = JedAI(cfg)
        m2 = JedAI(cfg)
        m2.load_state_dict(m1.state_dict())
        m2.transformer.gradient_checkpointing = True

        x = torch.randint(1, 64, (2, 12))
        _, l1 = m1(x, labels=x)
        _, l2 = m2(x, labels=x)
        self.assertTrue(torch.allclose(l1, l2, atol=1e-6))
        l1.backward()
        l2.backward()
        for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            self.assertIsNotNone(p1.grad, n)
            self.assertIsNotNone(p2.grad, n)
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-5), n)

    def test_all_masked_labels_and_short_seq(self) -> None:
        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_heads=4, n_layers=2, max_seq_len=16, pad_token_id=0
        )
        m = JedAI(cfg)
        x = torch.randint(1, 64, (2, 8))
        labels = torch.zeros_like(x)  # all masked
        _, loss = m(x, labels=labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()  # must remain differentiable

        with self.assertRaises(ValueError):
            m(torch.randint(1, 64, (1, 1)), labels=torch.randint(1, 64, (1, 1)))

    def test_generate_batch_restores_mode_and_validates(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_heads=4, n_layers=2,
            max_seq_len=16, eos_token_id=3, dropout=0.1,
        )
        m = JedAI(cfg)
        m.train()
        prompt = torch.randint(4, 64, (2, 5))
        out = m.generate(prompt, max_new_tokens=6, temperature=0.0)
        self.assertEqual(out.shape, (2, 11))
        self.assertTrue(m.training)

        with self.assertRaises(ValueError):
            m.generate(torch.empty((1, 0), dtype=torch.long), max_new_tokens=2)

    def test_num_parameters_frozen_embedding(self) -> None:
        cfg = ModelConfig(
            vocab_size=64, d_model=32, n_heads=4, n_layers=2,
            max_seq_len=16, tie_word_embeddings=False,
        )
        m = JedAI(cfg)
        m.embedding.embedding.weight.requires_grad = False
        expected = sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertEqual(m.num_parameters(non_embedding=True), expected)


class TestSamplingSpeculativeAndGuards(unittest.TestCase):
    def test_sampling_edge_cases(self) -> None:
        logits = torch.tensor([[5.0, 4.0, 1.0, -2.0]])
        filtered = top_p_filter(logits, 0.0)
        self.assertTrue(torch.isfinite(filtered[0, 0]))
        self.assertTrue(torch.isneginf(filtered[0, 1]))
        tok = sample_logits(logits, temperature=1.0, top_p=0.0)
        self.assertEqual(tok.item(), 0)

        with self.assertRaises(ValueError):
            top_p_filter(logits, -0.1)
        with self.assertRaises(ValueError):
            sample_logits(logits, temperature=-0.5)
        with self.assertRaises(ValueError):
            apply_repetition_penalty(logits, torch.tensor([[0]]), penalty=0.0)

        # Duplicate token IDs must be penalized only once
        dup = apply_repetition_penalty(logits, torch.tensor([[0, 0, 0]]), penalty=2.0)
        once = apply_repetition_penalty(logits, torch.tensor([[0]]), penalty=2.0)
        self.assertTrue(torch.allclose(dup, once))

    def test_speculative_cache_and_window_slide_parity(self) -> None:
        torch.manual_seed(123)
        cfg = ModelConfig(
            vocab_size=80, d_model=32, n_heads=4, n_kv_heads=2,
            n_layers=2, max_seq_len=24, eos_token_id=3,
        )
        m = JedAI(cfg).eval()
        prompt = torch.tensor([[5, 6, 7, 8, 5, 6, 7, 8, 5, 6]], dtype=torch.long)
        kw = dict(max_new_tokens=30, min_new_tokens=30, repetition_penalty=1.2)

        for use_cache in (True, False):
            base = m.generate(prompt.clone(), temperature=0.0, **kw)
            spec = speculative_generate(
                m, prompt.clone(), temperature=0.0, use_cache=use_cache, **kw
            )
            self.assertTrue(torch.equal(base, spec), f"greedy mismatch (use_cache={use_cache})")

            torch.manual_seed(9)
            base_s = m.generate(
                prompt.clone(), temperature=0.85, top_k=20, top_p=0.9, **kw
            )
            torch.manual_seed(9)
            spec_s = speculative_generate(
                m, prompt.clone(), temperature=0.85, top_k=20, top_p=0.9,
                use_cache=use_cache, **kw,
            )
            self.assertTrue(torch.equal(base_s, spec_s), f"sampled mismatch (use_cache={use_cache})")

    def test_logprob_of_no_wraparound(self) -> None:
        class _DummyTok:
            def encode(self, s: str):
                class _Enc:
                    ids = [int(x) for x in s.split()] if s.strip() else []
                return _Enc()

        cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_seq_len=6)
        m = JedAI(cfg).eval()
        gen = object.__new__(Generator)
        gen.device = torch.device("cpu")
        gen.tokenizer = _DummyTok()
        gen.model = m

        # Continuation longer than max_seq_len must not wrap around to negative index
        lp = gen.logprob_of("", "1 2 3 4 5 6 7 8")
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
        with torch.inference_mode():
            logits, _ = m(ids)
        lps = F.log_softmax(logits[0].float(), dim=-1)
        expected = sum(lps[t - 1, ids[0, t]].item() for t in range(1, 6)) / 5.0
        self.assertAlmostEqual(lp, expected, places=5)

        # Single-token sequence with empty prompt has no prior context
        self.assertEqual(gen.logprob_of("", "5"), float("-inf"))

    def test_guarded_answer_empty_samples_lower_confidence(self) -> None:
        class _StubGen:
            def __init__(self):
                self._i = 0

            def generate(self, prompt: str, **kwargs) -> str:
                self._i += 1
                # Only 1 of 4 calls returns a real reply; rest are empty/punctuation
                return prompt + ("hello world" if self._i == 1 else "...")

            def logprob_of(self, prompt: str, cont: str) -> float:
                return -0.5

        guard = GuardedAnswerer(_StubGen(), n_samples=4, high=0.6, low=0.3)
        res = guard.answer("hi")
        self.assertAlmostEqual(res.agreement, 0.25)
        self.assertEqual(res.action, "abstain")


class TestTrainingAndData(unittest.TestCase):
    def test_checkpoint_atomic_numeric_sort_and_scaler(self) -> None:
        cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_seq_len=8)
        m = JedAI(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Tagged checkpoint should not be pruned or mask numbered checkpoints
            save_checkpoint(m, opt, step=5, config=cfg.to_dict(), output_dir=d, tag="chat", max_keep=2)
            save_checkpoint(m, opt, step=9999999, config=cfg.to_dict(), output_dir=d, max_keep=2)
            save_checkpoint(m, opt, step=10000000, config=cfg.to_dict(), output_dir=d, max_keep=2, scaler=scaler)
            save_checkpoint(m, opt, step=10000001, config=cfg.to_dict(), output_dir=d, max_keep=2, scaler=scaler)
            self.assertTrue((d / "ckpt_chat.pt").exists())
            self.assertFalse((d / "ckpt_9999999.pt").exists())
            latest = latest_checkpoint(d)
            self.assertEqual(latest.name, "ckpt_10000001.pt")
            state = load_checkpoint(latest, m, opt, scaler=scaler)
            self.assertEqual(state["step"], 10000001)
            self.assertIn("scaler_state_dict", state)

    def test_scheduler_warmup_and_bounds(self) -> None:
        self.assertGreater(get_lr(0, warmup_steps=10, max_steps=100, lr_max=1e-3, lr_min=1e-5), 0.0)
        self.assertAlmostEqual(
            get_lr(9, warmup_steps=10, max_steps=100, lr_max=1e-3, lr_min=1e-5), 1e-3
        )
        # warmup_steps >= max_steps must return lr_min at step >= max_steps
        self.assertEqual(
            get_lr(10, warmup_steps=50, max_steps=10, lr_max=1e-3, lr_min=1e-5), 1e-5
        )

    def test_clean_collision_and_json_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "cleaned"
            raw.mkdir()
            (raw / "corp.txt").write_text("Alpha document text that is definitely long enough to keep.", encoding="utf-8")
            (raw / "corp.jsonl").write_text(
                json.dumps({"text": "Beta document text that is definitely long enough to keep."}) + "\n",
                encoding="utf-8",
            )
            (raw / "arr.json").write_text(
                json.dumps([
                    {"text": "Gamma document inside a pretty-printed JSON array long enough."},
                    {"content": "Delta document inside the same JSON array long enough."},
                ], indent=2),
                encoding="utf-8",
            )
            process_directory(raw, out, min_chars=20)
            cleaned_files = sorted(p.name for p in out.glob("*.txt"))
            self.assertEqual(len(cleaned_files), 3, cleaned_files)
            joined = "\n".join((out / n).read_text(encoding="utf-8") for n in cleaned_files)
            for word in ("Alpha", "Beta", "Gamma", "Delta"):
                self.assertIn(word, joined)

    def test_tokenize_dataset_nonempty_val_and_pickle_dataset(self) -> None:
        tok_path = ROOT / "tokenizer" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest("tokenizer/tokenizer.json not present")
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "clean"
            out = Path(tmp) / "tok"
            inp.mkdir()
            (inp / "a.txt").write_text("hello world " * 20, encoding="utf-8")
            (inp / "b.txt").write_text("second document " * 100, encoding="utf-8")
            tokenize_files(inp, tok_path, out, val_ratio=0.05)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertGreater(meta["train_tokens"], 0)
            self.assertGreater(meta["val_tokens"], 0)

            ds = PretokenizedDataset(out / "train.bin", max_seq_len=16, dtype=meta["dtype"])
            ds2 = pickle.loads(pickle.dumps(ds))
            self.assertTrue(torch.equal(ds[0]["input_ids"], ds2[0]["input_ids"]))
            # Release open np.memmap handles before Windows removes the temp directory
            ds._data = None
            ds2._data = None
            del ds, ds2

    def test_iter_conversations_skips_nondict_and_dotfiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / ".hidden.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}),
                encoding="utf-8",
            )
            (d / "mixed.jsonl").write_text(
                '["not", "a", "dict"]\n123\n'
                + json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}),
                encoding="utf-8",
            )
            convs = list(iter_conversations(d))
            self.assertEqual(len(convs), 1)
            self.assertEqual(convs[0][1]["content"], "hello")

    def test_eval_sliding_window_and_edge_cases(self) -> None:
        cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_seq_len=8)
        m = JedAI(cfg).eval()
        ids = torch.randint(1, 32, (1, 20))
        ppl = compute_perplexity(m, ids, torch.device("cpu"), stride=8, max_seq_len=8)
        self.assertTrue(math.isfinite(ppl) and ppl > 0.0)
        self.assertTrue(math.isnan(compute_perplexity(m, torch.tensor([[1]]), torch.device("cpu"))))

        acc, n_tok = compute_accuracy(m, ids, torch.device("cpu"), max_seq_len=8, stride=4)
        self.assertEqual(n_tok, 19)  # all 19 shifted positions evaluated, not truncated to 7
        self.assertTrue(0.0 <= acc <= 1.0)

    def test_trm_shorter_sequence(self) -> None:
        m = TinyRecursionModel(vocab_size=10, seq_len=16, d_model=32, n_heads=2, n_layers=1)
        x = torch.randint(0, 10, (2, 8))
        logits, loss = m(x, target=x.sort(dim=-1).values, n_reason=2, n_sup=2)
        self.assertEqual(logits.shape, (2, 8, 10))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
