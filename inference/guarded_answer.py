"""
inference/guarded_answer.py
---------------------------
A verification layer that sits BETWEEN the model and the user. Instead of
handing back the model's first raw guess, it applies "rules" before answering:

  1. REASON      - sample several INDEPENDENT answers (different reasoning paths).
  2. CONFIDENCE  - measure how much those answers AGREE (self-consistency) plus
                   the log-probability the model assigns its own reply.
  3. FACT-CHECK  - optional external check via the `fact_check` hook (RAG). With
                   no hook this can only check *stability*, not *truth* (see below).
  4. RULES       - gate the reply on confidence:
                     high   -> answer directly
                     medium -> answer, but hedge ("I'm not fully sure, but ...")
                     low    -> abstain and ask for a rephrase

This is architecture-free: it wraps any `Generator`, so the ~50M chatbot in
model/ is untouched. Sampling N answers and voting is the practical, model-
friendly form of "reason + check" — cf. Wang et al., "Self-Consistency Improves
Chain of Thought Reasoning in Language Models" (2022).

Honest limits on a small model
------------------------------
  * TRUE fact-checking needs external knowledge. Without a retriever, step 3
    only checks whether the model is *stable* (keeps giving the same answer),
    NOT whether the answer is *correct*. Pass `fact_check=<callable>` that
    consults a knowledge source (RAG) for real verification.
  * A 50M, undertrained model is miscalibrated and often over-confident, so
    treat the numbers as RELATIVE signals, not calibrated probabilities.

Usage
-----
    from inference.generate import Generator
    from inference.guarded_answer import GuardedAnswerer

    gen = Generator("checkpoints/chat/ckpt_chat.pt")
    guard = GuardedAnswerer(gen, n_samples=5)
    result = guard.answer("What is the capital of France?")
    print(result.answer, result.confidence, result.action)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from inference.generate import Generator
from tokenizer.chat_template import ASSISTANT, EOS, USER, build_prompt

# A fact-check hook takes the candidate answer and returns (is_ok, note).
FactChecker = Callable[[str], "tuple[bool, str]"]


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

def _extract_reply(full_output: str, prompt: str) -> str:
    """Strip the prompt and cut the reply at the first turn / end marker."""
    reply = full_output[len(prompt):] if full_output.startswith(prompt) else full_output
    for stop in (USER, ASSISTANT, EOS):
        reply = reply.split(stop)[0]
    return reply.strip()


def _normalize(text: str) -> str:
    """Loose canonical form for grouping near-identical answers when voting."""
    return re.sub(r"\s+", " ", text.lower()).strip(" \t.!?\"'")


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

@dataclass
class GuardedResult:
    answer: str                      # what to actually show the user
    confidence: float                # 0..1 headline confidence (= agreement)
    action: str                      # "answer" | "hedge" | "abstain"
    agreement: float                 # fraction of samples that agreed
    mean_logprob: float              # model's own log-prob for the chosen reply
    samples: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def tag(self) -> str:
        """Short one-line diagnostic for CLI / logs."""
        return (f"[confidence {self.confidence:.0%} · {self.action} · "
                f"agree {self.agreement:.0%} · logp {self.mean_logprob:.2f}]")


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------

class GuardedAnswerer:
    def __init__(
        self,
        gen: Generator,
        n_samples: int = 5,
        temperature: float = 0.9,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.3,
        max_new_tokens: int = 140,
        min_new_tokens: int = 12,
        high: float = 0.6,           # >= this agreement -> answer directly
        low: float = 0.3,            # >= this -> hedge; below -> abstain
        fact_check: Optional[FactChecker] = None,
    ) -> None:
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")
        self.gen = gen
        self.n_samples = max(1, n_samples)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = max_new_tokens
        self.min_new_tokens = min_new_tokens
        self.high = high
        self.low = low
        self.fact_check = fact_check

    def _sample_once(self, prompt: str) -> str:
        out = self.gen.generate(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            min_new_tokens=self.min_new_tokens,
        )
        return _extract_reply(out, prompt)

    def answer(self, user: str, history: Optional[list[dict]] = None) -> GuardedResult:
        prompt = build_prompt(user, history)

        # 1) REASON: independent samples (different reasoning paths).
        samples = [self._sample_once(prompt) for _ in range(self.n_samples)]
        samples = [s for s in samples if _normalize(s)]
        if not samples:
            return GuardedResult(
                answer="I couldn't produce a reliable answer to that.",
                confidence=0.0, action="abstain", agreement=0.0,
                mean_logprob=float("-inf"), samples=[],
                notes=["model produced no output"],
            )

        # 2) CONFIDENCE: self-consistency (vote) + the model's own log-prob.
        # Divide by requested self.n_samples so empty/failed samples lower
        # confidence instead of inflating it.
        norms = [_normalize(s) for s in samples]
        top_norm, top_count = Counter(norms).most_common(1)[0]
        agreement = top_count / self.n_samples
        # Pick the fullest phrasing among the agreeing answers as the candidate.
        candidate = max(
            (s for s, n in zip(samples, norms) if n == top_norm), key=len
        )
        mean_logprob = self.gen.logprob_of(prompt, candidate)

        notes: list[str] = []
        if self.n_samples > 1 and self.temperature == 0.0:
            notes.append("temperature=0 makes all samples identical")

        # 3) FACT-CHECK: real verification only if a hook is wired in.
        if self.fact_check is not None:
            ok, note = self.fact_check(candidate)
            notes.append(f"fact-check: {note}")
            if not ok:
                return GuardedResult(
                    answer=("I found something I can't verify, so I'd rather not "
                            "answer that confidently."),
                    confidence=agreement, action="abstain", agreement=agreement,
                    mean_logprob=mean_logprob, samples=samples,
                    notes=notes + ["failed external fact-check"],
                )
        else:
            notes.append("no external fact-check — stability check only, not truth")

        # 4) RULES: gate on confidence.
        confidence = agreement
        if confidence >= self.high:
            return GuardedResult(candidate, confidence, "answer", agreement,
                                 mean_logprob, samples, notes)
        if confidence >= self.low:
            hedged = "I'm not fully sure, but I think: " + candidate
            return GuardedResult(hedged, confidence, "hedge", agreement,
                                 mean_logprob, samples, notes)
        return GuardedResult(
            answer=("I'm not confident enough to answer that reliably. "
                    "Could you rephrase it or add more detail?"),
            confidence=confidence, action="abstain", agreement=agreement,
            mean_logprob=mean_logprob, samples=samples,
            notes=notes + ["answers disagreed too much"],
        )
