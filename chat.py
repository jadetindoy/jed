"""
chat.py
-------
Interactive tester for a trained JedAI model. Type a prompt, see what the
model generates. Type 'quit' (or Ctrl-C) to exit.

Usage:
    python chat.py
    python chat.py --checkpoint checkpoints/50m_cpu/ckpt_0050000.pt
    python chat.py --temperature 0.9 --max_new_tokens 80
"""

import argparse
import sys
from pathlib import Path


def find_latest_checkpoint() -> str | None:
    """Grab the newest ckpt_*.pt under checkpoints/ if none is given."""
    ckpts = sorted(Path("checkpoints").rglob("ckpt_*.pt"), key=lambda p: p.stat().st_mtime)
    return str(ckpts[-1]) if ckpts else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive JedAI tester")
    parser.add_argument("--checkpoint", default=None, help="Path to a .pt checkpoint")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--max_new_tokens", type=int, default=140)  # ~50-100 words
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--repetition_penalty", type=float, default=1.3,
                        help="> 1.0 discourages repetition / robotic looping")
    parser.add_argument("--min_new_tokens", type=int, default=24,
                        help="Force at least this many tokens before stopping")
    parser.add_argument("--chat", action="store_true",
                        help="Use chat format (for models fine-tuned with finetune_chat.py)")
    parser.add_argument("--guard", action="store_true",
                        help="Reason/confidence/fact-check before answering "
                             "(self-consistency over several samples). Implies chat format.")
    parser.add_argument("--guard_samples", type=int, default=5,
                        help="How many answers to sample when --guard is on")
    args = parser.parse_args()

    checkpoint = args.checkpoint or find_latest_checkpoint()
    if checkpoint is None:
        print("No checkpoint found under checkpoints/. Train a model first.")
        sys.exit(1)

    print(f"Loading model: {checkpoint}")
    from inference.generate import Generator

    gen = Generator(model_path=checkpoint, tokenizer_path=args.tokenizer)

    # Optional "think before answering" layer: samples several replies, keeps
    # only what it's confident about, hedges or abstains otherwise.
    answerer = None
    if args.guard:
        from inference.guarded_answer import GuardedAnswerer
        answerer = GuardedAnswerer(
            gen,
            n_samples=args.guard_samples,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
        )
    print("Model ready. Type a prompt and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            prompt = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break
        if not prompt:
            continue
        if prompt.lower() in {"quit", "exit", "q"}:
            print("bye!")
            break

        # Guarded mode: run the reason/confidence/fact-check rules, then print
        # the vetted answer plus a small confidence tag.
        if answerer is not None:
            result = answerer.answer(prompt)
            print(f"ai  > {result.answer}")
            print(f"      {result.tag()}\n")
            continue

        # In --chat mode, wrap the prompt in the exact same template used for
        # fine-tuning (tokenizer/chat_template.py) so a chat-tuned model knows
        # to produce an assistant reply.
        if args.chat:
            from tokenizer.chat_template import build_prompt
            full_prompt = build_prompt(prompt)
        else:
            full_prompt = prompt

        output = gen.generate(
            full_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            min_new_tokens=args.min_new_tokens,
        )
        # Show only the newly generated continuation
        continuation = output[len(full_prompt):] if output.startswith(full_prompt) else output
        # Stop at the next turn marker if the model produced one
        continuation = continuation.split("<|user|>")[0].split("<eos>")[0]
        print(f"ai  > {continuation.strip()}\n")


if __name__ == "__main__":
    main()
