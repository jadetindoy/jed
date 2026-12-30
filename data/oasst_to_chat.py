"""
data/oasst_to_chat.py
---------------------
Convert OpenAssistant (OASST2) data into the chat format JedAI fine-tunes on:

    <|user|>
    How do I make pancakes?
    <|assistant|>
    Whisk flour, milk, eggs and a pinch of salt into a smooth batter ...<eos>

OASST data is a *tree* of messages: each prompt has several candidate replies,
each reply has follow-up turns, and siblings are ranked by quality (rank 0 =
best). This script walks the best-ranked path through each tree to produce one
clean multi-turn conversation, which is exactly the broad, general instruction
data a small model needs to stop sounding scripted.

Output is JSONL in JedAI's canonical chat schema (see tokenizer/chat_template.py):
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

Handles both input layouts in your data/dialogue folder:
  * *.trees.jsonl     — one nested tree per line (has a "prompt" key)
  * *.messages.jsonl  — one flat message per line (rebuilt into trees here)

Usage:
    # English only -> a fresh JSONL file
    python -m data.oasst_to_chat \
        --input data/dialogue/2023-11-05_oasst2_ready.trees.jsonl \
        --output data/dialogue/oasst_en.jsonl --lang en

    # keep every language, append
    python -m data.oasst_to_chat --input <file> --lang all --append
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# OASST role -> JedAI role
ROLE = {"prompter": "user", "assistant": "assistant"}


def _rank_key(reply: dict) -> tuple:
    """Sort replies best-first: rank 0 wins, un-ranked (None) goes last."""
    rank = reply.get("rank")
    return (rank is None, rank if rank is not None else 1 << 30)


def best_child(node: dict, lang: str | None) -> dict | None:
    """Pick the highest-ranked, non-deleted reply (optionally matching `lang`)."""
    replies = [
        r for r in (node.get("replies") or [])
        if not r.get("deleted") and (lang is None or r.get("lang") == lang)
    ]
    if not replies:
        return None
    replies.sort(key=_rank_key)
    return replies[0]


def walk_best_path(root: dict, lang: str | None) -> list[dict]:
    """Follow the best reply at each step -> a linear list of {role, content}."""
    messages: list[dict] = []
    visited: set[int] = set()
    node = root
    while node is not None:
        node_id = id(node)
        if node_id in visited:
            break
        visited.add(node_id)
        role = ROLE.get(node.get("role"))
        text = (node.get("text") or "").strip()
        if role is None or not text:
            break
        messages.append({"role": role, "content": text})
        node = best_child(node, lang)
    return messages


def is_usable(messages: list[dict]) -> bool:
    """A conversation needs at least one user turn and one assistant turn."""
    has_user = any(m["role"] == "user" for m in messages)
    has_asst = any(m["role"] == "assistant" for m in messages)
    return has_user and has_asst


def iter_roots(path: Path):
    """Yield root prompt nodes, auto-detecting tree vs flat-message layout."""
    with path.open(encoding="utf-8", errors="replace") as fh:
        first_line = None
        first_lineno = 0
        for lineno, line in enumerate(fh, 1):
            stripped = line.strip()
            if stripped:
                first_line = stripped
                first_lineno = lineno
                break
        if first_line is None:
            return

        first = json.loads(first_line)
        if "prompt" in first:  # *.trees.jsonl — stream line-by-line
            if first.get("prompt"):
                yield first["prompt"]
            for lineno, line in enumerate(fh, first_lineno + 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    log.warning(f"{path.name}:{lineno} is not valid JSON, skipping")
                    continue
                prompt = obj.get("prompt")
                if prompt:
                    yield prompt
            return

        # *.messages.jsonl — flat; rebuild parent -> replies links
        messages = [first]
        for lineno, line in enumerate(fh, first_lineno + 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                messages.append(json.loads(stripped))
            except json.JSONDecodeError:
                log.warning(f"{path.name}:{lineno} is not valid JSON, skipping")
                continue

    by_id = {m["message_id"]: m for m in messages if "message_id" in m}
    for m in messages:
        m.setdefault("replies", [])
    roots = []
    for m in messages:
        parent = m.get("parent_id")
        if parent and parent in by_id:
            by_id[parent]["replies"].append(m)
        elif parent is None:
            roots.append(m)
    yield from roots


def convert(input_path: Path, output_path: Path, lang: str | None,
            max_trees: int | None, append: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"

    n_trees = n_written = n_turns = 0
    with open(output_path, mode, encoding="utf-8") as out:
        for root in iter_roots(input_path):
            n_trees += 1
            # Filter whole tree by the root's language when a lang is requested.
            if lang is not None and root.get("lang") != lang:
                continue
            messages = walk_best_path(root, lang)
            if not is_usable(messages):
                continue
            out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            n_written += 1
            n_turns += len(messages)
            if max_trees is not None and n_written >= max_trees:
                break

    verb = "Appended" if append else "Wrote"
    avg = (n_turns / n_written) if n_written else 0
    log.info(f"Scanned {n_trees:,} trees from {input_path.name}")
    log.info(f"{verb} {n_written:,} conversations "
             f"(avg {avg:.1f} turns) -> {output_path}")
    if n_written:
        log.info("Next: python -m training.finetune_chat "
                 f"--base_checkpoint <your base ckpt> --data {output_path}")
    else:
        log.warning("Nothing written. Try --lang all, or check the input file path.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert OASST2 jsonl into JedAI chat format")
    p.add_argument("--input", type=Path, required=True,
                   help="OASST .trees.jsonl or .messages.jsonl file")
    p.add_argument("--output", type=Path, default=Path("data/dialogue/oasst_chat.jsonl"))
    p.add_argument("--lang", default="en",
                   help="Keep only this language code (e.g. en, tl, zh); 'all' = no filter")
    p.add_argument("--max_trees", type=int, default=None, help="Cap conversations written")
    p.add_argument("--append", action="store_true",
                   help="Append to the output file instead of overwriting")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    lang = None if args.lang.lower() == "all" else args.lang
    convert(args.input, args.output, lang, args.max_trees, args.append)
