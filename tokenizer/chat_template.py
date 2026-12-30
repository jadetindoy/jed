"""
tokenizer/chat_template.py
--------------------------
THE single source of truth for JedAI's chat format.

The OASST converter, the fine-tune dataset, and the interactive chat loop all
import from here, so the model sees the EXACT same structure at training time
and at inference time. Any drift between the two is a classic cause of broken /
scripted replies, so the format lives in exactly one place.

Canonical format (one conversation, possibly multi-turn)
--------------------------------------------------------
    <|user|>
    {user turn 1}
    <|assistant|>
    {assistant turn 1}<eos>
    <|user|>
    {user turn 2}
    <|assistant|>
    {assistant turn 2}<eos>

Design choices (and why):
  * <eos> terminates EVERY assistant turn -> the model learns to stop cleanly
    instead of rambling into a fake next turn.
  * NO <bos>: pretraining (data/tokenize_dataset.py) separates documents with
    <eos> and never emits <bos>, so we match that convention exactly.
  * Loss is computed ONLY on assistant tokens (including the closing <eos>);
    user turns and the role markers themselves are masked to `ignore_id`.
  * Roles are limited to "user" / "assistant" — the two special tokens the
    tokenizer actually has. A "system" persona would need a new <|system|>
    special token (a deliberate tokenizer + embedding change, not done here).

Storage: conversations are stored as JSONL, one per line:
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}
This keeps the *data* separate from the *format*: assistant replies that
contain blank lines, lists or code can't collide with any text delimiter.
The legacy flat-.txt layout (markers + a single trailing <eos>) is still
readable for backward compatibility.
"""

import json
from pathlib import Path
from typing import Iterator, Optional, Union

from tokenizers import Tokenizer

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
EOS = "<eos>"

# Default label value for masked (non-assistant) positions. Must equal the
# model's pad_token_id, because model.forward uses ignore_index=pad_token_id.
DEFAULT_IGNORE_ID = 0

Message = dict  # {"role": "user" | "assistant", "content": str}


# ---------------------------------------------------------------------------
# Rendering (messages -> text)
# ---------------------------------------------------------------------------

def render(messages: list[Message]) -> str:
    """Render a conversation to the canonical training string."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"{USER}\n{content}")
        elif role == "assistant":
            parts.append(f"{ASSISTANT}\n{content}{EOS}")
    return "\n".join(parts)


def build_prompt(user: str, history: Optional[list[Message]] = None) -> str:
    """
    Exact string to feed at inference so the model produces ONE assistant reply.

    Opens the assistant turn but does not close it — the model fills it in and
    is expected to emit <eos> to stop.
    """
    messages = list(history or [])
    messages.append({"role": "user", "content": user})
    return render(messages) + f"\n{ASSISTANT}\n"


# ---------------------------------------------------------------------------
# Encoding (messages -> token ids + assistant-masked labels)
# ---------------------------------------------------------------------------

def encode_for_training(
    messages: list[Message],
    tokenizer: Tokenizer,
    max_seq_len: int,
    ignore_id: int = DEFAULT_IGNORE_ID,
) -> tuple[list[int], list[int]]:
    """
    Tokenize a conversation into (input_ids, labels), with the loss masked to
    assistant tokens only. Every non-assistant position is set to `ignore_id`.
    """
    user_id = tokenizer.token_to_id(USER)
    asst_id = tokenizer.token_to_id(ASSISTANT)
    eos_id = tokenizer.token_to_id(EOS)
    if None in (user_id, asst_id, eos_id):
        raise ValueError(
            "Tokenizer is missing <|user|>/<|assistant|>/<eos> special tokens."
        )

    ids = tokenizer.encode(render(messages)).ids[:max_seq_len]
    labels = [ignore_id] * len(ids)
    in_assistant = False
    for i, tok in enumerate(ids):
        if tok == asst_id:
            in_assistant = True   # the marker itself stays masked
            continue
        if tok == user_id:
            in_assistant = False  # the marker itself stays masked
            continue
        if in_assistant:
            labels[i] = tok        # train on this assistant token (incl. <eos>)
            if tok == eos_id:
                in_assistant = False
    return ids, labels


# ---------------------------------------------------------------------------
# Loading (file -> conversations), auto-detecting JSONL vs legacy .txt
# ---------------------------------------------------------------------------

def parse_text_block(block: str) -> list[Message]:
    """Parse one legacy flat-.txt conversation block into a messages list."""
    messages: list[Message] = []
    role: Optional[str] = None
    buf: list[str] = []

    def flush() -> None:
        if role and buf:
            content = "\n".join(buf).strip()
            if content:
                messages.append({"role": role, "content": content})

    for line in block.splitlines():
        stripped = line.strip()
        if stripped == USER:
            flush(); role, buf = "user", []
        elif stripped == ASSISTANT:
            flush(); role, buf = "assistant", []
        else:
            buf.append(line)
    flush()
    return messages


def iter_conversations(path: Union[str, Path]) -> Iterator[list[Message]]:
    """
    Yield conversations (as messages lists) from a data file or directory.

    If a directory is passed, recursively scans all files in alphabetical order.
    `.jsonl` -> one {"messages": [...]} object per line, a JSON array, or concatenated JSON.
    anything else -> legacy flat text: split on <eos>, parse the markers.
    """
    path = Path(path)
    if path.is_dir():
        for sub_path in sorted(path.rglob("*")):
            if sub_path.is_file() and not sub_path.name.startswith("."):
                yield from iter_conversations(sub_path)
        return

    text = path.read_text(encoding="utf-8", errors="replace")

    if path.suffix == ".jsonl":
        # 0. Try parsing as a scenario tree
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "scenarios" in data:
                def walk_tree_scenario(node: dict, path_list: list[dict], is_user: bool) -> list[list[dict]]:
                    text_val = node.get("text")
                    if not text_val:
                        return []
                    role = "user" if is_user else "assistant"
                    current_path = path_list + [{"role": role, "content": text_val}]
                    replies = node.get("replies") or []
                    if not replies:
                        return [current_path]
                    results = []
                    for reply in replies:
                        results.extend(walk_tree_scenario(reply, current_path, not is_user))
                    return results

                for scenario in data["scenarios"]:
                    prompt = scenario.get("prompt")
                    if prompt:
                        for conv in walk_tree_scenario(prompt, [], is_user=True):
                            if any(m.get("role") == "assistant" for m in conv):
                                yield conv
                return
        except json.JSONDecodeError:
            pass

        # 1. Try parsing the whole file as a single JSON array
        stripped = text.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                data = json.loads(stripped)
                if isinstance(data, list):
                    for obj in data:
                        if not isinstance(obj, dict):
                            continue
                        messages = obj.get("messages") or []
                        if any(m.get("role") == "assistant" for m in messages):
                            yield messages
                    return
            except json.JSONDecodeError:
                pass

        # 2. Try raw_decode for concatenated/multi-line JSON values (with error recovery)
        decoder = json.JSONDecoder()
        pos = 0
        conversations = []
        while pos < len(text):
            # Skip leading whitespace
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text):
                break
            try:
                obj, new_pos = decoder.raw_decode(text, pos)
                if isinstance(obj, dict):
                    messages = obj.get("messages") or []
                    if any(m.get("role") == "assistant" for m in messages):
                        conversations.append(messages)
                pos = new_pos
            except json.JSONDecodeError:
                # Attempt recovery by skipping to the next object start
                next_brace = text.find("{", pos + 1)
                if next_brace == -1:
                    break
                pos = next_brace

        if conversations:
            yield from conversations
            return

        # 3. Fallback to line-by-line parsing
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            messages = obj.get("messages") or []
            if any(m.get("role") == "assistant" for m in messages):
                yield messages
    else:
        for block in text.split(EOS):
            block = block.strip()
            if not block:
                continue
            messages = parse_text_block(block)
            if any(m.get("role") == "assistant" for m in messages):
                yield messages
