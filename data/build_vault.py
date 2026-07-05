"""
data/build_vault.py
-------------------
Build an Obsidian "vault" (folder of Markdown notes with [[wikilinks]]) from
the jed-ai dialogue corpus so the coverage of the training / fine-tuning data
can be inspected in Obsidian's graph view.

The graph answers "what's lacking?" visually:

    - Hub notes for every LANGUAGE, TOPIC and SOURCE file.
    - One note per curated conversation, linking to its language + topics +
      source. Thin clusters in the graph = under-covered areas.
    - OASST is counted in aggregate only (it is huge) and shown on the
      dashboard, not exploded into one note per message.
    - A `_Dashboard.md` note with coverage tables and an auto-generated
      "Gaps" section (under-represented languages/topics, malformed files,
      missing target languages).

Counts on the hub notes and dashboard always reflect the FULL corpus; only
the number of per-conversation note *files* is capped (--max-notes-per-source)
so the first run doesn't emit tens of thousands of files.

Usage:
    python -m data.build_vault
    python -m data.build_vault --dialogue_dir data/dialogue --output_dir data/graph_vault
    python -m data.build_vault --no-oasst            # skip the big OASST scan
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------

# ISO code -> display name (extend freely).
LANG_NAMES = {
    "en": "English", "es": "Spanish", "ru": "Russian", "zh": "Chinese",
    "de": "German", "fr": "French", "th": "Thai", "ca": "Catalan",
    "it": "Italian", "ja": "Japanese", "pl": "Polish", "eo": "Esperanto",
    "eu": "Basque", "vi": "Vietnamese", "fi": "Finnish", "pt": "Portuguese",
    "tl": "Tagalog", "fil": "Filipino", "ko": "Korean", "ar": "Arabic",
}

# Languages the chatbot is *meant* to handle well. Used to flag gaps even
# when a language is simply absent from the corpus (count == 0).
TARGET_LANGS = ("en", "tl", "zh")

# Topic / intent tagging. Keyword substrings are matched case-insensitively
# against the full conversation text. Multilingual keywords are welcome --
# add more as the corpus grows.
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Greetings": (
        "hello", "hi there", "good morning", "how are you", "what's up",
        "kamusta", "kumusta", "magandang", "早上好", "你好", "早安",
    ),
    "Food": (
        "eat", "hungry", "pizza", "burger", "sushi", "adobo", "recipe",
        "cook", "kain", "gutom", "粥", "吃", "早餐",
    ),
    "EmotionalSupport": (
        "stressed", "anxious", "depressed", "lonely", "hard time", "troubled",
        "feeling down", "overwhelmed", "i'm sad", "relationship is falling",
    ),
    "Religion": (
        "church", "jesus", "christ", "god", "faith", "prayer", "bible",
        "religion", "diyos", "panginoon",
    ),
    "Coding": (
        "python", "javascript", "function", "code", "compile", "bug",
        "algorithm", "programming", "developer", "videojuego", "desarrollador",
    ),
    "Health": (
        "doctor", "symptom", "medicine", "sick", "pain", "exercise",
        "workout", "sleep", "diet",
    ),
    "SmallTalk": (
        "weather", "weekend", "hobby", "movie", "music", "travel",
        "anong oras", "panahon", "天气",
    ),
    "Work": (
        "job", "boss", "office", "meeting", "deadline", "career",
        "trabaho", "work is stressing",
    ),
    "Pets": ("pet", "cat", "dog", "vacation for a week", "alaga"),
}

UNCATEGORIZED = "Uncategorized"

# ---------------------------------------------------------------------------
# Normalized record
# ---------------------------------------------------------------------------


@dataclass
class Conversation:
    source: str               # friendly source name (note basename)
    lang: str                 # ISO code
    turns: list[tuple[str, str]]  # (role, content)
    topics: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(c for _, c in self.turns)

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def preview(self) -> str:
        first = self.turns[0][1] if self.turns else ""
        first = " ".join(first.split())
        return first[:80]


# ---------------------------------------------------------------------------
# Loose-JSON recovery (the curated files have trailing commas / concatenation)
# ---------------------------------------------------------------------------


def _strip_trailing_commas(text: str) -> str:
    """Remove commas that immediately precede a closing ] or }."""
    return re.sub(r",(\s*[}\]])", r"\1", text)


def load_loose_json(text: str) -> list:
    """Parse possibly-malformed JSON into a flat list of top-level values.

    Tolerates: trailing commas, and multiple concatenated top-level values
    (json's "Extra data" error). Lists are flattened one level so the caller
    always receives a list of conversation-shaped dicts.
    """
    text = _strip_trailing_commas(text).strip()
    decoder = json.JSONDecoder()
    values: list = []
    idx, n = 0, len(text)
    while idx < n:
        while idx < n and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        obj, idx = decoder.raw_decode(text, idx)
        if isinstance(obj, list):
            values.extend(obj)
        else:
            values.append(obj)
    return values


# ---------------------------------------------------------------------------
# Source parsers  ->  yield Conversation
# ---------------------------------------------------------------------------


def parse_chat_txt(path: Path, source: str, lang: str = "en"):
    """conversations.txt: <|user|>/<|assistant|> turns, blank line = new convo."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    blocks = re.split(r"\n[ \t]*\n", text)
    tag_re = re.compile(r"^<\|(user|assistant|system)\|>$")
    for block in blocks:
        turns: list[tuple[str, str]] = []
        role: str | None = None
        buf: list[str] = []
        for line in block.split("\n"):
            m = tag_re.match(line.strip())
            if m:
                if role is not None and buf:
                    turns.append((role, "\n".join(buf).strip()))
                role = m.group(1)
                buf = []
            elif role is not None:
                buf.append(line)
        if role is not None and buf:
            turns.append((role, "\n".join(buf).strip()))
        turns = [(r, c) for r, c in turns if c]
        if turns:
            yield Conversation(source=source, lang=lang, turns=turns)


def _messages_to_turns(messages: list) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "user"
        content = m.get("content") or m.get("text") or m.get("value") or ""
        if isinstance(content, str) and content.strip():
            turns.append((role, content.strip()))
    return turns


def parse_messages_json(path: Path, source: str, lang: str):
    """Curated *_conversations.jsonl files: {messages:[...]} (array or
    concatenated), tolerant of trailing commas."""
    for value in load_loose_json(path.read_text(encoding="utf-8", errors="replace")):
        if isinstance(value, dict) and "messages" in value:
            turns = _messages_to_turns(value["messages"])
            if turns:
                yield Conversation(source=source, lang=lang, turns=turns)


def parse_humor_json(path: Path, source: str, lang: str):
    """tagalog_humor.jsonl: list of {setup, punchline} or {text}/{joke}."""
    for value in load_loose_json(path.read_text(encoding="utf-8", errors="replace")):
        if not isinstance(value, dict):
            continue
        if "messages" in value:
            turns = _messages_to_turns(value["messages"])
        else:
            setup = value.get("setup") or value.get("prompt") or ""
            punch = value.get("punchline") or value.get("response") or value.get("joke") or value.get("text") or ""
            turns = [(r, c.strip()) for r, c in (("user", setup), ("assistant", punch)) if isinstance(c, str) and c.strip()]
        if turns:
            yield Conversation(source=source, lang=lang, turns=turns)


def parse_tree_json(path: Path, source: str, lang: str = "en"):
    """Tree-conversations-english.jsonl: {scenarios:[{prompt:{text,replies}}]}.
    Each root->leaf path becomes one conversation; role alternates by depth."""
    data = load_loose_json(path.read_text(encoding="utf-8", errors="replace"))
    scenarios: list = []
    for value in data:
        if isinstance(value, dict) and "scenarios" in value:
            scenarios.extend(value["scenarios"])
        elif isinstance(value, dict) and ("prompt" in value or "text" in value):
            scenarios.append(value)

    def walk(node: dict, depth: int, path_turns: list[tuple[str, str]]):
        text = (node.get("text") or "").strip()
        role = "user" if depth % 2 == 0 else "assistant"
        turns = path_turns + ([(role, text)] if text else [])
        replies = node.get("replies") or []
        if not replies:
            if turns:
                yield Conversation(source=source, lang=lang, turns=turns)
        else:
            for child in replies:
                yield from walk(child, depth + 1, turns)

    for scenario in scenarios:
        root = scenario.get("prompt") if isinstance(scenario, dict) else None
        if isinstance(root, dict):
            yield from walk(root, 0, [])


# ---------------------------------------------------------------------------
# Topic tagging
# ---------------------------------------------------------------------------


def tag_topics(text: str) -> list[str]:
    low = text.lower()
    hits = [topic for topic, kws in TOPIC_KEYWORDS.items()
            if any(kw in low for kw in kws)]
    return hits or [UNCATEGORIZED]


# ---------------------------------------------------------------------------
# OASST aggregate scan (fast regex, no per-message notes)
# ---------------------------------------------------------------------------


def scan_oasst_langs(path: Path) -> Counter:
    """Count messages per language by streaming a regex (avoids json.loads on
    every line of a multi-hundred-MB file)."""
    lang_re = re.compile(r'"lang":\s*"([a-z-]+)"')
    counts: Counter = Counter()
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = lang_re.search(line)
            if m:
                counts[m.group(1)] += 1
    return counts


# ---------------------------------------------------------------------------
# Vault writing
# ---------------------------------------------------------------------------


def _safe(name: str) -> str:
    """Make a string safe for an Obsidian note basename."""
    return re.sub(r'[\\/:*?"<>|#^\[\]]', "_", name).strip() or "untitled"


def lang_display(code: str) -> str:
    return LANG_NAMES.get(code, code)


def write_note(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def build_vault(
    dialogue_dir: Path,
    output_dir: Path,
    max_notes_per_source: int,
    include_oasst: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # (filename, parser, source_name, lang)
    sources = [
        ("conversations.txt", parse_chat_txt, "conversations", "en"),
        ("tagalog_conversations.jsonl", parse_messages_json, "tagalog_conversations", "tl"),
        ("tagalog_humor.jsonl", parse_humor_json, "tagalog_humor", "tl"),
        ("Chinese_conversations.jsonl", parse_messages_json, "chinese_conversations", "zh"),
        ("Tree-conversations-english.jsonl", parse_tree_json, "tree_english", "en"),
    ]

    lang_conv_counts: Counter = Counter()
    topic_counts: Counter = Counter()
    source_counts: Counter = Counter()
    source_turns: Counter = Counter()
    notes_written: Counter = Counter()
    parse_errors: dict[str, str] = {}
    lang_to_convs: dict[str, list[str]] = defaultdict(list)  # for hub note links
    topic_to_convs: dict[str, list[str]] = defaultdict(list)

    for fname, parser, source, lang in sources:
        path = dialogue_dir / fname
        if not path.exists():
            log.warning("missing source: %s", path)
            continue
        try:
            convs = list(parser(path, source, lang))
        except Exception as exc:  # noqa: BLE001 - record & continue
            parse_errors[fname] = f"{type(exc).__name__}: {exc}"
            log.warning("failed to parse %s: %s", fname, exc)
            continue

        log.info("%s: %d conversation(s)", fname, len(convs))
        for i, conv in enumerate(convs):
            conv.topics = tag_topics(conv.text)
            lang_conv_counts[conv.lang] += 1
            source_counts[source] += 1
            source_turns[source] += conv.n_turns
            for t in conv.topics:
                topic_counts[t] += 1

            # Cap the number of note *files*, but keep counts above honest.
            if notes_written[source] >= max_notes_per_source:
                continue
            note_name = f"{source}-{i:05d}"
            notes_written[source] += 1
            lang_to_convs[conv.lang].append(note_name)
            for t in conv.topics:
                topic_to_convs[t].append(note_name)
            _write_conv_note(output_dir, note_name, conv)

    oasst_langs: Counter = Counter()
    if include_oasst:
        oasst_path = dialogue_dir / "2023-11-05_oasst2_ready.messages.jsonl"
        if oasst_path.exists():
            log.info("scanning OASST languages (aggregate only)...")
            oasst_langs = scan_oasst_langs(oasst_path)
        else:
            log.warning("OASST file not found, skipping aggregate: %s", oasst_path)

    # ---- hub notes ----------------------------------------------------
    all_langs = set(lang_conv_counts) | set(oasst_langs) | set(TARGET_LANGS)
    for code in sorted(all_langs):
        _write_lang_note(output_dir, code, lang_conv_counts.get(code, 0),
                         oasst_langs.get(code, 0), lang_to_convs.get(code, []))
    for topic in sorted(set(topic_counts) | set(TOPIC_KEYWORDS)):
        _write_topic_note(output_dir, topic, topic_counts.get(topic, 0),
                          topic_to_convs.get(topic, []))
    for source in sorted(set(source_counts) | {s for _, _, s, _ in sources}):
        _write_source_note(output_dir, source, source_counts.get(source, 0),
                           source_turns.get(source, 0), notes_written.get(source, 0))

    _write_dashboard(
        output_dir, lang_conv_counts, oasst_langs, topic_counts,
        source_counts, source_turns, parse_errors, max_notes_per_source,
    )

    total_notes = sum(notes_written.values())
    log.info("Vault written to %s (%d conversation notes + hubs + dashboard)",
             output_dir, total_notes)


def _write_conv_note(out: Path, name: str, conv: Conversation) -> None:
    tags = [f"lang/{conv.lang}"] + [f"topic/{t.lower()}" for t in conv.topics]
    links = [f"[[{lang_display(conv.lang)}]]", f"[[src-{conv.source}]]"]
    links += [f"[[{t}]]" for t in conv.topics]
    lines = [
        "---",
        f"tags: [{', '.join(tags)}]",
        f"lang: {conv.lang}",
        f"source: {conv.source}",
        f"turns: {conv.n_turns}",
        "---",
        f"# {conv.preview or name}",
        "",
        "links: " + " ".join(links),
        "",
        "## Transcript",
        "",
    ]
    for role, content in conv.turns:
        lines.append(f"**{role}:** {content}")
        lines.append("")
    write_note(out / "conv" / f"{_safe(name)}.md", "\n".join(lines))


def _write_lang_note(out: Path, code: str, curated: int, oasst: int,
                     conv_notes: list[str]) -> None:
    name = lang_display(code)
    target = " ⭐ (target language)" if code in TARGET_LANGS else ""
    lines = [
        "---",
        f"tags: [hub/lang, lang/{code}]",
        "---",
        f"# {name}{target}",
        "",
        f"- ISO code: `{code}`",
        f"- Curated conversations: **{curated}**",
        f"- OASST messages: **{oasst}**",
        "",
    ]
    if conv_notes:
        lines.append("## Linked conversations")
        lines += [f"- [[{_safe(n)}]]" for n in conv_notes[:200]]
        if len(conv_notes) > 200:
            lines.append(f"- … and {len(conv_notes) - 200} more")
    write_note(out / "lang" / f"{_safe(name)}.md", "\n".join(lines))


def _write_topic_note(out: Path, topic: str, count: int,
                      conv_notes: list[str]) -> None:
    lines = [
        "---",
        f"tags: [hub/topic, topic/{topic.lower()}]",
        "---",
        f"# {topic}",
        "",
        f"- Conversations touching this topic: **{count}**",
        "",
    ]
    if conv_notes:
        lines.append("## Linked conversations")
        lines += [f"- [[{_safe(n)}]]" for n in conv_notes[:200]]
        if len(conv_notes) > 200:
            lines.append(f"- … and {len(conv_notes) - 200} more")
    write_note(out / "topic" / f"{_safe(topic)}.md", "\n".join(lines))


def _write_source_note(out: Path, source: str, convs: int, turns: int,
                       notes: int) -> None:
    lines = [
        "---",
        f"tags: [hub/source, source/{source}]",
        "---",
        f"# src-{source}",
        "",
        f"- Conversations: **{convs}**",
        f"- Total turns: **{turns}**",
        f"- Notes emitted: **{notes}**" + (" (capped)" if notes < convs else ""),
        "",
    ]
    write_note(out / "source" / f"src-{_safe(source)}.md", "\n".join(lines))


def _bar(n: int, peak: int, width: int = 24) -> str:
    if peak <= 0:
        return ""
    filled = round(width * n / peak)
    return "█" * filled + "·" * (width - filled)


def _write_dashboard(
    out: Path,
    lang_curated: Counter,
    oasst: Counter,
    topics: Counter,
    sources: Counter,
    source_turns: Counter,
    parse_errors: dict[str, str],
    cap: int,
) -> None:
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 📊 jed-ai Data Coverage Dashboard",
        "",
        f"_Generated {now}. Open the graph view (Ctrl/Cmd+G) and color groups by_",
        "`tag:#hub/lang`, `tag:#hub/topic`, `tag:#hub/source` _to read coverage at a glance._",
        "",
        "## Languages",
        "",
        "| Language | Code | Curated convs | OASST msgs | Curated coverage |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    peak_lang = max([*lang_curated.values(), 1])
    all_langs = sorted(set(lang_curated) | set(oasst) | set(TARGET_LANGS),
                       key=lambda c: (-lang_curated.get(c, 0), c))
    for code in all_langs:
        cur = lang_curated.get(code, 0)
        star = " ⭐" if code in TARGET_LANGS else ""
        lines.append(
            f"| [[{lang_display(code)}]]{star} | `{code}` | {cur} | "
            f"{oasst.get(code, 0)} | {_bar(cur, peak_lang)} |"
        )

    lines += ["", "## Topics (curated conversations)", "",
              "| Topic | Count | Coverage |", "| --- | ---: | --- |"]
    peak_topic = max([*topics.values(), 1])
    for topic, cnt in topics.most_common():
        lines.append(f"| [[{topic}]] | {cnt} | {_bar(cnt, peak_topic)} |")

    lines += ["", "## Sources", "",
              "| Source | Conversations | Turns |", "| --- | ---: | ---: |"]
    for source, cnt in sources.most_common():
        lines.append(f"| [[src-{source}]] | {cnt} | {source_turns.get(source, 0)} |")

    # ---- Gaps -------------------------------------------------------------
    gaps: list[str] = []
    for code in TARGET_LANGS:
        cur = lang_curated.get(code, 0)
        if cur == 0:
            gaps.append(f"**{lang_display(code)}** (`{code}`) is a target language but has **0** curated conversations.")
        elif cur < 0.05 * peak_lang:
            gaps.append(f"**{lang_display(code)}** (`{code}`) is severely under-covered: {cur} vs {peak_lang} for the top language.")
    for code, cur in lang_curated.items():
        if code not in TARGET_LANGS and 0 < cur < 0.03 * peak_lang:
            gaps.append(f"Low-resource language **{lang_display(code)}** (`{code}`): only {cur} curated convs.")
    if topics.get(UNCATEGORIZED, 0) > 0.3 * sum(topics.values() or [1]):
        gaps.append(f"**{topics[UNCATEGORIZED]}** conversations are *Uncategorized* — extend `TOPIC_KEYWORDS` so the topic map is meaningful.")
    for topic in TOPIC_KEYWORDS:
        if topics.get(topic, 0) == 0:
            gaps.append(f"Topic **{topic}** has no matching conversations — either missing data or keywords need tuning.")
    for fname, err in parse_errors.items():
        gaps.append(f"⚠️ Source `{fname}` failed to parse and contributed nothing: {err}")

    lines += ["", "## ⚠️ Gaps (auto-detected)", ""]
    lines += [f"- {g}" for g in gaps] or ["- None detected 🎉"]

    lines += [
        "", "---",
        f"_Per-conversation note files are capped at {cap}/source; counts above reflect the full corpus._",
    ]
    write_note(out / "_Dashboard.md", "\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build an Obsidian coverage vault for jed-ai dialogue data")
    p.add_argument("--dialogue_dir", type=Path, default=Path("data/dialogue"))
    p.add_argument("--output_dir", type=Path, default=Path("data/graph_vault"))
    p.add_argument("--max-notes-per-source", type=int, default=800,
                   help="Cap on per-conversation note files per source (counts stay full)")
    p.add_argument("--no-oasst", dest="include_oasst", action="store_false",
                   help="Skip the (slow) aggregate scan of the OASST file")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_vault(
        dialogue_dir=args.dialogue_dir,
        output_dir=args.output_dir,
        max_notes_per_source=args.max_notes_per_source,
        include_oasst=args.include_oasst,
    )
