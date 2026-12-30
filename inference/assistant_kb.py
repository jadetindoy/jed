"""
inference/assistant_kb.py
-------------------------
Lightweight, zero-dependency local knowledge, session memory, multilingual
grounding, and quality-gate layer for JedAI.

Designed specifically to make a compact ~50M Transformer feel genuinely smart
and trustworthy inside JED OS:
  1. Live OS context + multi-turn user-fact memory ("My name is Jade" -> "What is my name?")
  2. Built-in JED OS + developer reference cards, each with a concise answer AND
     a deeper `more` section so follow-ups ("Tell me more", "Give an example") work.
  3. Stemmed / multilingual retrieval over curated dialogues (Bisaya, Tagalog,
     Chinese, English) + optional custom --kb markdown/text docs.
  4. Calibrated hallucination & language-mismatch gate so the 50M model never
     confidently outputs off-distribution gibberish.
"""

from __future__ import annotations

import logging
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from tokenizer.chat_template import iter_conversations

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "it", "this", "that",
    "and", "or", "but", "if", "do", "does", "did", "can", "could", "would",
    "should", "i", "me", "my", "you", "your", "we", "our", "they", "their",
    "please", "tell", "about", "what", "how", "why", "where", "when", "who",
    "here", "there", "go", "get", "make", "give", "some", "any", "into",
})

_BISAYA_HINTS = frozenset({
    "kumusta", "maayong", "unsa", "unsay", "gikapoy", "kapoy", "kaayo", "karon",
    "nimo", "nako", "imo", "imong", "ako", "ko", "ka", "salamat", "amping",
    "buntag", "hapon", "gabii", "adlaw", "pwede", "nalipay", "tabang", "asa",
    "ngalan", "gibuhat", "nikaon", "busog", "bitaw", "gyud", "pud", "ra",
})
_TAGALOG_HINTS = frozenset({
    "kamusta", "magandang", "umaga", "tanghali", "gabi", "pagod", "trabaho",
    "gutom", "nagugutom", "salamat", "tulong", "paano", "saan", "ano", "sino",
    "mabuti", "naman", "araw", "kumain", "gusto", "naging", "mahal", "po",
})


def _stem(w: str) -> str:
    """Lightweight stemmer for English + common Bisaya/Tagalog verb prefixes."""
    if not w or ("\u4e00" <= w[0] <= "\u9fff"):
        return w
    # Bisaya/Tagalog common prefixes
    for pre in ("gika", "naka", "maka", "nag", "mag", "gi"):
        if len(w) >= len(pre) + 4 and w.startswith(pre):
            w = w[len(pre):]
            break
    # English suffixes
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es") and not w.endswith(("ses", "xes")):
        w = w[:-1]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "os")):
        w = w[:-1]
    return w


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str, drop_stop: bool = False, stem: bool = True) -> list[str]:
    low = text.lower()
    raw = _WORD_RE.findall(low)
    words = []
    for w in raw:
        if drop_stop and w in _STOPWORDS:
            continue
        words.append(_stem(w) if stem else w)
    if not words and raw:
        words = [_stem(w) if stem else w for w in raw]
    # Add CJK bigrams for phrase matching in Chinese
    cjk = [w for w in raw if "\u4e00" <= w <= "\u9fff"]
    bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return words + bigrams


def detect_language(text: str) -> str:
    """Return 'zh', 'ceb', 'tl', or 'en'."""
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    toks = set(re.findall(r"[a-z]+", text.lower()))
    ceb = len(toks & _BISAYA_HINTS)
    tl = len(toks & _TAGALOG_HINTS)
    if ceb >= 2 and ceb >= tl:
        return "ceb"
    if tl >= 2 and tl > ceb:
        return "tl"
    if ceb == 1 and len(toks) <= 3:
        return "ceb"
    if tl == 1 and len(toks) <= 3:
        return "tl"
    return "en"


@dataclass
class KBMatch:
    answer: str
    score: float
    kind: str       # "os_kb" | "dev_kb" | "dialogue" | "doc_kb" | "memory" | "context"
    title: str = ""
    more: str = ""


@dataclass
class _KBEntry:
    title: str
    query_text: str
    answer: str
    kind: str
    more: str = ""
    prev_assistant: str = ""
    exact_key: str = ""
    vec: dict[str, float] | None = None
    norm: float = 0.0


# ---------------------------------------------------------------------------
# Built-in JED OS Knowledge Cards (with `more` for "Tell me more" follow-ups)
# ---------------------------------------------------------------------------

BUILTIN_JEDOS_CARDS: list[tuple[str, str, str, str]] = [
    (
        "JED OS Overview",
        "what is jed os doldollo operating system architecture kernel features",
        "JED OS (Doldollo) is a bare-metal x86_64 operating system written in C and Assembly "
        "(with Rust JEDUI apps). It features preemptive SMP multitasking across multiple CPU cores, "
        "a metadata-journaled FAT32 virtual filesystem (/home, /disk, /apps, /assets), a composited "
        "GUI desktop with Aero and dark/light themes, native POSIX apps, JWCL for Windows x64 apps, "
        "JACL for Android apps, and built-in JedAI assistance.",
        "Under the hood, JED OS enforces a strict ring-0 parser boundary: untrusted parsers (images, "
        "media codecs, HTTP/TLS, JSON, and the C compiler) run inside sandboxed ring-3 helpers "
        "(/apps/imgdec.elf, /apps/netsvc.elf, /apps/avdec.elf, /apps/appdec.elf). User apps run "
        "with POSIX libc (jedlibc/musl) or JEDUI over the display server (`gui=user`).",
    ),
    (
        "JedAI Capabilities",
        "what can jedai do capabilities features model size neural network how do you work",
        "JedAI combines two layers:\n"
        "- On-device JED OS skills (instant & offline): launch/focus/close/tile windows, read & search "
        "files, create notes, inspect clipboard, control volume/brightness/Wi-Fi/DND/themes, timers, "
        "world time, calculator & unit/base conversions, system diagnostics, and local security explanations.\n"
        "- JedAI host intelligence (~50M Transformer + local KB): multi-turn chat in English, Bisaya, "
        "Tagalog, and Chinese, JED OS & coding references, session memory, and optional Guarded self-consistency.",
        "You can toggle Guard mode in the top-right header when you want JedAI to sample multiple "
        "independent answers and verify consistency before replying. You can also launch the host "
        "server with `--kb <folder>` to make your own Markdown/text notes searchable offline.",
    ),
    (
        "JEDOS IDE & Coding Agent",
        "jedos ide code editor compile c programming how to code in c write c program ai coding agent ctrl shift a",
        "JEDOS IDE is the built-in code editor and C compiler workspace on JED OS.\n"
        "- Launch it with \"open ide\" or from the desktop.\n"
        "- Write, build, and run C programs directly with inline Problems diagnostics.\n"
        "- Press Ctrl+Shift+P for the Command Palette.\n"
        "- Press Ctrl+Shift+A to open the IDE AI coding agent (supports OpenAI, Anthropic, Gemini, "
        "OpenRouter, and local Ollama endpoints saved in /home/user/.jedide/ai.cfg).",
        "The IDE coding agent runs a full read/search/edit/build/run tool loop: every edit lands in "
        "your open editor buffer as a single Ctrl+Z undoable step, and writes or builds ask for your "
        "approval unless you enable auto-approve.",
    ),
    (
        "Terminal & Commands",
        "terminal shell jedshell commands cli ls cat cd ask neofetch help command line",
        "JED OS Terminal (jedshell) supports standard commands like `ls`, `cd`, `cat`, `mkdir`, `cp`, "
        "`mv`, `rm`, `ps`, `free`, `uname`, `neofetch`, `open <app|file>`, and `ask <question>` to "
        "query JedAI right from the shell.",
        "Desktop-launched GUI apps send their stdout/stderr to `/dev/klog` (viewable in Computer "
        "Management > Event log) rather than cluttering your Terminal console. Programs started "
        "directly inside Terminal keep the console attached.",
    ),
    (
        "Windows Apps (JWCL)",
        "jwcl run windows exe programs installers setup wine compatibility how can i run a windows program",
        "JWCL is JED OS's Windows x64 compatibility layer.\n"
        "- Install supported 64-bit Windows installers (7z, NSIS, ZIP, CAB, RAR) using `jwcl-run --install <installer>`.\n"
        "- Payloads unpack safely to `C:\\Program Files` without executing untrusted installer code, "
        "and installed apps automatically appear in your Start Menu and Desktop.\n"
        "- 32-bit Windows binaries (WoW64) and MSI/Inno/WiX installers are not supported.",
        "JWCL translates Win32 APIs (KERNEL32, USER32, GDI32, WS2_32, etc.) onto JED OS native "
        "syscalls and windows (`jedui_client`). Child processes spawn via `SYS_SPAWN` with "
        "inheritable handles preserved rather than `fork()`, avoiding copy-on-write stack corruption.",
    ),
    (
        "Android Apps (JACL)",
        "jacl android apk apps mono dex vm does this os run android apps",
        "JACL runs Android apps on MONO using a custom DEX virtual machine with unmodified AOSP "
        "Android 9 libcore and framework libraries.\n"
        "- TLS certificate validation stays in Java via Conscrypt.\n"
        "- System calls go through an explicit allow-list (`bionic_syscall`).",
        "Each Android app runs its own in-process services (cross-process Binder is not used), and "
        "thread IDs map to MONO task IDs cleanly.",
    ),
    (
        "Wave Web Browser",
        "wave browser internet web pages devtools f12 f2 surf web",
        "Wave is the JED OS web browser.\n"
        "- Page processes run in a strict sandbox with zero direct network access (fetches are "
        "brokered safely through Wave).\n"
        "- Press F2 to open DevTools; F12 passes through to web pages.",
        "Images and media loaded by Wave are decoded out-of-process in sandboxed ring-3 helpers, "
        "so a malformed web asset cannot compromise the kernel.",
    ),
    (
        "Security Guard & Privacy",
        "security guard firewall sandbox privacy warnings audit log ring 0 safe protection",
        "JED OS protects the system with per-process sandboxes, a stateful TCP/UDP firewall, and Security Guard.\n"
        "- Untrusted parsers run in isolated ring-3 helpers (`/apps/imgdec.elf`, `/apps/netsvc.elf`, "
        "`/apps/avdec.elf`, `/apps/appdec.elf`).\n"
        "- Security warnings are always explained locally and read-only — they are never sent to a remote model.\n"
        "- Ask \"security warnings\" or open Settings > Privacy & security.",
        "Every sandbox denial is recorded in the kernel-only audit log (`/disk/security`), which "
        "ring-3 apps cannot modify or delete. Privileged actions from ring-3 apps go through the "
        "explicit admin consent prompt (`SYS_ADMIN_ACTION`).",
    ),
    (
        "Files, Home Folder & Trash",
        "files folder home directory trash deleted files where do deleted files go delete restore fat32 journal storage",
        "User files live under `/home/<username>` (aliased via `/home/user`) and persistent storage "
        "uses a metadata-journaled FAT32 filesystem at `/disk`.\n"
        "- Deleted user files move to **Trash** so you can recover them instead of losing data immediately.\n"
        "- Ask me \"list files\", \"find <name>\", \"read <file>\", or \"create note <title>: <text>\".",
        "FAT32 metadata writes are protected by an ordered journal (`JEDJRNL.SYS`) so sudden power "
        "loss replays cleanly instead of corrupting directories, and free space is tracked in an "
        "instant cached counter without scanning the whole disk.",
    ),
    (
        "Window Management & Shortcuts",
        "window management snap tile fullscreen shortcuts keyboard f11 desktop dock",
        "JED OS Window Manager supports floating, snapped, tiled, cascaded, and fullscreen windows.\n"
        "- Press F11 to toggle fullscreen on the focused window.\n"
        "- Ask me \"list open windows\", \"switch to <app>\", \"minimize <app>\", \"maximize <app>\", "
        "\"close <app>\", \"tile windows\", or \"cascade windows\".",
        "You can also chain window & device commands in one message, like \"open terminal and tile "
        "windows\" or \"dark mode and volume 30\".",
    ),
    (
        "Themes & Personalization",
        "themes dark mode light mode aero doldollo wallpaper personalization accent color screen bright",
        "JED OS includes multiple built-in themes: Aero, JED OS (light), Win11 Dark, Win11 Light, "
        "Doldollo, Harmony, Plasma, Gold, Evolution, and Win2000.\n"
        "- Say \"dark mode\", \"light mode\", \"aero theme\", \"doldollo theme\", or \"dimmer\" to adjust instantly.\n"
        "- Open Settings > Personalization for wallpapers and accent colors.",
        "When you lower brightness or switch to dark mode from chat, JED OS saves your theme "
        "preference automatically so it persists across restarts.",
    ),
    (
        "SMP & Multi-Core Performance",
        "smp multi core cpu processor nosmp single core boot options performance slow",
        "JED OS boots with SMP multi-core enabled by default across available CPUs.\n"
        "- Ask \"system status\" or \"check cpu\" to inspect live load and task count.\n"
        "- For single-core troubleshooting, choose \"Single core\" in GRUB or toggle \"Use one processor\" in Settings.",
        "JED OS uses IDE bus-master DMA and contiguous FAT32 sector runs so large file saves don't "
        "stall timer ticks or freeze the desktop.",
    ),
]

# ---------------------------------------------------------------------------
# Built-in Developer & Everyday Reference Pack (useful offline companion)
# ---------------------------------------------------------------------------

BUILTIN_DEV_CARDS: list[tuple[str, str, str, str]] = [
    (
        "Hello World in C",
        "write a hello world in c example program printf main",
        "Here is a minimal Hello World program in C:\n"
        "```\n"
        "#include <stdio.h>\n\n"
        "int main(void) {\n"
        "    printf(\"Hello, JED OS!\\n\");\n"
        "    return 0;\n"
        "}\n"
        "```\n"
        "You can paste this into JEDOS IDE and build/run it directly.",
        "To compile from a standard GCC shell: `gcc -Wall -Wextra -O2 hello.c -o hello && ./hello`. "
        "Inside JEDOS IDE, open a `.c` file and press Build/Run from the toolbar or Command Palette.",
    ),
    (
        "Hello World in Python",
        "write a hello world in python example script print",
        "Here is Hello World in Python:\n"
        "```\n"
        "def main():\n"
        "    print(\"Hello, JED OS!\")\n\n"
        "if __name__ == \"__main__\":\n"
        "    main()\n"
        "```",
        "Wrapping startup code in `if __name__ == \"__main__\":` lets you import functions from the "
        "same file later without running `main()` as a side effect.",
    ),
    (
        "Recursion Explained Simply",
        "explain recursion simply what is recursion recursive function base case",
        "Recursion is when a function solves a problem by calling itself on a smaller version of the "
        "same problem until it hits a **base case** that stops the chain.\n"
        "```\n"
        "int factorial(int n) {\n"
        "    if (n <= 1) return 1;        // base case\n"
        "    return n * factorial(n - 1); // recursive step\n"
        "}\n"
        "```\n"
        "Without a base case, recursion repeats forever and overflows the call stack.",
        "Every recursive call pushes a frame onto the stack. If recursion is very deep (thousands of "
        "levels), convert it to a loop (`for`/`while`) or an explicit heap stack so you don't overflow "
        "a fixed kernel or thread stack.",
    ),
    (
        "Pointers in C",
        "explain pointers in c what is a pointer dereference address memory",
        "A pointer in C is a variable that stores the **memory address** of another value.\n"
        "```\n"
        "int x = 42;\n"
        "int *p = &x;   // &x gets the address of x\n"
        "*p = 99;       // *p modifies x through the pointer\n"
        "```\n"
        "Always check pointers for `NULL` before dereferencing and never return a pointer to a local stack variable.",
        "Common pointer pitfalls: use-after-free (reading memory after `free()`), buffer overflow "
        "(walking past array bounds), and uninitialized pointers. Compiling with `-Wall -Wextra` and "
        "testing under `-fsanitize=address,undefined` catches most of these immediately.",
    ),
    (
        "TCP vs UDP",
        "difference between tcp and udp networking protocol packets",
        "- **TCP** is connection-oriented and reliable: it performs a 3-way handshake, guarantees "
        "in-order delivery, and retransmits lost packets (used for HTTP, SSH, file transfers).\n"
        "- **UDP** is connectionless and lightweight: it sends individual datagrams with no retry "
        "or ordering guarantee, giving lower latency (used for DNS, gaming, live voice/video).",
        "If you need every byte intact in order, pick TCP. If late data is useless (like a live "
        "audio frame from 500 ms ago), UDP avoids head-of-line blocking.",
    ),
    (
        "Git Basics",
        "git commands commit push pull branch status diff basics",
        "Everyday Git commands:\n"
        "- `git status` — see modified and staged files\n"
        "- `git diff` — inspect unstaged changes\n"
        "- `git add <file>` & `git commit -m \"message\"` — save a snapshot\n"
        "- `git switch -c <branch>` — create and switch to a new branch\n"
        "- `git pull` / `git push` — sync with a remote repository",
        "Keep commits small and focused on one logical change so `git bisect` and code review stay "
        "easy. Use `git log --oneline -n 10` for a compact history view.",
    ),
    (
        "Productivity Tips",
        "productivity tips focus work study time management get things done",
        "Three practical productivity habits that actually stick:\n"
        "1. Pick **one top outcome** before opening chat or email, and finish a first pass on it first.\n"
        "2. Work in focused **25–45 minute blocks** with Do Not Disturb on (say \"dnd on\" and \"set a timer for 25 minutes\").\n"
        "3. Capture distracting ideas in a quick note (\"create note idea: ...\") instead of context-switching.",
        "When a task feels overwhelming, shrink the first step to something taking under 2 minutes "
        "(e.g., opening the file and writing 3 bullet points) — starting is usually the hardest part.",
    ),
]

# Everyday multilingual quick replies (handles short/variant greetings & empathy in target languages)
BUILTIN_MULTILINGUAL_CARDS: list[tuple[str, str, str, str]] = [
    ("Chinese Greeting", "你好 嗨 哈喽 您好", "你好！我是 JedAI，JED OS 的智能助手。今天有什么我可以帮你的？", ""),
    ("Chinese Tired", "我今天很累 好累 累死了 工作很累", "辛苦了！今天一定忙坏了。先喝口水休息一会儿吧，想聊聊发生了什么吗？", ""),
    ("Chinese Thanks", "谢谢 感谢 多谢", "不客气！随时告诉我还需要什么帮助。", ""),
    ("Chinese Who", "你是谁 你叫什么名字", "我是 JedAI，由 Jade Tindoy 为 JED OS 打造的内置助手。我可以帮你控制桌面、查文件、做计算，也可以陪你聊天。", ""),
    ("Bisaya Tired", "gikapoy ko kapoy kaayo karon trabaho", "Kasabot ko, lisod gyud kung kapoy kaayo. Pahulay sa gamay ug inom og tubig kung mahimo. Unsa may nakapapoy nimo karon?", ""),
    ("Bisaya Greeting", "kumusta ka musta na maayong adlaw", "Maayo ra ko, salamat! Ikaw, kumusta man imong adlaw karon?", ""),
    ("Bisaya Thanks", "salamat daghang salamat", "Walay sapayan! Sulti lang kung naa pa koy ikatabang nimo.", ""),
    ("Tagalog Greeting", "magandang umaga hapon gabi kamusta ka", "Magandang araw! Mabuti naman ako, salamat. Kumusta ka ngayon at paano ako makakatulong?", ""),
    ("Tagalog Tired", "pagod na pagod ako sa trabaho nakakapagod", "Mukhang naging mabigat ang araw mo. Pahinga ka muna kahit saglit at uminom ng tubig. Gusto mo bang ikuwento kung ano ang nangyari?", ""),
    ("Tagalog Thanks", "maraming salamat salamat po", "Walang anuman! Sabihin mo lang kung may kailangan ka pa.", ""),
]

_CASUAL_EN_GREETINGS = frozenset({
    "hey there", "hey there how is it going", "how is it going", "hows it going",
    "how are you doing", "how are you doing today", "whats up", "what is up", "sup",
})

_JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs. (Say \"dark mode\" if you want to switch!)",
    "A SQL query walks into a bar, walks up to two tables, and asks: \"Can I join you?\"",
    "Why was the C pointer always stressed? Because it never knew if it was pointing at something valid or just `NULL`.",
    "There are 10 kinds of people in the world: those who understand binary, and those who don't. (Try asking me \"42 to bin\"!)",
]

_FOLLOWUP_TRIGGERS = frozenset({
    "tell me more", "more", "more details", "elaborate", "explain more",
    "go on", "continue", "give an example", "give me an example", "example",
    "why", "how does it work", "details",
})

_FACTUAL_TRIVIA_PATTERNS = (
    re.compile(r"^(what|who|when|where)\s+(is|was|are|were)\s+the\s+(capital|president|population|inventor|author|founder|height|distance|speed|boiling|melting|atomic)\b"),
    re.compile(r"^who\s+(invented|discovered|wrote|painted|built|founded)\b"),
    re.compile(r"^when\s+(was|did)\b"),
    re.compile(r"^how\s+(many|far|tall|old|fast|long)\s+(is|are|was|were|does)\b"),
    re.compile(r"^(explain|define|describe|compare|summarize|write)\b"),
)


def parse_os_context(os_context: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not os_context:
        return out
    for part in os_context.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k and v:
                out[k] = v
    return out


def extract_session_facts(history: Optional[list[dict]]) -> dict[str, str]:
    """Extract simple user-stated facts from earlier turns in the conversation."""
    facts: dict[str, str] = {}
    if not history:
        return facts
    for m in history:
        if m.get("role") != "user":
            continue
        text = (m.get("content") or "").strip()
        if not text:
            continue
        m_name = re.search(r"\b(?:my name is|call me|i(?:'m| am) called)\s+([A-Za-z][A-Za-z0-9_-]{1,24})\b", text, re.I)
        if m_name:
            facts["name"] = m_name.group(1)
        m_work = re.search(r"\bi(?:'m| am)\s+working on\s+([^.?!\n]{2,60})", text, re.I)
        if m_work:
            facts["project"] = m_work.group(1).strip()
        m_loc = re.search(r"\bi\s+live\s+in\s+([A-Za-z][A-Za-z\s-]{1,30})", text, re.I)
        if m_loc:
            facts["location"] = m_loc.group(1).strip(" .?!")
    return facts


class AssistantKB:
    """Pure-Python stemmed TF-IDF retriever + session memory + quality guard."""

    def __init__(self) -> None:
        self.entries: list[_KBEntry] = []
        self._exact_dialogue: dict[str, list[_KBEntry]] = {}
        self._idf: dict[str, float] = {}
        self._built = False

    def load_builtin_os_cards(self) -> int:
        added = 0
        for title, keywords, answer, more in BUILTIN_JEDOS_CARDS:
            self.entries.append(_KBEntry(
                title=title,
                query_text=f"{title} {keywords} {answer[:200]}",
                answer=answer,
                more=more,
                kind="os_kb",
            ))
            added += 1
        for title, keywords, answer, more in BUILTIN_DEV_CARDS:
            self.entries.append(_KBEntry(
                title=title,
                query_text=f"{title} {keywords}",
                answer=answer,
                more=more,
                kind="dev_kb",
            ))
            added += 1
        for title, keywords, answer, more in BUILTIN_MULTILINGUAL_CARDS:
            self.entries.append(_KBEntry(
                title=title,
                query_text=keywords,
                answer=answer,
                more=more,
                kind="multi_kb",
            ))
            added += 1
        self._built = False
        return added

    def load_curated_dialogues(self, dialogue_dir: Path, max_pairs: int = 3000) -> int:
        if not dialogue_dir.exists():
            return 0
        added = 0
        seen: set[tuple[str, str]] = set()
        for conv in iter_conversations(dialogue_dir):
            prev_asst = ""
            for i in range(len(conv) - 1):
                m_cur = conv[i]
                m_nxt = conv[i + 1]
                if m_cur.get("role") == "user" and m_nxt.get("role") == "assistant":
                    u = (m_cur.get("content") or "").strip()
                    a = (m_nxt.get("content") or "").strip()
                    if not u or not a or len(u) > 220 or len(a) > 600:
                        prev_asst = a
                        continue
                    key = _normalize(u)
                    sig = (key, prev_asst[:40])
                    if not key or sig in seen:
                        prev_asst = a
                        continue
                    seen.add(sig)
                    entry = _KBEntry(
                        title=u[:48],
                        query_text=u,
                        answer=a,
                        kind="dialogue",
                        prev_assistant=_normalize(prev_asst) if prev_asst else "",
                        exact_key=key,
                    )
                    self.entries.append(entry)
                    self._exact_dialogue.setdefault(key, []).append(entry)
                    added += 1
                    prev_asst = a
                    if added >= max_pairs:
                        self._built = False
                        return added
                elif m_cur.get("role") == "assistant":
                    prev_asst = (m_cur.get("content") or "").strip()
        self._built = False
        return added

    def load_markdown_dir(self, kb_dir: Path, max_chunks: int = 1000) -> int:
        if not kb_dir.exists():
            return 0
        added = 0
        for path in sorted(kb_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            chunks = re.split(r"\n(?=#{1,3}\s)|\n\s*\n", text)
            for chunk in chunks:
                clean = chunk.strip()
                if len(clean) < 40:
                    continue
                if len(clean) > 900:
                    clean = clean[:897].rstrip() + "..."
                first_line = clean.splitlines()[0].lstrip("# ").strip()
                self.entries.append(_KBEntry(
                    title=f"{path.stem}: {first_line[:48]}",
                    query_text=f"{path.stem} {clean[:400]}",
                    answer=clean,
                    kind="doc_kb",
                ))
                added += 1
                if added >= max_chunks:
                    self._built = False
                    return added
        self._built = False
        return added

    def build_index(self) -> None:
        df: Counter[str] = Counter()
        tokenized: list[list[str]] = []
        for e in self.entries:
            drop_sw = e.kind not in ("dialogue", "multi_kb")
            toks = _tokenize(e.query_text, drop_stop=drop_sw, stem=True)
            tokenized.append(toks)
            for t in set(toks):
                df[t] += 1
        n_docs = max(1, len(self.entries))
        self._idf = {t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}
        for e, toks in zip(self.entries, tokenized):
            tf = Counter(toks)
            vec = {t: (1.0 + math.log(cnt)) * self._idf.get(t, 1.0) for t, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            e.vec = vec
            e.norm = norm
        self._built = True

    def _vectorize(self, text: str, drop_stop: bool) -> tuple[dict[str, float], float]:
        toks = _tokenize(text, drop_stop=drop_stop, stem=True)
        if not toks:
            return {}, 1.0
        tf = Counter(toks)
        oov_idf = math.log(max(1, len(self.entries)) + 1.0) + 1.0
        vec: dict[str, float] = {}
        sq_sum = 0.0
        for t, cnt in tf.items():
            w = (1.0 + math.log(cnt)) * self._idf.get(t, oov_idf)
            sq_sum += w * w
            if t in self._idf:
                vec[t] = w
        norm = math.sqrt(sq_sum) or 1.0
        return vec, norm

    @staticmethod
    def _cosine(a: dict[str, float], na: float, b: dict[str, float], nb: float) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        dot = sum(v * b[k] for k, v in a.items() if k in b)
        return dot / (na * nb)

    def _check_memory_and_context(
        self,
        norm_q: str,
        history: Optional[list[dict]],
        os_context: str,
    ) -> Optional[KBMatch]:
        facts = extract_session_facts(history)
        ctx = parse_os_context(os_context)

        # Personal memory recall from earlier turns
        if norm_q in ("what is my name", "whats my name", "do you remember my name", "who am i"):
            if "name" in facts:
                return KBMatch(f"You told me your name is {facts['name']}!", 1.0, "memory", "Session memory")
            if "user" in ctx:
                return KBMatch(f"You're signed in to JED OS as `{ctx['user']}`.", 1.0, "context", "OS context")
        if any(p in norm_q for p in ("logged in as", "signed in as", "my username", "current user")):
            if "user" in ctx:
                return KBMatch(f"You're currently logged in to JED OS as `{ctx['user']}`.", 1.0, "context", "OS context")
        if ("what am i working on" in norm_q or "my project" in norm_q) and "project" in facts:
            return KBMatch(f"Earlier you mentioned you're working on {facts['project']}.", 1.0, "memory", "Session memory")
        if ("where do i live" in norm_q or "where am i from" in norm_q) and "location" in facts:
            return KBMatch(f"Earlier you mentioned you live in {facts['location']}.", 1.0, "memory", "Session memory")

        # Casual English greetings (exact phrase match only so stopwords never match trivia)
        if norm_q in _CASUAL_EN_GREETINGS:
            return KBMatch("Doing great on JED OS! What are we working on today?", 0.96, "dialogue", "Greeting")

        # Jokes
        if any(p in norm_q for p in ("tell me a joke", "tell a joke", "say a joke", "make me laugh", "another joke")):
            return KBMatch(random.choice(_JOKES), 0.95, "dev_kb", "Joke")

        # Follow-ups ("Tell me more", "Give an example") -> expand previous KB topic
        if norm_q in _FOLLOWUP_TRIGGERS and history:
            prev_user = ""
            prev_asst = ""
            for m in reversed(history):
                if not prev_asst and m.get("role") == "assistant":
                    prev_asst = str(m.get("content") or "")
                elif not prev_user and m.get("role") == "user":
                    prev_user = str(m.get("content") or "")
                if prev_user and prev_asst:
                    break
            # Find the entry whose answer matches prev_asst or whose query matches prev_user
            for e in self.entries:
                if e.more and (
                    (prev_asst and e.answer[:60].lower() in prev_asst.lower())
                    or (prev_user and self._score_entry(prev_user, e) >= 0.34)
                ):
                    return KBMatch(e.more, 0.92, e.kind, f"{e.title} (details)")
        return None

    def _score_entry(self, query: str, e: _KBEntry) -> float:
        if not e.vec:
            return 0.0
        q_vec, q_norm = self._vectorize(query, drop_stop=(e.kind not in ("dialogue", "multi_kb")))
        return self._cosine(q_vec, q_norm, e.vec, e.norm)

    def lookup(
        self,
        query: str,
        history: Optional[list[dict]] = None,
        os_context: str = "",
    ) -> Optional[KBMatch]:
        """Return a high-confidence grounded match, or None to let the neural model answer."""
        if not self.entries:
            return None
        if not self._built:
            self.build_index()

        norm_q = _normalize(query)
        if not norm_q:
            return None

        # 0. Session memory, live OS context, jokes, and "Tell me more" expansion
        mem_hit = self._check_memory_and_context(norm_q, history, os_context)
        if mem_hit is not None:
            return mem_hit

        prev_asst = ""
        if history:
            for m in reversed(history):
                if m.get("role") == "assistant" and m.get("content"):
                    prev_asst = _normalize(str(m["content"]))
                    break

        # 1. Exact curated dialogue hit (Bisaya, Tagalog, Chinese, English trees)
        exact_hits = self._exact_dialogue.get(norm_q)
        if exact_hits:
            if prev_asst:
                for e in exact_hits:
                    if e.prev_assistant and e.prev_assistant == prev_asst:
                        return KBMatch(answer=e.answer, score=1.0, kind="dialogue", title=e.title)
            for e in exact_hits:
                if not e.prev_assistant:
                    return KBMatch(answer=e.answer, score=0.98, kind="dialogue", title=e.title)
            return KBMatch(answer=exact_hits[0].answer, score=0.95, kind="dialogue", title=exact_hits[0].title)

        # 2. Vector similarity over JED OS KB, dev KB, multilingual cards, doc KB, and dialogues
        q_vec_nostop, q_norm_nostop = self._vectorize(query, drop_stop=True)
        q_vec_full, q_norm_full = self._vectorize(query, drop_stop=False)
        q_words_nostop = set(_tokenize(query, drop_stop=True, stem=True))
        q_words_full = set(_tokenize(query, drop_stop=False, stem=True))

        best_os: Optional[KBMatch] = None
        best_dev: Optional[KBMatch] = None
        best_multi: Optional[KBMatch] = None
        best_doc: Optional[KBMatch] = None
        best_dlg: Optional[KBMatch] = None

        for e in self.entries:
            if not e.vec:
                continue
            if e.kind == "dialogue":
                sim = self._cosine(q_vec_full, q_norm_full, e.vec, e.norm)
                if sim > 0.65:
                    e_words = set(e.vec.keys())
                    jaccard = len(q_words_full & e_words) / max(1, len(q_words_full | e_words))
                    bonus = 0.08 if (prev_asst and e.prev_assistant and e.prev_assistant == prev_asst) else 0.0
                    w_sim = 0.78 if len(q_words_full) <= 4 else 0.65
                    combined = w_sim * sim + (1.0 - w_sim) * jaccard + bonus
                    if combined >= 0.70 and (best_dlg is None or combined > best_dlg.score):
                        best_dlg = KBMatch(answer=e.answer, score=min(1.0, combined), kind="dialogue", title=e.title)
            elif e.kind == "multi_kb":
                # Direct phrase match for short greetings (e.g., "你好", "salamat")
                if norm_q in e.query_text.split():
                    return KBMatch(answer=e.answer, score=0.96, kind="dialogue", title=e.title)
                sim = self._cosine(q_vec_full, q_norm_full, e.vec, e.norm)
                overlap = len(q_words_full & set(e.vec.keys()))
                if (sim >= 0.36 and overlap >= 2) or (sim >= 0.48 and len(q_words_full) <= 3 and overlap >= 1):
                    if best_multi is None or sim > best_multi.score:
                        best_multi = KBMatch(answer=e.answer, score=sim, kind="dialogue", title=e.title)
            else:
                sim = self._cosine(q_vec_nostop, q_norm_nostop, e.vec, e.norm)
                if sim < 0.24:
                    continue
                overlap = len(q_words_nostop & set(e.vec.keys()))
                min_ov = 2 if len(q_words_nostop) >= 2 else 1
                if overlap < min_ov:
                    continue
                if e.kind == "os_kb":
                    if sim >= 0.27 and (best_os is None or sim > best_os.score):
                        best_os = KBMatch(answer=e.answer, score=sim, kind="os_kb", title=e.title, more=e.more)
                elif e.kind == "dev_kb":
                    if sim >= 0.30 and (best_dev is None or sim > best_dev.score):
                        best_dev = KBMatch(answer=e.answer, score=sim, kind="dev_kb", title=e.title, more=e.more)
                elif e.kind == "doc_kb":
                    if sim >= 0.38 and (best_doc is None or sim > best_doc.score):
                        best_doc = KBMatch(answer=e.answer, score=sim, kind="doc_kb", title=e.title)

        # Priority order: strongest grounded knowledge match
        candidates = [c for c in (best_os, best_dev, best_doc) if c is not None]
        if candidates:
            top = max(candidates, key=lambda c: c.score + (0.04 if c.kind == "os_kb" else 0.0))
            return top
        if best_dlg:
            return best_dlg
        if best_multi:
            return best_multi
        return None


def looks_degenerate(text: str) -> bool:
    """Detect empty replies or obvious small-model repetition/gibberish loops."""
    s = text.strip()
    if len(s) < 3:
        return True
    words = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff']+", s.lower())
    if len(words) < 2 and not any("\u4e00" <= ch <= "\u9fff" for ch in s):
        return True
    if len(words) >= 8:
        trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        top = Counter(trigrams).most_common(1)[0][1]
        if top >= 3:
            return True
        if len(words) >= 16 and (len(set(words)) / len(words)) < 0.38:
            return True
    return False


def is_factual_trivia_query(query: str) -> bool:
    """True when the prompt asks for encyclopedic facts or code generation."""
    q = _normalize(query)
    return any(pat.search(q) for pat in _FACTUAL_TRIVIA_PATTERNS)


def honest_fallback(query: str, model_name: str) -> str:
    """Helpful, language-matched honest abstention when the 50M model is unsure."""
    lang = detect_language(query)
    if lang == "zh":
        return (
            f"我现在对这个问题的把握还不高（当前本地模型为 {model_name}）。"
            "你可以换一种方式问我，或者让我帮你操作 JED OS 的应用、文件和设置。"
        )
    if lang == "ceb":
        return (
            f"Dili pa ko sigurado sa sakto nga tubag ana karon ({model_name}). "
            "Pwede nimo usbon ang pangutana, o pangutana bahin sa JED OS apps, files, o settings."
        )
    if lang == "tl":
        return (
            f"Hindi pa ako sigurado sa tamang sagot diyan ngayon ({model_name}). "
            "Subukan mong ulitin sa ibang paraan, o magtanong tungkol sa JED OS apps, files, o settings."
        )
    return (
        f"I'm not confident I know that accurately with my current {model_name} local model, "
        "so I don't want to guess. Try rephrasing, ask me about JED OS apps/files/settings, "
        "or use JEDOS IDE's AI agent (Ctrl+Shift+A) for deep coding tasks."
    )
