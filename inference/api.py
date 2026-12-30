"""
inference/api.py
----------------
FastAPI REST server exposing the JedAI model as an HTTP API for JED OS and
external clients.

Endpoints:
  POST /complete    — raw text completion
  POST /chat        — multi-turn chat using JedAI's exact chat template,
                      optional local knowledge grounding, and optional
                      guarded self-consistency reasoning
  GET  /health      — liveness + model capability report

Launch:
    python -m inference.api --checkpoint checkpoints/chat/ckpt_chat.pt

Optional flags:
    --guard           enable self-consistency guarded reasoning by default
    --guard-samples N number of samples for guarded mode (default 3)
    --kb DIR          extra directory of .md/.txt notes for local RAG
    --no-kb           disable local knowledge & curated-dialogue grounding
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import sys
import threading
from pathlib import Path
from typing import Optional

# Add project root to sys.path to allow running inference/api.py directly
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference.assistant_kb import (
    AssistantKB,
    detect_language,
    honest_fallback,
    is_factual_trivia_query,
    looks_degenerate,
)
from tokenizer.chat_template import ASSISTANT, EOS, USER, build_prompt

log = logging.getLogger(__name__)

app = FastAPI(
    title="JedAI Language Model API",
    description="Decoder-only Transformer text generation & JED OS Assistant API",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global runtime state — loaded once at startup
_generator = None
_kb: Optional[AssistantKB] = None
_infer_lock = threading.Lock()
_default_guard: bool = False
_default_guard_samples: int = 3
_model_meta: dict = {
    "model_name": "JedAI",
    "params": 0,
    "max_seq_len": 512,
}


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class CompletionRequest(BaseModel):
    prompt: str = Field(..., description="Input text to complete")
    max_new_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int = Field(50, ge=0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    repetition_penalty: float = Field(1.3, ge=1.0, le=2.5)


class CompletionResponse(BaseModel):
    prompt: str
    completion: str
    full_text: str


class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    user_message: str = ""
    messages: Optional[list[ChatMessage]] = None
    system_prompt: str = ""
    os_context: str = ""
    max_new_tokens: int = Field(160, ge=1, le=2048)
    temperature: float = Field(0.75, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0)
    top_p: float = Field(0.92, ge=0.0, le=1.0)
    repetition_penalty: float = Field(1.3, ge=1.0, le=2.5)
    use_guard: Optional[bool] = None
    use_knowledge: bool = True


class ChatResponse(BaseModel):
    user_message: str
    assistant_response: str
    source: str = "jedai"
    confidence: float = 1.0
    action: str = "answer"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_STOP_MARKERS = (USER, ASSISTANT, EOS, "<|", "</s>", "<pad>")


def _clean_reply(full_text: str, prompt: str) -> str:
    reply = full_text[len(prompt):] if full_text.startswith(prompt) else full_text
    for marker in _STOP_MARKERS:
        idx = reply.find(marker)
        if idx != -1:
            reply = reply[:idx]
    return reply.strip()


def _extract_turns(request: ChatRequest) -> tuple[str, list[dict]]:
    """Normalize either legacy `user_message` or multi-turn `messages[]`."""
    history: list[dict] = []
    if request.messages:
        clean = [
            {"role": m.role.strip().lower(), "content": m.content.strip()}
            for m in request.messages
            if m.role.strip().lower() in ("user", "assistant") and m.content.strip()
        ]
        if clean:
            if clean[-1]["role"] == "user":
                user_msg = clean[-1]["content"]
                history = clean[:-1]
            else:
                user_msg = request.user_message.strip()
                history = clean
            if user_msg:
                return user_msg, history
    return request.user_message.strip(), history


def _trim_history_to_budget(user_msg: str, history: list[dict], max_new_tokens: int) -> list[dict]:
    """Drop oldest turns so prompt + generation budget fit cleanly in max_seq_len."""
    if _generator is None or not history:
        return history
    max_seq = int(getattr(_generator.model.config, "max_seq_len", 512))
    # Reserve space for the reply (at least 96 tokens, up to half the context)
    reserve = min(max(96, max_new_tokens), max_seq // 2)
    prompt_budget = max(64, max_seq - reserve)

    trimmed = list(history)
    while trimmed:
        prompt = build_prompt(user_msg, trimmed)
        n_tok = len(_generator.tokenizer.encode(prompt).ids)
        if n_tok <= prompt_budget:
            break
        # Drop oldest pair (or oldest single turn) while keeping user-first alignment
        if len(trimmed) >= 2 and trimmed[0]["role"] == "user" and trimmed[1]["role"] == "assistant":
            trimmed = trimmed[2:]
        else:
            trimmed = trimmed[1:]
    return trimmed


def _describe_model(gen) -> dict:
    params = sum(p.numel() for p in gen.model.parameters())
    if params >= 1_000_000_000:
        tag = f"JedAI-{params / 1e9:.1f}B"
    elif params >= 1_000_000:
        tag = f"JedAI-{round(params / 1e6)}M"
    else:
        tag = f"JedAI-{max(1, round(params / 1e3))}K"
    return {
        "model_name": tag,
        "params": params,
        "max_seq_len": int(getattr(gen.model.config, "max_seq_len", 512)),
    }


def _generate_single(
    user_msg: str,
    history: list[dict],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> tuple[str, float, str]:
    """Run neural generation with JedAI's exact trained chat template + quality check."""
    trimmed = _trim_history_to_budget(user_msg, history, max_new_tokens)
    prompt = build_prompt(user_msg, trimmed)
    max_seq = int(getattr(_generator.model.config, "max_seq_len", 512))
    prompt_len = len(_generator.tokenizer.encode(prompt).ids)
    safe_new = max(16, min(max_new_tokens, max_seq - prompt_len - 1))

    full_text = _generator.generate(
        prompt=prompt,
        max_new_tokens=safe_new,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    reply = _clean_reply(full_text, prompt)
    mean_lp = float("-inf") if looks_degenerate(reply) else _generator.logprob_of(prompt, reply)

    # Retry once at lower temperature if the first draw was degenerate or low-confidence,
    # keeping whichever candidate scored higher logprob.
    if looks_degenerate(reply) or mean_lp < -1.85:
        retry_temp = max(0.35, min(temperature * 0.55, 0.5))
        retry_top_k = min(top_k, 30) if top_k > 0 else 20
        full_text2 = _generator.generate(
            prompt=prompt,
            max_new_tokens=safe_new,
            temperature=retry_temp,
            top_k=retry_top_k,
            top_p=min(0.9, top_p),
            repetition_penalty=max(1.35, repetition_penalty),
        )
        reply2 = _clean_reply(full_text2, prompt)
        lp2 = float("-inf") if looks_degenerate(reply2) else _generator.logprob_of(prompt, reply2)
        if lp2 > mean_lp:
            reply, mean_lp = reply2, lp2

    if looks_degenerate(reply):
        return (
            honest_fallback(user_msg, _model_meta["model_name"]),
            0.1,
            "abstain",
        )

    # Convert mean logprob into a loose 0..1 relative confidence score.
    conf = round(max(0.0, min(1.0, math.exp(mean_lp))), 3) if math.isfinite(mean_lp) else 0.0

    # Language-mismatch guard: if user spoke Chinese/Bisaya/Tagalog and the 50M
    # model drifted into low-confidence English, abstain cleanly in their language.
    q_lang = detect_language(user_msg)
    a_lang = detect_language(reply)
    if q_lang != "en" and a_lang == "en" and mean_lp < -1.4:
        return honest_fallback(user_msg, _model_meta["model_name"]), conf, "abstain"

    # Empirically calibrated for ~50M models: mean_lp < -1.85 (conf < 0.16)
    # strongly correlates with off-distribution hallucination.
    if mean_lp < -1.85:
        return honest_fallback(user_msg, _model_meta["model_name"]), conf, "abstain"

    # Ungrounded encyclopedic trivia / code generation on a ~50M model is prone
    # to confident-sounding wrong answers (e.g. wrong capitals/dates).
    if _model_meta["params"] < 250_000_000 and is_factual_trivia_query(user_msg):
        return (
            f"I'm not certain about that fact with my local {_model_meta['model_name']} model "
            f"(not in my local knowledge base), so I'd rather not guess. "
            "You can add local `.md`/`.txt` reference docs via `--kb <dir>` or ask me about JED OS.",
            conf,
            "abstain",
        )

    return reply, conf, "answer"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    caps = ["multi_turn", "chat_template_v1", "multilingual"]
    if _kb is not None and _kb.entries:
        caps.append("local_kb")
    if _default_guard:
        caps.append("guarded_reasoning")
    return {
        "status": "ok",
        "model_loaded": _generator is not None,
        "model_name": _model_meta["model_name"],
        "params": _model_meta["params"],
        "max_seq_len": _model_meta["max_seq_len"],
        "guard_enabled": _default_guard,
        "kb_entries": len(_kb.entries) if _kb is not None else 0,
        "capabilities": caps,
    }


@app.post("/complete", response_model=CompletionResponse)
async def complete(request: CompletionRequest) -> CompletionResponse:
    if _generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not request.prompt:
        raise HTTPException(status_code=400, detail="Empty prompt")

    def _run() -> str:
        with _infer_lock:
            return _generator.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            )

    full_text = await asyncio.to_thread(_run)
    completion = (
        full_text[len(request.prompt):]
        if full_text.startswith(request.prompt)
        else full_text
    )
    return CompletionResponse(prompt=request.prompt, completion=completion, full_text=full_text)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if _generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    user_msg, history = _extract_turns(request)
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    # 1. Grounded local knowledge, session memory, OS context & multilingual lookup
    if request.use_knowledge and _kb is not None:
        hit = _kb.lookup(user_msg, history=history, os_context=request.os_context)
        if hit is not None:
            return ChatResponse(
                user_message=user_msg,
                assistant_response=hit.answer,
                source=f"jedai-{hit.kind}",
                confidence=round(hit.score, 3),
                action="answer",
            )

    # 2. Optional self-consistency guarded reasoning
    guard_on = _default_guard if request.use_guard is None else request.use_guard
    if guard_on:
        def _run_guard():
            from inference.guarded_answer import GuardedAnswerer
            with _infer_lock:
                trimmed = _trim_history_to_budget(user_msg, history, request.max_new_tokens)
                guard = GuardedAnswerer(
                    _generator,
                    n_samples=_default_guard_samples,
                    temperature=max(0.6, request.temperature),
                    top_k=request.top_k,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    max_new_tokens=min(request.max_new_tokens, 140),
                    min_new_tokens=8,
                )
                return guard.answer(user_msg, history=trimmed)

        res = await asyncio.to_thread(_run_guard)
        return ChatResponse(
            user_message=user_msg,
            assistant_response=res.answer,
            source="jedai-guarded",
            confidence=round(res.confidence, 3),
            action=res.action,
        )

    # 3. Direct multi-turn neural generation with JedAI's exact chat template
    def _run_single():
        with _infer_lock:
            return _generate_single(
                user_msg=user_msg,
                history=history,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            )

    reply, conf, action = await asyncio.to_thread(_run_single)
    return ChatResponse(
        user_message=user_msg,
        assistant_response=reply,
        source="jedai",
        confidence=conf,
        action=action,
    )


# ---------------------------------------------------------------------------
# Startup / CLI
# ---------------------------------------------------------------------------

def load_kb(kb_dir: Optional[str] = None, enable: bool = True) -> None:
    global _kb
    if not enable:
        _kb = None
        return
    kb = AssistantKB()
    n_os = kb.load_builtin_os_cards()
    n_dlg = kb.load_curated_dialogues(_ROOT / "data" / "dialogue_curated")
    n_doc = kb.load_markdown_dir(Path(kb_dir)) if kb_dir else 0
    kb.build_index()
    _kb = kb
    log.info("KB ready: %d OS cards, %d curated dialogue turns, %d custom doc chunks.", n_os, n_dlg, n_doc)


def load_model(checkpoint: str, tokenizer: str, device: Optional[str] = None) -> None:
    global _generator, _model_meta
    from inference.generate import Generator
    log.info("Loading model from %s ...", checkpoint)
    _generator = Generator(model_path=checkpoint, tokenizer_path=tokenizer, device=device)
    _model_meta = _describe_model(_generator)
    log.info("Model ready: %s (%d params, ctx=%d).",
             _model_meta["model_name"], _model_meta["params"], _model_meta["max_seq_len"])


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="JedAI inference API server")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default=str(_ROOT / "tokenizer" / "tokenizer.json"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--guard", action="store_true", help="Enable self-consistency guarded mode by default")
    parser.add_argument("--guard-samples", type=int, default=3, help="Samples per guarded reply (default 3)")
    parser.add_argument("--kb", default=None, help="Optional extra folder of .md/.txt files for local RAG")
    parser.add_argument("--no-kb", action="store_true", help="Disable local knowledge/dialogue grounding")
    args = parser.parse_args()

    _default_guard = args.guard
    _default_guard_samples = max(1, args.guard_samples)
    load_model(args.checkpoint, args.tokenizer, args.device)
    load_kb(kb_dir=args.kb, enable=not args.no_kb)
    uvicorn.run(app, host=args.host, port=args.port)
