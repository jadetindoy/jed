"""End-to-end verification of JedAI's upgraded /health and /chat assistant stack."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference import api


async def run_suite() -> None:
    ckpt = ROOT / "checkpoints" / "chat" / "ckpt_chat.pt"
    tok = ROOT / "tokenizer" / "tokenizer.json"
    api.load_model(str(ckpt), str(tok), device="cpu")
    api.load_kb(enable=True)

    # 1. Health check & metadata
    h = await api.health()
    assert h["status"] == "ok" and h["model_loaded"] is True
    assert h["model_name"] == "JedAI-50M"
    assert h["kb_entries"] > 1000
    assert "multi_turn" in h["capabilities"] and "local_kb" in h["capabilities"]

    # 2. Multilingual grounding (EN, Bisaya, Tagalog, Chinese)
    cases = [
        ("EN greeting", {"user_message": "hey there how is it going?"}, ("jedai-dialogue", "jedai"), "answer"),
        ("Bisaya evening", {"user_message": "Maayong gabii!"}, ("jedai-dialogue",), "answer"),
        ("Bisaya name", {"user_message": "Unsa imong ngalan?"}, ("jedai-dialogue",), "answer"),
        ("Bisaya tired", {"user_message": "Gikapoy ko kaayo karon"}, ("jedai-dialogue",), "answer"),
        ("Tagalog morning", {"user_message": "Magandang umaga!"}, ("jedai-dialogue",), "answer"),
        ("Tagalog tired", {"user_message": "Pagod na pagod ako sa trabaho"}, ("jedai-dialogue",), "answer"),
        ("Chinese hello", {"user_message": "你好！"}, ("jedai-dialogue",), "answer"),
        ("Chinese tired", {"user_message": "我今天很累"}, ("jedai-dialogue",), "answer"),
        # 3. JED OS knowledge (natural phrasing)
        ("OS Windows/JWCL", {"user_message": "how can i run a windows program here?"}, ("jedai-os_kb",), "answer"),
        ("OS Trash", {"user_message": "where do deleted files go?"}, ("jedai-os_kb",), "answer"),
        ("OS IDE/C", {"user_message": "how do I code in C on this OS?"}, ("jedai-os_kb",), "answer"),
        ("OS Android/JACL", {"user_message": "does this OS run android apps?"}, ("jedai-os_kb",), "answer"),
        ("OS Themes", {"user_message": "my screen is bright and I want dark mode"}, ("jedai-os_kb",), "answer"),
        # 4. Live OS context
        ("OS Context user", {
            "user_message": "who am i logged in as?",
            "os_context": "OS=JED OS 2026.09; user=jade; time=02:48; mem_used_pct=25",
        }, ("jedai-context",), "answer"),
        # 5. Dev / everyday pack
        ("Joke", {"user_message": "Tell me a joke"}, ("jedai-dev_kb",), "answer"),
        ("Recursion", {"user_message": "Explain recursion simply"}, ("jedai-dev_kb",), "answer"),
        ("Productivity", {"user_message": "Give me 3 productivity tips"}, ("jedai-dev_kb",), "answer"),
        ("Hello C", {"user_message": "Write a hello world in C"}, ("jedai-dev_kb",), "answer"),
        # 6. Honest abstention on ungrounded encyclopedic trivia
        ("Honest trivia", {"user_message": "What is the capital of France?"}, ("jedai",), "abstain"),
        # 7. Multi-turn memory, dialogue tree, and "Tell me more" expansion
        ("MT dialogue tree", {"messages": [
            {"role": "user", "content": "I am hungry."},
            {"role": "assistant", "content": "What would you like to eat?"},
            {"role": "user", "content": "Pizza."},
        ]}, ("jedai-dialogue",), "answer"),
        ("MT name recall", {"messages": [
            {"role": "user", "content": "My name is Jade."},
            {"role": "assistant", "content": "Nice to meet you, Jade!"},
            {"role": "user", "content": "What is my name?"},
        ]}, ("jedai-memory",), "answer"),
        ("MT tell me more", {"messages": [
            {"role": "user", "content": "How do I install Windows exe apps with JWCL?"},
            {"role": "assistant", "content": "JWCL is JED OS's Windows x64 compatibility layer."},
            {"role": "user", "content": "Tell me more"},
        ]}, ("jedai-os_kb",), "answer"),
    ]

    for label, payload, expected_sources, expected_action in cases:
        res = await api.chat(api.ChatRequest(**payload))
        assert res.source in expected_sources, f"{label}: got source={res.source}, reply={res.assistant_response!r}"
        assert res.action == expected_action, f"{label}: got action={res.action}, reply={res.assistant_response!r}"
        assert len(res.assistant_response.strip()) > 3, f"{label}: empty reply"
        print(f"PASS {label:18s} [{res.source:14s} | {res.action:7s}] -> {res.assistant_response.splitlines()[0][:80]}")

    # 8. Extra content assertions
    r_name = await api.chat(api.ChatRequest(messages=[
        api.ChatMessage(role="user", content="My name is Jade."),
        api.ChatMessage(role="assistant", content="Nice to meet you!"),
        api.ChatMessage(role="user", content="What is my name?"),
    ]))
    assert "Jade" in r_name.assistant_response
    r_ctx = await api.chat(api.ChatRequest(
        user_message="who am i logged in as?",
        os_context="OS=JED OS 2026.09; user=jade",
    ))
    assert "jade" in r_ctx.assistant_response
    r_c = await api.chat(api.ChatRequest(user_message="Write a hello world in C"))
    assert "printf" in r_c.assistant_response and "```" in r_c.assistant_response

    print(f"\nALL {len(cases)} JED-AI ASSISTANT CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(run_suite())
