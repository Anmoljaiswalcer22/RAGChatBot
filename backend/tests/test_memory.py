"""Chat memory: sliding window, rolling summary, expiry, and end-to-end through ChatService."""
import asyncio

from app.services import memory as memory_mod
from app.services.chat_service import ChatService
from app.services.memory import ChatMemory
from tests.test_graph import grader, make


def fill(mem, sid, n):
    for i in range(n):
        mem.add_turn(sid, f"q{i}", f"a{i}")
        asyncio.run(mem.compact(sid))


def test_recent_turns_are_kept_word_for_word():
    mem = ChatMemory(window_turns=3)
    fill(mem, "s1", 2)
    assert mem.history("s1") == [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"},
                                 {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]


def test_older_turns_are_folded_into_a_summary():
    seen = []

    async def summarizer(summary, msgs):
        seen.append([m["content"] for m in msgs])
        return f"{summary}|" + ",".join(m["content"] for m in msgs)

    mem = ChatMemory(window_turns=2, summarizer=summarizer)
    fill(mem, "s1", 4)
    h = mem.history("s1")
    assert h[0]["role"] == "system" and "q0,a0" in h[0]["content"] and "q1,a1" in h[0]["content"]
    assert [m["content"] for m in h[1:]] == ["q2", "a2", "q3", "a3"]  # window = 2 turns
    assert seen == [["q0", "a0"], ["q1", "a1"]]                       # one summary call per overflow
    assert len(mem.transcript("s1")) == 8                             # full chat still restorable


def test_summarizer_failure_falls_back_to_plain_text():
    async def broken(summary, msgs):
        raise RuntimeError("LLM down")

    mem = ChatMemory(window_turns=1, summarizer=broken)
    fill(mem, "s1", 2)
    assert "user: q0" in mem.history("s1")[0]["content"]


def test_sessions_expire_and_are_capped(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(memory_mod.time, "time", lambda: clock[0])
    mem = ChatMemory(ttl_minutes=1, max_sessions=2)
    mem.add_turn("a", "q", "a")
    mem.add_turn("b", "q", "a")
    mem.add_turn("c", "q", "a")          # over the cap → oldest ("a") dropped
    assert mem.history("a") == [] and mem.history("b") and mem.history("c")
    clock[0] += 61                        # past the 1-minute TTL
    assert mem.history("b") == [] and len(mem) == 0


def test_clear_forgets_the_chat():
    mem = ChatMemory()
    mem.add_turn("s1", "q", "a")
    mem.clear("s1")
    assert mem.history("s1") == [] and mem.transcript("s1") == []


def test_chat_service_remembers_across_turns():
    graph, _ = make(grader())
    mem = ChatMemory()
    svc = ChatService(lambda: graph, mem)

    async def turn(q):
        return [e async for e in svc.stream(q, [], session_id="sess-12345")]

    asyncio.run(turn("What is FAISS?"))
    asyncio.run(turn("How fast is it?"))
    t = mem.transcript("sess-12345")
    assert [m["content"] for m in t if m["role"] == "user"] == ["What is FAISS?", "How fast is it?"]
    assert t[1]["meta"]["citations"] and t[1]["meta"]["answer_source"] == "documents"
    assert mem.history("sess-12345")[0] == {"role": "user", "content": "What is FAISS?"}


def test_history_is_passed_into_the_graph():
    captured = {}

    class SpyGraph:
        async def ainvoke(self, inputs, config):
            captured.update(inputs)
            return {"answer": "ok", "citations": [], "answer_source": "general"}

    mem = ChatMemory()
    mem.add_turn("sess-12345", "My name is Abhay", "Nice to meet you, Abhay!")
    svc = ChatService(lambda: SpyGraph(), mem)
    asyncio.run(svc.answer("What's my name?", session_id="sess-12345"))
    assert captured["chat_history"][0]["content"] == "My name is Abhay"
    assert len(mem.transcript("sess-12345")) == 4
