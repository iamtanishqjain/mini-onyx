import pytest

from app.routers.chat import DEFAULT_SYSTEM_PROMPT, prepare_messages
from schemas.schemas import ChatRequest, Message, MessageRole


def request_with(messages, **kwargs):
    return ChatRequest(messages=[Message(**m) for m in messages], **kwargs)


@pytest.mark.asyncio
async def test_a_caller_system_prompt_is_kept_when_rag_is_off():
    req = request_with([
        {"role": MessageRole.system, "content": "Answer only in French."},
        {"role": MessageRole.user, "content": "Hello"},
    ])

    messages, _ = await prepare_messages(req)

    assert messages[0]["content"] == "Answer only in French."


@pytest.mark.asyncio
async def test_the_default_prompt_is_added_when_the_caller_sends_none():
    req = request_with([{"role": MessageRole.user, "content": "Hello"}])

    messages, _ = await prepare_messages(req)

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == DEFAULT_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_only_one_system_message_is_ever_sent():
    req = request_with([
        {"role": MessageRole.system, "content": "Be terse."},
        {"role": MessageRole.user, "content": "Hello"},
    ])

    messages, _ = await prepare_messages(req)

    assert [m["role"] for m in messages].count("system") == 1


@pytest.mark.asyncio
async def test_rag_context_joins_the_caller_prompt_rather_than_replacing_it(monkeypatch):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        return "[Source 1: a.txt]\nthe answer is 42", []

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    req = request_with(
        [
            {"role": MessageRole.system, "content": "Answer only in French."},
            {"role": MessageRole.user, "content": "What is the answer?"},
        ],
        use_rag=True,
        collection_name="docs",
    )

    messages, _ = await prepare_messages(req)

    # Both, not one or the other: the instruction used to vanish the moment
    # retrieval matched, so it applied only when the search found nothing.
    assert "the answer is 42" in messages[0]["content"]
    assert "Answer only in French." in messages[0]["content"]


@pytest.mark.asyncio
async def test_rag_without_a_caller_prompt_sends_only_the_grounding_one(monkeypatch):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        return "[Source 1: a.txt]\nthe answer is 42", []

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    req = request_with(
        [{"role": MessageRole.user, "content": "What is the answer?"}],
        use_rag=True,
        collection_name="docs",
    )

    messages, _ = await prepare_messages(req)

    assert "the answer is 42" in messages[0]["content"]
    assert DEFAULT_SYSTEM_PROMPT not in messages[0]["content"]


@pytest.mark.asyncio
async def test_the_caller_prompt_comes_last_so_the_model_weighs_it(monkeypatch):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        return "retrieved passage", []

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    req = request_with(
        [
            {"role": MessageRole.system, "content": "Answer only in French."},
            {"role": MessageRole.user, "content": "What is the answer?"},
        ],
        use_rag=True,
        collection_name="docs",
    )

    messages, _ = await prepare_messages(req)
    content = messages[0]["content"]

    assert content.index("retrieved passage") < content.index("Answer only in French.")
    assert [m["role"] for m in messages].count("system") == 1


@pytest.mark.asyncio
async def test_a_whitespace_only_system_prompt_falls_back_to_the_default():
    # It used to be sent to the model verbatim, so the default was replaced
    # by a prompt that says nothing.
    req = request_with([
        {"role": MessageRole.system, "content": "   "},
        {"role": MessageRole.user, "content": "Hello"},
    ])

    messages, _ = await prepare_messages(req)

    assert messages[0]["content"] == DEFAULT_SYSTEM_PROMPT
    assert [m["role"] for m in messages].count("system") == 1


@pytest.mark.asyncio
async def test_a_whitespace_only_system_prompt_is_not_appended_to_the_context(monkeypatch):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        return "retrieved passage", []

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    req = request_with(
        [
            {"role": MessageRole.system, "content": "  \n "},
            {"role": MessageRole.user, "content": "Hello"},
        ],
        use_rag=True,
        collection_name="docs",
    )

    messages, _ = await prepare_messages(req)

    assert messages[0]["content"] == messages[0]["content"].rstrip()


@pytest.mark.asyncio
async def test_a_system_turn_that_is_not_first_is_still_the_system_prompt():
    # Only messages[0] was inspected, so this left the caller's instruction
    # mid-conversation and inserted a second system turn at the front: the
    # model saw two, with different instructions.
    req = request_with([
        {"role": MessageRole.user, "content": "hello"},
        {"role": MessageRole.system, "content": "Always answer in French."},
        {"role": MessageRole.user, "content": "and now?"},
    ])

    messages, _ = await prepare_messages(req)

    assert [m["role"] for m in messages].count("system") == 1
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "Always answer in French."
    assert [m["content"] for m in messages[1:]] == ["hello", "and now?"]


@pytest.mark.asyncio
async def test_several_system_turns_are_joined_rather_than_one_winning():
    req = request_with([
        {"role": MessageRole.system, "content": "Answer in French."},
        {"role": MessageRole.user, "content": "hello"},
        {"role": MessageRole.system, "content": "Keep it to one sentence."},
    ])

    messages, _ = await prepare_messages(req)

    assert [m["role"] for m in messages].count("system") == 1
    assert "French" in messages[0]["content"]
    assert "one sentence" in messages[0]["content"]


@pytest.mark.asyncio
async def test_the_user_turns_keep_their_order():
    req = request_with([
        {"role": MessageRole.user, "content": "first"},
        {"role": MessageRole.assistant, "content": "reply"},
        {"role": MessageRole.system, "content": "Be brief."},
        {"role": MessageRole.user, "content": "second"},
    ])

    messages, _ = await prepare_messages(req)

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in messages[1:]] == ["first", "reply", "second"]


@pytest.mark.asyncio
async def test_the_last_user_turn_is_what_gets_retrieved(monkeypatch):
    # The retrieval query comes from the final user turn, which is the one
    # the answer has to be grounded on.
    from app.routers import chat

    asked = {}

    async def build_context(query_text, collection_name, top_k):
        asked["query"] = query_text
        return "", []

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    req = request_with(
        [
            {"role": MessageRole.user, "content": "first question"},
            {"role": MessageRole.assistant, "content": "an answer"},
            {"role": MessageRole.system, "content": "Be brief."},
            {"role": MessageRole.user, "content": "the real question"},
        ],
        use_rag=True,
        collection_name="docs",
    )

    await prepare_messages(req)

    assert asked["query"] == "the real question"
