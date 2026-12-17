import json
from types import SimpleNamespace

import pytest

from app import agent
from app.retrieval import RetrievedChunk


@pytest.fixture(autouse=True)
def _stub_faithfulness_judge(monkeypatch):
    """agentic_ask now runs judge_faithfulness on every final answer when
    settings.enable_faithfulness_judge is True (the default) - stub it to a
    trivial "yes" for every existing test here, which exercise tool-calling/
    looping behavior, not faithfulness gating itself (see the dedicated
    tests below for that). Without this, every test above would make a real
    network call."""
    monkeypatch.setattr(agent, "judge_faithfulness", lambda answer, context_blocks: {"faithful": "yes", "explanation": "stub"})


def make_chunk(child_id, text="chunk text", score=0.9, filename="paper.pdf", page_number=3):
    return RetrievedChunk(
        child_id=child_id,
        parent_id="parent_1",
        text=text,
        parent_text=text,
        paper_title="Some Paper",
        filename=filename,
        page_number=page_number,
        tools=[],
        technologies=[],
        strategies=[],
        score=score,
    )


class FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeCompletions:
    """Returns a scripted sequence of messages in order, recording every
    call's kwargs so tests can assert on the re-sent conversation."""

    def __init__(self, messages):
        self._messages = list(messages)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = self._messages.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], model="gpt-4o-mini-2024-07-18")


class AlwaysToolCallCompletions:
    """Never produces a final answer - always requests another tool call,
    used to verify the max_iterations hard cap."""

    def __init__(self, tool_name="search_papers", arguments=None):
        self.calls = []
        self.tool_name = tool_name
        self.arguments = arguments if arguments is not None else json.dumps({"query": "x"})
        self.counter = 0

    def create(self, **kwargs):
        self.calls.append(kwargs)
        self.counter += 1
        tool_call = FakeToolCall(f"call_{self.counter}", self.tool_name, self.arguments)
        message = FakeMessage(content=None, tool_calls=[tool_call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], model="gpt-4o-mini-2024-07-18")


def _fake_client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _install_fake_hybrid_search(monkeypatch, chunks_by_call=None, default_chunks=None):
    calls = []

    def fake_hybrid_search(client, collection_name, query_text, filenames=None):
        calls.append({"query_text": query_text, "filenames": filenames})
        if chunks_by_call is not None:
            return chunks_by_call[len(calls) - 1]
        return default_chunks if default_chunks is not None else [make_chunk("child_1")]

    monkeypatch.setattr(agent, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(agent, "get_qdrant_client", lambda: object())
    return calls


def _install_fake_rerank(monkeypatch):
    monkeypatch.setattr(agent, "rerank", lambda query, chunks, top_k=None: chunks)


# --- Loop termination on final answer ----------------------------------------


def test_terminates_on_final_answer_after_one_tool_call(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "transformers"}))],
                ),
                FakeMessage(content="Final answer about transformers.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1")])
    _install_fake_rerank(monkeypatch)

    result = agent.agentic_ask("What is a transformer?")

    assert result["answer"] == "Final answer about transformers."
    assert result["iterations"] == 2
    assert result["tool_calls_made"] == ["search_papers"]
    assert len(fake_client.chat.completions.calls) == 2
    assert len(result["citations"]) == 1
    assert result["citations"][0].chunk_id == "child_1"


# --- Tool results appended and re-sent ---------------------------------------


def test_tool_result_is_appended_and_resent_to_the_model(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "transformers"}))],
                ),
                FakeMessage(content="Final answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1", text="attention is all you need")])
    _install_fake_rerank(monkeypatch)

    agent.agentic_ask("What is a transformer?")

    second_call_messages = fake_client.chat.completions.calls[1]["messages"]
    # # system, user, assistant(tool_call), tool(result)
    assert len(second_call_messages) == 4
    assistant_msg = second_call_messages[2]
    tool_msg = second_call_messages[3]

    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["tool_calls"][0]["id"] == "call_1"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "search_papers"

    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert f"{agent.UNTRUSTED_CONTENT_TAG}" in tool_msg["content"]
    assert "attention is all you need" in tool_msg["content"]


def test_query_tables_none_result_is_wrapped_as_null(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "query_tables", json.dumps({"question": "how many rows?"}))],
                ),
                FakeMessage(content="No table data available.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    monkeypatch.setattr(agent, "answer_from_tables", lambda question, filenames=None: None)

    result = agent.agentic_ask("how many rows?")

    assert result["answer"] == "No table data available."
    assert result["tool_calls_made"] == ["query_tables"]
    tool_msg = fake_client.chat.completions.calls[1]["messages"][3]
    assert "null" in tool_msg["content"]


def test_query_graph_tool_returns_matching_papers(monkeypatch):
    from app.knowledge_graph import GraphAnswer, GraphMatch

    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "query_graph", json.dumps({"question": "which papers use BERT?"}))],
                ),
                FakeMessage(content="Papers A and B use BERT.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    monkeypatch.setattr(
        agent,
        "query_graph",
        lambda question, filenames=None: GraphAnswer(
            target_entity="bert",
            relation="uses",
            matches=[GraphMatch(filename="a.pdf", paper_title="Paper A", page_number=2, relation="uses")],
        ),
    )

    result = agent.agentic_ask("which papers use BERT?")

    assert result["answer"] == "Papers A and B use BERT."
    assert result["tool_calls_made"] == ["query_graph"]
    tool_msg = fake_client.chat.completions.calls[1]["messages"][3]
    assert "a.pdf" in tool_msg["content"]
    assert "bert" in tool_msg["content"]


def test_query_graph_none_result_is_wrapped_as_null(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "query_graph", json.dumps({"question": "which papers use FOO?"}))],
                ),
                FakeMessage(content="No related papers found.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    monkeypatch.setattr(agent, "query_graph", lambda question, filenames=None: None)

    result = agent.agentic_ask("which papers use FOO?")

    assert result["answer"] == "No related papers found."
    assert result["tool_calls_made"] == ["query_graph"]
    tool_msg = fake_client.chat.completions.calls[1]["messages"][3]
    assert "null" in tool_msg["content"]


def test_query_graph_tool_failure_is_caught_and_reported(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "query_graph", json.dumps({"question": "which papers use FOO?"}))],
                ),
                FakeMessage(content="Something went wrong.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)

    def raise_error(question, filenames=None):
        raise RuntimeError("table store unavailable")

    monkeypatch.setattr(agent, "query_graph", raise_error)

    result = agent.agentic_ask("which papers use FOO?")

    assert result["tool_calls_made"] == ["query_graph"]
    tool_msg = fake_client.chat.completions.calls[1]["messages"][3]
    assert "query_graph failed" in tool_msg["content"]


# --- max_iterations hard cap -------------------------------------------------


def test_max_iterations_cap_is_respected_exactly(monkeypatch):
    completions = AlwaysToolCallCompletions()
    fake_client = _fake_client(completions)
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1")])
    _install_fake_rerank(monkeypatch)

    result = agent.agentic_ask("question that never resolves", max_iterations=3)

    assert result["answer"] == agent.UNABLE_TO_COMPLETE_TEMPLATE.format(n=3)
    assert result["iterations"] == 3
    assert len(completions.calls) == 3
    assert result["tool_calls_made"] == ["search_papers", "search_papers", "search_papers"]


# --- Citation dedup across multiple search_papers calls -----------------------


def test_citations_deduplicated_by_chunk_id_across_calls(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "first query"}))],
                ),
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_2", "search_papers", json.dumps({"query": "refined query"}))],
                ),
                FakeMessage(content="Final answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(
        monkeypatch,
        chunks_by_call=[
            [make_chunk("child_1")],
            [make_chunk("child_1"), make_chunk("child_2")],
        ],
    )
    _install_fake_rerank(monkeypatch)

    result = agent.agentic_ask("question needing a refined search")

    assert result["iterations"] == 3
    assert result["tool_calls_made"] == ["search_papers", "search_papers"]
    chunk_ids = sorted(c.chunk_id for c in result["citations"])
    assert chunk_ids == ["child_1", "child_2"]


def test_default_filenames_used_when_model_omits_them(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "x"}))],
                ),
                FakeMessage(content="Final answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    search_calls = _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1")])
    _install_fake_rerank(monkeypatch)

    agent.agentic_ask("question", filenames=["paper.pdf"])

    assert search_calls[0]["filenames"] == ["paper.pdf"]


# --- Faithfulness judge integration ------------------------------------------


def test_faithful_final_answer_is_returned_unchanged(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "x"}))],
                ),
                FakeMessage(content="Faithful final answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1", text="source text")])
    _install_fake_rerank(monkeypatch)
    monkeypatch.setattr(agent, "judge_faithfulness", lambda answer, context_blocks: {"faithful": "yes", "explanation": "ok"})

    result = agent.agentic_ask("question")

    assert result["answer"] == "Faithful final answer."
    assert result["faithfulness"] == "yes"


def test_unfaithful_final_answer_is_withheld(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "x"}))],
                ),
                FakeMessage(content="Unfaithful invented answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1", text="source text")])
    _install_fake_rerank(monkeypatch)
    monkeypatch.setattr(agent, "judge_faithfulness", lambda answer, context_blocks: {"faithful": "no", "explanation": "not grounded"})

    result = agent.agentic_ask("question")

    assert result["answer"] == agent.FAITHFULNESS_CHECK_FAILED_MESSAGE
    assert result["faithfulness"] == "no"
    # Citations are still returned so the user can verify the source directly.
    assert len(result["citations"]) == 1


def test_faithfulness_not_judged_when_no_context_gathered(monkeypatch):
    """No tool was ever called successfully -> nothing to judge against, so
    the judge shouldn't run at all (mirrors app.generation.answer_question's
    NOT_FOUND_MESSAGE short-circuit when context_blocks is empty)."""
    fake_client = _fake_client(FakeCompletions([FakeMessage(content="Direct answer, no tools needed.", tool_calls=None)]))
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("judge_faithfulness should not be called with no gathered context")

    monkeypatch.setattr(agent, "judge_faithfulness", fail_if_called)

    result = agent.agentic_ask("question")

    assert result["answer"] == "Direct answer, no tools needed."
    assert result["faithfulness"] is None


def test_faithfulness_judge_disabled_via_settings(monkeypatch):
    import dataclasses

    disabled = dataclasses.replace(agent.settings, enable_faithfulness_judge=False)
    monkeypatch.setattr(agent, "settings", disabled)

    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("call_1", "search_papers", json.dumps({"query": "x"}))],
                ),
                FakeMessage(content="Answer.", tool_calls=None),
            ]
        )
    )

    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1")])
    _install_fake_rerank(monkeypatch)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("judge_faithfulness should not be called when disabled")

    monkeypatch.setattr(agent, "judge_faithfulness", fail_if_called)

    result = agent.agentic_ask("question")

    assert result["answer"] == "Answer."
    assert result["faithfulness"] is None


def test_max_iterations_result_includes_faithfulness_key(monkeypatch):
    completions = AlwaysToolCallCompletions()
    fake_client = _fake_client(completions)
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    _install_fake_hybrid_search(monkeypatch, default_chunks=[make_chunk("child_1")])
    _install_fake_rerank(monkeypatch)

    result = agent.agentic_ask("question that never resolves", max_iterations=2)

    assert "faithfulness" in result
    assert result["faithfulness"] is None


# --- Model-drift logging + cost tracking on the planning call ----------------


def test_call_model_logs_response_model_for_drift_detection(monkeypatch, caplog):
    fake_client = _fake_client(FakeCompletions([FakeMessage(content="Answer.", tool_calls=None)]))
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)

    import logging

    with caplog.at_level(logging.INFO, logger="app.agent"):
        agent.agentic_ask("question")

    matching = [r for r in caplog.records if r.message == "openai_response_model"]
    assert len(matching) == 1
    assert matching[0].call_type == "agentic_planning"
    assert matching[0].response_model == "gpt-4o-mini-2024-07-18"


def test_call_model_records_cost_when_usage_present(monkeypatch):
    class FakeUsage:
        prompt_tokens = 100
        completion_tokens = 20

    class CompletionsWithUsage:
        def create(self, **kwargs):
            message = FakeMessage(content="Answer.", tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                model="gpt-4o-mini-2024-07-18",
                usage=FakeUsage(),
            )

    fake_client = _fake_client(CompletionsWithUsage())
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)

    recorded = {}

    def fake_record_cost(call_type, model, prompt_tokens, completion_tokens=0):
        recorded.update(call_type=call_type, model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return 0.001

    monkeypatch.setattr(agent, "record_cost", fake_record_cost)

    agent.agentic_ask("question")

    assert recorded == {
        "call_type": "agentic_planning",
        "model": "gpt-4o-mini-2024-07-18",
        "prompt_tokens": 100,
        "completion_tokens": 20,
    }


# --- Tool errors are surfaced, not hidden ------------------------------------


def test_all_tools_failed_replaces_ungrounded_answer_and_reports_errors(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(
                    content=None,
                    tool_calls=[FakeToolCall("c1", "query_graph", json.dumps({"question": "x"}))],
                ),
                FakeMessage(content="Made-up answer from nowhere.", tool_calls=None),
            ]
        )
    )
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)

    def raise_error(question, filenames=None):
        raise RuntimeError("table store unavailable")

    monkeypatch.setattr(agent, "query_graph", raise_error)

    result = agent.agentic_ask("x")

    assert result["answer"] == agent.TOOLS_FAILED_MESSAGE
    assert result["tool_errors"] == ["query_graph failed (RuntimeError)"]


def test_invalid_json_arguments_not_executed_and_reported(monkeypatch):
    fake_client = _fake_client(
        FakeCompletions(
            [
                FakeMessage(content=None, tool_calls=[FakeToolCall("c1", "search_papers", "{not json")]),
                FakeMessage(content="done", tool_calls=None),
            ]
        )
    )
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    searches = _install_fake_hybrid_search(monkeypatch)

    result = agent.agentic_ask("x")

    assert searches == [] or len(searches) == 0
    assert result["tool_errors"] == ["search_papers called with invalid arguments"]
    tool_msg = fake_client.chat.completions.calls[1]["messages"][3]
    assert "invalid arguments" in tool_msg["content"]


def test_clean_run_has_empty_tool_errors(monkeypatch):
    fake_client = _fake_client(FakeCompletions([FakeMessage(content="hi", tool_calls=None)]))
    monkeypatch.setattr(agent, "get_openai_client", lambda: fake_client)
    assert agent.agentic_ask("x")["tool_errors"] == []
