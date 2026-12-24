"""Agentic query loop (Phase 3).

Instead of the fixed condense->retrieve->generate pass, the agent offers the
model tools and lets it decide what to call, iteratively, before answering. The
first tool is ``search_document`` (a thin wrapper over the Phase-2 hybrid
``retrieve``), so the model can search several times with refined queries for a
multi-part question rather than being limited to a single retrieval.

Flow per question:
  1. Seed the conversation with recent history + the question.
  2. Call ``provider.complete_with_tools`` with the tool specs.
  3. On a ToolCallRequest: execute each call, append the assistant tool-call turn
     and ``role="tool"`` result turns, and loop. Passages returned by searches
     are accumulated (deduped) as the citation set.
  4. On a FinalText (or when ``max_agent_iterations`` is hit): stop looping and
     produce the answer.

The final answer is produced with ONE streaming ``complete_stream`` call over the
gathered passages (reusing the Phase-2 grounded prompt), so the SSE token stream
and citation chips behave exactly as before. ``complete_with_tools`` itself is
non-streaming because it must inspect the whole response to detect tool calls.

Fail-safe: ``run_agent`` is wrapped by ``answer_stream`` so any loop error falls
back to the proven Phase-2 path — the agent can only add capability, never break
chat.
"""

from __future__ import annotations

from collections.abc import Iterator

from app.chat import SYSTEM_PROMPT, _build_user_prompt
from app.condense import Turn
from app.config import settings
from app.llm.provider import get_provider
from app.llm.tools import FinalText, Message, ToolCall, ToolSpec
from app.retrieve import Retrieved, retrieve

SEARCH_DOCUMENT = ToolSpec(
    name="search_document",
    description=(
        "Search the uploaded document for passages relevant to a query. Call this "
        "whenever you need information from the document. You may call it multiple "
        "times with different queries to cover a multi-part question."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A focused natural-language search query.",
            }
        },
        "required": ["query"],
    },
)

AGENT_SYSTEM_PROMPT = """You are DocChat, a careful assistant that answers \
questions about an uploaded document.

You have a `search_document` tool. Use it to gather evidence before answering —
search as many times as needed (e.g. once per sub-question). When you have enough,
write the final answer.

Rules for the final answer:
- Answer ONLY using information found via `search_document`. Do not use outside
  knowledge.
- If the searches do not contain the answer, say "I couldn't find that in the \
document." Do not guess.
- Cite the page number(s) you used, e.g. "(p. 4)".
"""


def _dedupe_passages(passages: list[Retrieved]) -> list[Retrieved]:
    """Drop duplicate passages (same content + page span) across searches, keeping order."""
    seen: set[tuple[str, int, int]] = set()
    out: list[Retrieved] = []
    for p in passages:
        key = (p.content, p.page_start, p.page_end)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _run_search(query: str, document_id: str) -> tuple[str, list[Retrieved]]:
    """Execute the search_document tool: return (text for the model, passages)."""
    passages = retrieve(document_id, query)
    if not passages:
        return "No matching passages found.", []
    from app.chat import _format_pages

    blocks = [f"[{_format_pages(p)}]\n{p.content}" for p in passages]
    return "\n\n".join(blocks), passages


def _history_messages(history: list[Turn]) -> list[Message]:
    return [Message(role=t.role, content=t.content) for t in history]


def run_agent(
    document_id: str, question: str, history: list[Turn] | None = None
) -> tuple[Iterator[str], list[Retrieved]]:
    """Run the tool-use loop, then stream a grounded final answer.

    Returns ``(token iterator, citations)`` — the same contract as
    ``chat.answer_stream`` — so the SSE route is unchanged.
    """
    provider = get_provider()
    recent = (history or [])[-settings.history_turns :] if settings.conversation_memory else []

    messages: list[Message] = [*_history_messages(recent), Message(role="user", content=question)]
    gathered: list[Retrieved] = []

    for _ in range(settings.max_agent_iterations):
        turn = provider.complete_with_tools(AGENT_SYSTEM_PROMPT, messages, [SEARCH_DOCUMENT])
        if isinstance(turn, FinalText):
            break
        # ToolCallRequest: record the assistant turn, execute each call, feed results back.
        messages.append(Message(role="assistant", tool_calls=turn.calls))
        for call in turn.calls:
            result_text, passages = _dispatch_tool(call, document_id)
            gathered.extend(passages)
            messages.append(
                Message(
                    role="tool",
                    content=result_text,
                    name=call.name,
                    tool_call_id=call.id,
                )
            )

    citations = _dedupe_passages(gathered)
    # Stream the final answer over the gathered passages, reusing the Phase-2
    # grounded prompt so citations/refusal behave identically.
    user_prompt = _build_user_prompt(question, citations, recent)
    stream = provider.complete_stream(SYSTEM_PROMPT, user_prompt)
    return stream, citations


def _dispatch_tool(call: ToolCall, document_id: str) -> tuple[str, list[Retrieved]]:
    """Execute one tool call. Unknown tools / bad args degrade to an empty result."""
    if call.name == "search_document":
        query = call.args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "Invalid query.", []
        return _run_search(query, document_id)
    return f"Unknown tool: {call.name}", []
