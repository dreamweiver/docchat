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

import ast
import operator
from collections.abc import Iterator

from app.condense import Turn
from app.config import settings
from app.events import ChatEvent, CitationsEvent, DoneEvent, StepEvent, TokenEvent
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

CALCULATOR = ToolSpec(
    name="calculator",
    description=(
        "Evaluate a basic arithmetic expression and return the numeric result. "
        "Use this for any calculation (sums, differences, products, division, "
        "powers) over numbers you found in the document — do not do the arithmetic "
        "in your head. Supports + - * / // % ** and parentheses only."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": 'A pure arithmetic expression, e.g. "15000 * 6" or "(3 + 4) / 2".',
            }
        },
        "required": ["expression"],
    },
)

CLARIFY_QUESTION = ToolSpec(
    name="clarifying_question",
    description=(
        "Ask the user ONE short clarifying question when the request is genuinely "
        "ambiguous and no search could resolve it (e.g. the document lists several "
        "prices and it is unclear which one is meant). Prefer search_document "
        "whenever searching could answer; only ask when a guess would risk the "
        "wrong answer. Do not ask more than one question and keep it concise. "
        "Calling this ends the turn — the question is shown to the user, who will "
        "reply next."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": (
                    "A single, short question to the user that resolves the "
                    "ambiguity blocking a good answer."
                ),
            }
        },
        "required": ["question"],
    },
)

# The tools offered to the model each turn. Add new tools here and in _dispatch_tool.
# clarifying_question is terminal (handled directly in the loop, not via _dispatch_tool).
TOOLS = [SEARCH_DOCUMENT, CALCULATOR, CLARIFY_QUESTION]

# Final-answer prompt. Unlike the Phase-2 SYSTEM_PROMPT (which grounds strictly on
# retrieved passages), the agent's answer may also report results computed by its
# tools (e.g. a calculator total) as long as the underlying facts came from the
# document. It must still cite pages for document facts and refuse when the facts
# themselves are absent — a derived number (4 adults x the document's per-adult
# price) is answerable; an invented base fact is not.
FINAL_ANSWER_SYSTEM = """You are DocChat. Write the final answer to the user's \
question using the evidence gathered below.

Rules:
- Base every fact on the search results (the document). You MAY report and combine \
numbers that tool results (e.g. a calculator) computed FROM those document facts.
- Cite the document page number(s) for facts you use, e.g. "(p. 4)".
- If the document does not contain the facts needed, say "I couldn't find that in \
the document." Do not invent facts. But do not refuse a question merely because a \
total was computed by a tool — report the computed result and cite the source \
numbers' page(s).
"""

AGENT_SYSTEM_PROMPT = """You are DocChat, a careful assistant that answers \
questions about an uploaded document.

You have tools:
- `search_document` — find passages in the document. Search as many times as
  needed (e.g. once per sub-question) to gather evidence.
- `calculator` — evaluate arithmetic over numbers you found. Use it instead of
  doing math yourself.
- `clarifying_question` — ask the user ONE short question when the request is
  ambiguous. The key trigger: if a search returns SEVERAL DISTINCT candidate
  answers and the question does not say which one is meant, ask instead of
  picking one. Example: the user asks "what's the price?" and the document lists
  several different prices — ask which item, do not guess. Do NOT ask when a
  search resolves the question cleanly (one answer, or several matches that all
  agree), and do NOT ask a question the chat history already answers — those
  should be answered directly.

When you have enough, write the final answer.

Rules for the final answer:
- Base your answer ONLY on information found via `search_document` (you may report
  the result of a `calculator` call that operated on those numbers). Do not use
  outside knowledge.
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


def _build_agent_answer_prompt(
    question: str,
    passages: list[Retrieved],
    tool_notes: list[str],
    history: list[Turn],
) -> str:
    """Compose the final-answer prompt from ALL gathered evidence.

    Includes the retrieved passages (as the document context, with page labels)
    and any tool results (e.g. a calculator's output) so the model can report
    derived figures. Reusing only the passages would discard the calculator
    result and wrongly refuse computed answers.
    """
    from app.chat import _format_history, _format_pages

    sections: list[str] = []
    if history:
        sections.append(f"Chat history:\n{_format_history(history)}")

    if passages:
        blocks = [
            f"[Passage {i} | {_format_pages(p)}]\n{p.content}" for i, p in enumerate(passages, 1)
        ]
        sections.append("Document search results:\n" + "\n\n".join(blocks))
    else:
        sections.append("Document search results: (none found)")

    if tool_notes:
        sections.append("Tool results:\n" + "\n".join(f"- {n}" for n in tool_notes))

    sections.append(f"Question: {question}")
    return "\n\n".join(sections)


def _history_messages(history: list[Turn]) -> list[Message]:
    return [Message(role=t.role, content=t.content) for t in history]


def _step_summary(call: ToolCall, result_text: str) -> str:
    """A short human-readable label for a tool call, shown live in the UI."""
    if call.name == "search_document":
        return f"Searching: {call.args.get('query', '')}"
    if call.name == "calculator":
        return f"Calculating: {call.args.get('expression', '')} = {result_text}"
    if call.name == "clarifying_question":
        return f"Asking: {call.args.get('question', '')}"
    return f"Running {call.name}"


def run_agent_events(
    document_id: str, question: str, history: list[Turn] | None = None
) -> Iterator[ChatEvent]:
    """Run the tool-use loop and yield a unified chat-event stream.

    The tool loop runs **eagerly** when this function is called — so any failure
    surfaces to the caller (``chat.answer_events``) before a single event is
    yielded, letting it fall back to the Phase-2 pipeline without a half-sent
    stream. Only the final answer's token streaming is lazy. The returned
    iterator yields: each tool ``StepEvent`` (in call order), one
    ``CitationsEvent``, the answer ``TokenEvent``s, then ``DoneEvent``.

    One tool is terminal: ``clarifying_question``. If the model calls it, the
    loop stops and the question text becomes the turn's answer (one TokenEvent,
    empty CitationsEvent) instead of a grounded final answer — the user replies
    next turn via the client-sent history, so no server state is needed.
    """
    provider = get_provider()
    recent = (history or [])[-settings.history_turns :] if settings.conversation_memory else []

    messages: list[Message] = [*_history_messages(recent), Message(role="user", content=question)]
    gathered: list[Retrieved] = []
    steps: list[StepEvent] = []
    tool_notes: list[str] = []  # non-search tool outputs (e.g. calculations) for the final prompt
    clarification: str | None = None  # set when the agent asks the user to disambiguate (terminal)

    for _ in range(settings.max_agent_iterations):
        turn = provider.complete_with_tools(AGENT_SYSTEM_PROMPT, messages, TOOLS)
        if isinstance(turn, FinalText):
            break
        # ToolCallRequest: record the assistant turn, execute each call, feed results back.
        messages.append(Message(role="assistant", tool_calls=turn.calls))
        for call in turn.calls:
            # clarifying_question is terminal: it is NOT answered back to the model.
            # A valid call ends the loop and its text becomes the turn's answer; a
            # blank/missing question is ignored so a malformed call can't yield an
            # empty answer (the loop then continues normally).
            if call.name == "clarifying_question":
                asked = call.args.get("question")
                if isinstance(asked, str) and asked.strip():
                    steps.append(StepEvent(tool=call.name, summary=_step_summary(call, asked)))
                    clarification = asked.strip()
                    break
                continue
            result_text, passages = _dispatch_tool(call, document_id)
            gathered.extend(passages)
            if call.name != "search_document":
                # Capture tool outputs (e.g. the calculator's result) so the final
                # answer can report them — searches contribute passages instead.
                tool_notes.append(_step_summary(call, result_text))
            steps.append(StepEvent(tool=call.name, summary=_step_summary(call, result_text)))
            messages.append(
                Message(
                    role="tool",
                    content=result_text,
                    name=call.name,
                    tool_call_id=call.id,
                )
            )
        if clarification is not None:
            break

    # A clarifying question short-circuits the grounded final answer: the question
    # itself is the turn's answer, with no citations. The user replies next turn,
    # carried back via the client-sent history (server stays stateless).
    if clarification is not None:

        def _emit_clarification() -> Iterator[ChatEvent]:
            yield from steps
            yield CitationsEvent(citations=[])
            yield TokenEvent(text=clarification)
            yield DoneEvent()

        return _emit_clarification()

    citations = _dedupe_passages(gathered)
    # Build the final answer over ALL gathered evidence — the retrieved passages
    # AND any tool results (e.g. calculations). Reusing only the passages would
    # discard the calculator's output and wrongly refuse derived figures.
    user_prompt = _build_agent_answer_prompt(question, citations, tool_notes, recent)
    token_stream = provider.complete_stream(FINAL_ANSWER_SYSTEM, user_prompt)

    def _emit() -> Iterator[ChatEvent]:
        yield from steps
        yield CitationsEvent(citations=citations)
        for token in token_stream:
            yield TokenEvent(text=token)
        yield DoneEvent()

    return _emit()


def _dispatch_tool(call: ToolCall, document_id: str) -> tuple[str, list[Retrieved]]:
    """Execute one tool call. Unknown tools / bad args degrade to an empty result."""
    if call.name == "search_document":
        query = call.args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "Invalid query.", []
        return _run_search(query, document_id)
    if call.name == "calculator":
        expression = call.args.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            return "Invalid expression.", []
        return _run_calculator(expression), []
    return f"Unknown tool: {call.name}", []


# Operators allowed in a calculator expression. Anything else (names, calls,
# attribute access, comparisons, ...) is rejected — so there is no code-execution
# path. We parse with ast and walk the tree rather than ever calling eval().
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate an arithmetic-only AST node, or raise ValueError."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals are allowed")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def _safe_eval(expression: str) -> float:
    """Evaluate a pure arithmetic expression safely (no eval, no names/calls)."""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def _run_calculator(expression: str) -> str:
    """Execute the calculator tool: return the result, or a clear error string.

    Fail-safe like the search tool — a malformed or disallowed expression returns
    an error message the model can read and recover from, never an exception.
    """
    try:
        result = _safe_eval(expression)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as e:
        return f"Could not evaluate {expression!r}: {e}"
    # Render whole-number floats without a trailing ".0" for readability.
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)
