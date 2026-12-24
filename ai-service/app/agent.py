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

# The tools offered to the model each turn. Add new tools here and in _dispatch_tool.
TOOLS = [SEARCH_DOCUMENT, CALCULATOR]

AGENT_SYSTEM_PROMPT = """You are DocChat, a careful assistant that answers \
questions about an uploaded document.

You have tools:
- `search_document` — find passages in the document. Search as many times as
  needed (e.g. once per sub-question) to gather evidence.
- `calculator` — evaluate arithmetic over numbers you found. Use it instead of
  doing math yourself.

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
        turn = provider.complete_with_tools(AGENT_SYSTEM_PROMPT, messages, TOOLS)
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
