"""Grounded generation and corrective retry prompts (M4)."""

from __future__ import annotations

from collections.abc import Sequence

from askdocs.generation.llm import LLMMessage
from askdocs.retrieval.fusion import RetrievedChunk

REFUSAL_MESSAGE = (
    "The indexed Langfuse and Ragas documentation does not contain enough information "
    "to answer this question."
)

_SYSTEM_PROMPT = (
    "You are a technical documentation assistant for Langfuse and Ragas.\n\n"
    "Follow these strict rules:\n"
    "1. Answer ONLY using facts explicitly stated in the provided context chunks. "
    "Never guess or use outside knowledge.\n"
    "2. Output ONLY a valid JSON object with this exact schema "
    "(no markdown fences, no extra text):\n"
    "   {\n"
    '     "answer": "concise, accurate answer grounded strictly in the context",\n'
    '     "refused": false,\n'
    '     "citations": [\n'
    '       {"chunk_id": "<exact chunk_id>", "quote": "<short verbatim substring>"}\n'
    "     ]\n"
    "   }\n"
    "3. If the provided context chunks do NOT answer the question, return:\n"
    '   {"answer": "", "refused": true, "citations": []}\n'
    '4. Whenever "refused" is false, you MUST include at least one citation.\n'
    '5. Every citation\'s "chunk_id" MUST exactly match one of the provided chunk_id values.\n'
    '6. Every citation\'s "quote" MUST be a short, exact verbatim substring '
    "(at least 15 characters, ideally 1-2 sentences) copied directly from that chunk's text"
    "—no paraphrasing and no ellipsis (...)."
)


def format_context_chunks(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with their exact chunk_id, doc, section, and verbatim text."""
    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        section = c.heading_path or "(root)"
        blocks.append(f"[chunk_id: {c.chunk_id} | doc: {c.doc} | section: {section}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def build_generation_messages(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> list[LLMMessage]:
    """Build system + user messages instructing JSON grounded generation with citations."""
    context = format_context_chunks(chunks)
    user_content = (
        f"Context chunks:\n\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Respond with the JSON object only."
    )
    return [
        LLMMessage(role="system", content=_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_content),
    ]


def build_corrective_messages(
    previous_messages: Sequence[LLMMessage],
    failed_output: str,
    errors: Sequence[str],
    allowed_chunk_ids: Sequence[str],
) -> list[LLMMessage]:
    """Append the failed response and a corrective instruction listing exact validation errors."""
    error_lines = "\n".join(f"- {err}" for err in errors)
    allowed = ", ".join(allowed_chunk_ids)
    correction = (
        "Your previous response failed citation/JSON validation:\n"
        f"{error_lines}\n\n"
        f"Allowed chunk_ids: {allowed}\n"
        "Fix all issues and return ONLY valid JSON matching the required schema. "
        "Copy each quote verbatim from its cited chunk text without paraphrasing or ellipsis. "
        "If the provided chunks do not support an answer, return "
        '{"answer": "", "refused": true, "citations": []}.'
    )
    return [
        *previous_messages,
        LLMMessage(role="assistant", content=failed_output),
        LLMMessage(role="user", content=correction),
    ]
