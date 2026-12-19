"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
import re
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _extract_json(content: str) -> dict:
    """Safely extract a JSON object from LLM output.

    LLMs sometimes wrap JSON in markdown fences or prepend the word ``json``.
    This helper searches for the first ``{...}`` block and attempts to parse it.
    If parsing fails, an empty dict is returned.
    """
    # Remove common markdown fences and leading identifiers
    cleaned = content.strip().strip('`').removeprefix('json').strip()
    # Find the first JSON object using a regex that is tolerant of whitespace and newlines
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def summarize_meeting(transcript: str) -> dict:
    llm = get_chat_model(temperature=0.2)
    chunks = chunk_text(transcript) or [transcript]

    partials = []
    for chunk in chunks[:20]:
        resp = llm.invoke([
            ("system", "Summarize this meeting transcript segment in 3-5 bullet points."),
            ("user", chunk),
        ])
        partials.append(resp.content)

    resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    result = _extract_json(resp.content)
    if result:
        return result
    # Fallback: return raw content as summary with empty lists for decisions and actions
    return {"summary": resp.content, "decisions": [], "action_items": []}
