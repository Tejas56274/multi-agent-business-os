"""Map-reduce summarization of meeting transcripts with action-item extraction.

This module calls an LLM to produce partial bullet‑point summaries for each chunk of a
transcript and then asks the model to combine those partials into a final JSON payload.
The original implementation stripped backticks and a leading ``json`` literal in a very
strict way, which could fail if the model returns markdown fences, capitalised ``JSON``,
or extra whitespace. The updated version adds a small helper ``_clean_json`` that
robustly removes markdown fences, optional ``json`` prefixes (case‑insensitive), and
trims surrounding whitespace before ``json.loads`` is called.
"""
import json
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_json(raw: str) -> str:
    """Return a JSON string stripped of markdown fences and optional ``json`` prefixes.

    The LLM may wrap the JSON in ``````, ````json```, or prepend the word ``json``
    (any capitalisation). This helper normalises the content so ``json.loads`` can
    reliably parse it.
    """
    # Remove surrounding markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # Strip leading and trailing fence lines
        cleaned = cleaned.strip("`")
        cleaned = cleaned.strip()
    # Remove an optional leading "json" (case‑insensitive)
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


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
    cleaned = _clean_json(resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback to a minimal structure if parsing fails
        return {"summary": resp.content, "decisions": [], "action_items": []}
}
