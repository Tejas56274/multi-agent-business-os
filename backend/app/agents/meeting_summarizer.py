"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

The agent splits a transcript into chunks, summarises each chunk, and then combines the partial
summaries into a final JSON structure containing a high‑level summary, decisions and action items.
"""
import json
from typing import Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_json_response(content: str) -> str:
    """Strip markdown fences and optional ``json`` marker from LLM output.

    The LLM may return something like `````json\n{...}\n``` ```. This function removes the
    surrounding back‑ticks, any leading ``json`` keyword and surrounding whitespace, returning a
    plain JSON string ready for ``json.loads``.
    """
    cleaned = content.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


def summarize_meeting(transcript: str) -> Dict[str, object]:
    """Summarise a meeting transcript.

    The function performs a simple map‑reduce style summarisation: each chunk of the transcript
    is summarised individually, then the partial summaries are combined into a final JSON payload.
    """
    llm = get_chat_model(temperature=0.2)
    chunks: List[str] = chunk_text(transcript) or [transcript]

    partials: List[str] = []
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
    cleaned = _clean_json_response(resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback to a minimal structure if the LLM does not obey the JSON contract.
        return {"summary": resp.content, "decisions": [], "action_items": []}
