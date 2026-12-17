"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

The workflow:
1. Split the transcript into manageable chunks (fallback to the whole transcript).
2. Summarize each chunk into 3‑5 bullet points.
3. Combine the partial summaries into a final JSON structure containing a summary, decisions, and action items.
"""
import json
from typing import List, Dict

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_llm_response(text: str) -> str:
    """Strip markdown fences and optional ``json`` prefix from LLM output.

    The LLM may return content wrapped in backticks or prefixed with the word
    ``json``. This helper normalises the string so ``json.loads`` can be applied
    safely.
    """
    cleaned = text.strip().strip("`")
    # Remove a leading ``json`` token (case‑insensitive) if present
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


def summarize_meeting(transcript: str) -> Dict[str, object]:
    """Summarize a meeting transcript.

    Parameters
    ----------
    transcript:
        Full text of the meeting.

    Returns
    -------
    dict
        ``{"summary": str, "decisions": List[str], "action_items": List[dict]}``
        If the LLM response cannot be parsed as JSON, a fallback dictionary with
        the raw content as ``summary`` and empty ``decisions``/``action_items`` is
        returned.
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

    # If no partials were generated (e.g., empty transcript), return a sensible default
    if not partials:
        return {"summary": "", "decisions": [], "action_items": []}

    resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    text = _clean_llm_response(resp.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Graceful degradation – keep the raw combined summary
        return {"summary": resp.content, "decisions": [], "action_items": []}
