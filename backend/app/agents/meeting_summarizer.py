"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

The ``summarize_meeting`` function splits a transcript into manageable chunks, asks the LLM to
summarize each chunk, then combines those partial summaries into a final JSON structure
containing a high‑level summary, decisions and action items.
"""
from __future__ import annotations

import json
from typing import Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_llm_response(text: str) -> str:
    """Remove surrounding markdown fences and optional ``json`` prefix.

    The LLM sometimes returns responses wrapped in backticks or prefixed with the word
    ``json``. This helper normalises the string so it can be parsed safely.
    """
    return text.strip().strip("`").removeprefix("json").strip()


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
        If the LLM response cannot be parsed as JSON, a fallback dictionary with the raw
        content as ``summary`` and empty ``decisions`` / ``action_items`` is returned.
    """
    llm = get_chat_model(temperature=0.2)
    # Split the transcript; ``chunk_text`` may return an empty list, so fall back to the whole text.
    chunks: List[str] = chunk_text(transcript) or [transcript]

    partials: List[str] = []
    for chunk in chunks[:20]:
        resp = llm.invoke([
            ("system", "Summarize this meeting transcript segment in 3-5 bullet points."),
            ("user", chunk),
        ])
        partials.append(resp.content)

    combined_resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    cleaned = _clean_llm_response(combined_resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Graceful fallback – keep the raw LLM output as the summary.
        return {"summary": combined_resp.content, "decisions": [], "action_items": []}
