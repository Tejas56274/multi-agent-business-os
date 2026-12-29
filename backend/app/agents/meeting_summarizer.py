"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

The agent splits a transcript into chunks, asks the LLM to summarise each chunk, then
combines the partial summaries into a final JSON payload containing a high‑level
summary, decisions and action items.

Improvements:
- Added type hints for clarity.
- Centralised JSON cleaning logic (similar to email_agent) to robustly handle
  markdown fences or a leading ``json`` token.
- Guarded against empty ``partials`` which could cause the combine step to send
  an empty user message.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_llm_json(content: str) -> str:
    """Strip markdown fences and an optional leading ``json`` marker.

    LLMs sometimes wrap JSON in backticks or prepend the word ``json``. This helper
    normalises the response so ``json.loads`` succeeds.
    """
    cleaned = content.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


def summarize_meeting(transcript: str) -> Dict[str, Any]:
    """Summarise a meeting transcript.

    Returns a dictionary with keys ``summary``, ``decisions`` and ``action_items``.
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

    # If for any reason we have no partials, fall back to a simple summary.
    if not partials:
        return {"summary": transcript[:200] + ("..." if len(transcript) > 200 else ""), "decisions": [], "action_items": []}

    combine_resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    cleaned = _clean_llm_json(combine_resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Graceful degradation: return the raw LLM output as the summary.
        return {"summary": combine_resp.content, "decisions": [], "action_items": []}
