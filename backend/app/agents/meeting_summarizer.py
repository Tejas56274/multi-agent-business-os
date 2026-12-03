"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

This module provides a single public function ``summarize_meeting`` which:

1. Splits a potentially long transcript into manageable chunks (using ``chunk_text``).
2. Summarises each chunk via an LLM call.
3. Combines the partial summaries into a final JSON payload containing a high‑level
   ``summary``, a list of ``decisions`` and a list of ``action_items``.

The implementation now includes defensive handling for empty or malformed LLM
responses and a small amount of documentation / type hints to improve
readability and maintainability.
"""
import json
from typing import Any, Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _extract_json(content: str) -> Dict[str, Any]:
    """Return a JSON object from an LLM response.

    The LLM is instructed to reply with *JSON only*, but in practice it may
    include markdown fences, stray back‑ticks or the word ``json``.  This helper
    strips those artefacts and falls back to an empty structure on failure.
    """
    # Normalise the string – remove surrounding back‑ticks and an optional
    # leading ``json`` marker that some models emit.
    cleaned = content.strip().strip("`").removeprefix("json").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Return a safe default that matches the expected schema.
        return {"summary": content, "decisions": [], "action_items": []}


def summarize_meeting(transcript: str) -> Dict[str, Any]:
    """Summarise a meeting transcript.

    Parameters
    ----------
    transcript: str
        The full meeting transcript.

    Returns
    -------
    dict
        A dictionary with keys ``summary``, ``decisions`` and ``action_items``.
    """
    llm = get_chat_model(temperature=0.2)
    # ``chunk_text`` may return an empty list; fall back to the whole transcript.
    chunks: List[str] = chunk_text(transcript) or [transcript]

    partials: List[str] = []
    for chunk in chunks[:20]:
        resp = llm.invoke([
            ("system", "Summarize this meeting transcript segment in 3-5 bullet points."),
            ("user", chunk),
        ])
        partials.append(resp.content)

    # Combine the partial summaries.
    combine_resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    return _extract_json(combine_resp.content)
    