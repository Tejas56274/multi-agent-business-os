"""Map‑reduce summarization of meeting transcripts with action‑item extraction.

The agent splits a transcript into chunks, asks an LLM to summarise each
chunk, then combines the partial summaries into a final JSON payload.
"""
import json
from typing import Any, Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def summarize_meeting(transcript: str) -> Dict[str, Any]:
    """Summarise *transcript* and extract decisions and action items.

    The function returns a dictionary with keys ``summary``, ``decisions`` and
    ``action_items``.  If the LLM response cannot be parsed as JSON, a fallback
    structure containing the raw content is returned.
    """
    llm = get_chat_model(temperature=0.2)
    chunks: List[str] = chunk_text(transcript) or [transcript]

    partials: List[str] = []
    for chunk in chunks[:20]:
        resp = llm.invoke([
            ("system", "Summarize this meeting transcript segment in 3-5 bullet points."),
            ("user", chunk),
        ])
        partials.append(getattr(resp, "content", ""))

    resp = llm.invoke([
        ("system", 'Combine the partial summaries. Reply with JSON only: '
                   '{"summary": "...", "decisions": ["..."], "action_items": [{"owner": "", "task": "", "due": ""}]}'),
        ("user", "\n\n".join(partials)),
    ])
    raw = getattr(resp, "content", "")
    text = raw.strip().strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Graceful fallback – preserve whatever the model returned.
        return {"summary": raw, "decisions": [], "action_items": []}
