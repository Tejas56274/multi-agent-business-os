"""Map-reduce summarization of meeting transcripts with action-item extraction.

The workflow:
1. Split the transcript into manageable chunks.
2. Summarize each chunk individually.
3. Combine partial summaries into a final JSON structure containing a summary,
   decisions and action items.

Improvements:
- More tolerant JSON extraction using a regular expression to capture the first
  JSON object in the LLM response, handling stray backticks or the word ``json``.
- Added explicit type hints and documentation for clarity.
"""
import json
import re
from typing import Dict, List

from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model

_JSON_EXTRACT_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _extract_json(text: str) -> str:
    """Return the first JSON object found in *text*.

    The LLM may wrap the JSON in backticks, prepend the word ``json``, or add
    surrounding commentary.  This helper isolates the raw JSON for ``json.loads``.
    If no JSON object is found, the original text is returned so the caller can
    decide how to handle the fallback.
    """
    match = _JSON_EXTRACT_RE.search(text)
    return match.group(0) if match else text


def summarize_meeting(transcript: str) -> Dict[str, object]:
    """Summarize a meeting transcript.

    Returns a dictionary with keys ``summary``, ``decisions`` and ``action_items``.
    If the LLM response cannot be parsed as JSON, a graceful fallback structure
    is provided.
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
    raw_text = resp.content.strip()
    json_text = _extract_json(raw_text)
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        # Fallback – return the raw LLM content as the summary with empty lists
        return {"summary": raw_text, "decisions": [], "action_items": []}
