"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_json_response(text: str) -> str:
    """Normalize LLM JSON output by stripping markdown fences and language tags.

    Handles responses like ```json { ... } ``` or a leading "json" word.
    Returns a clean JSON string ready for ``json.loads``.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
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
    text = _clean_json_response(resp.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback to raw content if JSON parsing fails
        return {"summary": resp.content, "decisions": [], "action_items": []}
