"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _extract_json_from_response(text: str) -> str:
    """Strip markdown fences, backticks, and optional leading "json" token.

    Returns the substring starting at the first "{" character, suitable for
    ``json.loads``.
    """
    cleaned = text.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    brace_index = cleaned.find("{")
    if brace_index != -1:
        cleaned = cleaned[brace_index:]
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
    try:
        json_text = _extract_json_from_response(resp.content)
        return json.loads(json_text)
    except json.JSONDecodeError:
        return {"summary": resp.content, "decisions": [], "action_items": []}
