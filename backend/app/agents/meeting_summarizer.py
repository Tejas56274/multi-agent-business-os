"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_json_response(content: str) -> str:
    """Strip markdown fences and optional language identifiers from LLM output.

    The LLM often returns JSON wrapped in backticks or prefixed with "json".
    This function removes those artifacts and returns a clean JSON string.
    """
    cleaned = content.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:]
    return cleaned.strip()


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
        # Fallback: return raw content as summary with empty lists for other fields
        return {"summary": resp.content, "decisions": [], "action_items": []}
