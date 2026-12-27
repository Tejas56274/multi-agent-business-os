"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_llm_json(raw: str) -> str:
    """Normalize LLM JSON output by stripping markdown fences and a leading ``json`` marker.

    This mirrors the helper used in the multi‑agent supervisor, ensuring consistent
    handling of varied LLM formatting.
    """
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().lower().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.lower().startswith("json"):
        text = text[4:].strip()
    return text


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
    cleaned = _clean_llm_json(resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"summary": resp.content, "decisions": [], "action_items": []}
