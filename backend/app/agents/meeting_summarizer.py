"""Map-reduce summarization of meeting transcripts with action-item extraction."""
import json
import re
from app.services.rag.chunker import chunk_text
from app.services.llm import get_chat_model


def _clean_llm_output(text: str) -> str:
    """Strip markdown fences and optional language identifiers from LLM output.

    The LLM may return JSON wrapped in ```json ... ``` or plain backticks.
    This helper normalises the string so ``json.loads`` can succeed.
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^`{3,}\s*|\s*`{3,}$", "", cleaned)
    cleaned = re.sub(r"^json\s*", "", cleaned, flags=re.IGNORECASE)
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
    cleaned = _clean_llm_output(resp.content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"summary": resp.content, "decisions": [], "action_items": []}
