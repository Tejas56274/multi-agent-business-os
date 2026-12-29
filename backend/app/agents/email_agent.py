"""Email Assistant — drafting and replying with tone control.

Provides two async helpers:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing thread following an instruction.

Both functions now share a small utility to clean the LLM response, handling optional markdown fences and a leading ``json`` marker, making the parsing more tolerant.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


def _clean_llm_json(content: str) -> str:
    """Return a JSON string stripped of markdown fences and optional ``json`` prefix.

    The LLM may wrap the JSON in backticks or prepend the word ``json``. This helper
    normalises the output so that ``json.loads`` works reliably.
    """
    cleaned = content.strip().strip("`")
    # Remove a leading "json" token that some models emit (case‑insensitive).
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Generate a subject and body for a new email.

    The LLM is instructed to return the subject on the first line prefixed with
    ``Subject: `` followed by a blank line and the body.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    subject = ""
    if lines:
        subject = lines[0].removeprefix("Subject:").strip()
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Compose a reply to an existing email thread.

    The LLM should output a subject line starting with ``Subject: Re:`` followed by a blank line and the body.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    cleaned = _clean_llm_json(content)
    lines = cleaned.splitlines()
    subject = ""
    if lines:
        subject = lines[0].removeprefix("Subject:").strip()
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
