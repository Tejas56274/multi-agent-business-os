"""Email Assistant — drafting and replying with tone control.

Provides functions to draft new emails and reply to existing threads using the LLM service.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


def _clean_json_response(content: str) -> str:
    """Return a plain JSON string from an LLM response.

    The LLM may wrap the JSON in markdown fences (```json ... ```) or prepend the word
    ``json``. This helper removes those wrappers and any surrounding back‑ticks.
    """
    # Remove surrounding back‑ticks and whitespace
    cleaned = content.strip().strip("`")
    # Remove a leading "json" marker (case‑insensitive)
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email.

    Args:
        intent: The purpose of the email (e.g., "request a meeting").
        context: Optional background information or previous thread.
        tone: Desired tone such as "formal" or "friendly".

    Returns:
        A dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    cleaned = _clean_json_response(content)
    lines = cleaned.splitlines()
    subject = lines[0].removeprefix("Subject:").strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    Args:
        thread: The full email thread to which we are replying.
        instruction: The user's instruction for the reply content.

    Returns:
        A dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    cleaned = _clean_json_response(content)
    lines = cleaned.splitlines()
    subject = lines[0].removeprefix("Subject:").strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
