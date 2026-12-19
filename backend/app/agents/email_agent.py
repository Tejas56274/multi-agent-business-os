"""Email Assistant — drafting and replying with tone control.

Provides utilities to draft new emails or reply to existing threads, extracting the subject line and body from LLM output.
"""
from __future__ import annotations

from typing import Dict, Tuple

from app.services.llm import complete


def _parse_email_content(content: str) -> Tuple[str, str]:
    """Extract subject and body from LLM‑generated email text.

    The LLM is instructed to start the email with a line like ``Subject: <text>``.
    This helper is tolerant of minor deviations – if the first line does not
    contain the ``Subject:`` prefix, the whole first line is treated as the
    subject. The remaining lines constitute the body.
    """
    lines = content.splitlines()
    if not lines:
        return "", ""
    first = lines[0].strip()
    if first.lower().startswith("subject:"):
        subject = first.split(":", 1)[1].strip()
    else:
        subject = first
    body = "\n".join(lines[1:]).strip()
    return subject, body


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a new business email.

    Args:
        intent: The purpose of the email (e.g., "request a meeting").
        context: Optional background information or thread history.
        tone: Desired tone (e.g., "formal", "friendly").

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
    subject, body = _parse_email_content(content)
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    Args:
        thread: The full email thread to which we are replying.
        instruction: The user's instruction for the reply (e.g., "confirm the meeting").

    Returns:
        A dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    subject, body = _parse_email_content(content)
    return {"subject": subject, "body": body}
