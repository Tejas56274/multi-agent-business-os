"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions now use a shared helper ``_extract_subject_body`` that reliably
removes possible Markdown fences, optional ``json`` prefixes and extracts the
subject line (prefixed with ``Subject:``) and the remaining body. This makes the
parsing tolerant to variations in LLM output while keeping the original
behaviour unchanged.
"""
from __future__ import annotations

import re
from typing import Tuple

from app.services.llm import complete


def _extract_subject_body(content: str) -> Tuple[str, str]:
    """Return a ``(subject, body)`` tuple from raw LLM output.

    The LLM is instructed to start the email with ``Subject: <title>`` followed
    by a blank line and the body. In practice the model may wrap the whole
    response in Markdown fences (````` or ``````) and may prepend the word
    ``json``. This helper normalises the string before extracting the parts.

    Args:
        content: Raw string returned by the LLM.

    Returns:
        A tuple where the first element is the subject (empty string if not
        found) and the second element is the body (empty string if not found).
    """
    # Remove surrounding markdown fences (``` or ````) and optional ``json`` prefix
    cleaned = content.strip()
    # Strip leading/trailing backticks and optional language identifier
    cleaned = re.sub(r"^```\w*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = cleaned.strip()
    # Remove a leading ``json`` marker that some prompts add
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()

    lines = cleaned.splitlines()
    if not lines:
        return "", ""

    # The first line should start with "Subject:" – be tolerant of missing colon
    first = lines[0].strip()
    if first.lower().startswith("subject"):
        # Split on the first ':' if present, otherwise on the first whitespace
        if ":" in first:
            subject = first.split(":", 1)[1].strip()
        else:
            subject = first[len("subject"):].strip()
    else:
        subject = ""

    body = "\n".join(lines[1:]).strip()
    return subject, body


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a new business email.

    The LLM is prompted to produce a subject line prefixed with ``Subject:``
    followed by a blank line and the email body. The result is parsed with
    ``_extract_subject_body`` to guard against formatting variations.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    subject, body = _extract_subject_body(content)
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an existing email thread.

    The LLM is asked to start the reply with ``Subject: Re: ...``. The parsing
    logic mirrors ``draft_email`` for consistency.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    subject, body = _extract_subject_body(content)
    return {"subject": subject, "body": body}
