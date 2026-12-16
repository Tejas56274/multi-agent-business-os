"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions return a ``dict`` with ``subject`` and ``body`` keys.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email.

    The LLM is prompted to return the subject on the first line prefixed with
    ``Subject: `` followed by a blank line and the body. The function parses the
    response and returns a dictionary with ``subject`` and ``body`` entries.
    """
    content = await complete([
        (
            "system",
            f"You draft business emails in a {tone} tone. "
            "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
            "Be concise; no placeholders left unfilled unless unavoidable.",
        ),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    # Find the first line that looks like a subject header (case‑insensitive).
    subject_line = ""
    body_start_index = 1
    if lines:
        first = lines[0]
        if first.lower().startswith("subject:"):
            subject_line = first[len("Subject:"):].strip()
        else:
            # Fallback: treat the first line as the subject.
            subject_line = first.strip()
            body_start_index = 0
    body = "\n".join(lines[body_start_index:]).strip()
    return {"subject": subject_line, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an email thread.

    The LLM is asked to produce a subject line that starts with ``Subject: Re:``
    followed by a blank line and the email body. The parsing mirrors
    ``draft_email`` but is tolerant of missing prefixes.
    """
    content = await complete([
        (
            "system",
            "Write a reply to the email thread following the user's instruction. "
            "First line: 'Subject: Re: ...', then blank line, then body.",
        ),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    subject_line = ""
    body_start_index = 1
    if lines:
        first = lines[0]
        if first.lower().startswith("subject:"):
            subject_line = first[len("Subject:"):].strip()
        else:
            subject_line = first.strip()
            body_start_index = 0
    body = "\n".join(lines[body_start_index:]).strip()
    return {"subject": subject_line, "body": body}
