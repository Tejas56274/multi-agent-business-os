"""Email Assistant — drafting and replying with tone control.

Provides two async helpers:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions return a ``dict`` with ``subject`` and ``body`` keys.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email.

    Parameters
    ----------
    intent:
        A short description of the email's purpose (e.g. "request a meeting").
    context:
        Optional background information or previous correspondence. If empty,
        a placeholder ``"(none)"`` is sent to the LLM.
    tone:
        Desired tone such as "formal", "friendly", or "concise".

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where ``subject`` is the text
        after the ``Subject:`` prefix and ``body`` is the remaining content.
    """
    content = await complete([
        (
            "system",
            f"You draft business emails in a {tone} tone. "
            "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
            "Be concise; no placeholders left unfilled unless unavoidable.",
        ),
        (
            "user",
            f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}",
        ),
    ])
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}
    # Extract subject – be tolerant if the LLM omits the exact prefix.
    first_line = lines[0].strip()
    subject = first_line[8:].strip() if first_line.lower().startswith("subject:") else first_line
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread:
        The full email thread to which we are responding.
    instruction:
        The user's instruction describing the desired reply content.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` with the same parsing rules as
        :func:`draft_email`.
    """
    content = await complete([
        (
            "system",
            "Write a reply to the email thread following the user's instruction. "
            "First line: 'Subject: Re: ...', then a blank line, then the body.",
        ),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}
    first_line = lines[0].strip()
    subject = (
        first_line[8:].strip()
        if first_line.lower().startswith("subject:")
        else first_line
    )
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
