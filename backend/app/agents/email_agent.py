"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` generates a reply to an existing email thread based on an instruction.

Both functions call the LLM service and then parse the returned text into a ``subject`` and ``body``.
The parsing logic has been hardened to correctly handle variations such as missing ``Subject:`` prefixes
or extra whitespace.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email.

    Parameters
    ----------
    intent: str
        The goal of the email (e.g., "request a meeting").
    context: str
        Optional background information or previous thread content.
    tone: str
        Desired tone (e.g., "formal", "friendly").

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where ``subject`` is the first line
        after the ``Subject:`` marker and ``body`` is the remainder of the message.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    # Split into lines and extract the subject robustly.
    lines = content.splitlines()
    if lines:
        # ``partition`` always returns a 3‑tuple; we take the part after the first colon.
        _, _, subject_part = lines[0].partition(":")
        subject = subject_part.strip()
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread: str
        The full email thread to which we are replying.
    instruction: str
        The user's instruction describing the desired reply content.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` parsed from the LLM output.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    if lines:
        _, _, subject_part = lines[0].partition(":")
        subject = subject_part.strip()
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
