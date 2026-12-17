"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions return a ``dict`` with ``subject`` and ``body`` keys.
"""
from __future__ import annotations

import re
from typing import Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email.

    Parameters
    ----------
    intent:
        The purpose of the email (e.g., "request a meeting").
    context:
        Optional background information or previous correspondence.
    tone:
        Desired tone such as "formal", "friendly", etc.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where ``subject`` is the text after the
        ``Subject:`` prefix (if present) and ``body`` is the remaining content.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    # Extract subject robustly – tolerate missing prefix or extra whitespace
    subject_line = lines[0] if lines else ""
    subject_match = re.match(r"\s*Subject:\s*(.*)", subject_line, re.IGNORECASE)
    subject = subject_match.group(1).strip() if subject_match else subject_line.strip()
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread:
        The full email thread to which we are replying.
    instruction:
        The user's instruction describing the desired reply content.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` with the same parsing rules as ``draft_email``.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    subject_line = lines[0] if lines else ""
    subject_match = re.match(r"\s*Subject:\s*(.*)", subject_line, re.IGNORECASE)
    subject = subject_match.group(1).strip() if subject_match else subject_line.strip()
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
