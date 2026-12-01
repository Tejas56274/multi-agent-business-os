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
    ``Subject: `` followed by a blank line and the body.  The function parses
    this output safely – if the LLM does not follow the exact format we fall
    back to sensible defaults rather than raising an exception.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    # Extract subject – tolerant of missing prefix or extra whitespace
    if lines:
        first = lines[0].strip()
        subject = first.removeprefix("Subject:").strip() if first.lower().startswith("subject:") else first
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply to an existing email thread.

    The LLM is asked to start the reply with ``Subject: Re: ...``.  Parsing is
    defensive – if the expected prefix is missing we still return the first
    line as the subject.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    if lines:
        first = lines[0].strip()
        subject = first.removeprefix("Subject:").strip() if first.lower().startswith("subject:") else first
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return {"subject": subject, "body": body}
