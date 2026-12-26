"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions now include explicit type hints and more defensive parsing of the LLM response.
"""
from __future__ import annotations

from typing import Awaitable, Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Awaitable[Dict[str, str]]:
    """Generate a draft email.

    The LLM is prompted to return the subject on the first line prefixed with
    ``Subject: `` followed by a blank line and the body.  The function now
    defensively extracts the subject – if the prefix is missing the subject is
    returned as an empty string and the whole content is treated as the body.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}

    first = lines[0]
    if first.lower().startswith("subject:"):
        subject = first[len("Subject:"):].strip()
        body = "\n".join(lines[1:]).strip()
    else:
        # Fallback: treat the entire content as body when the expected prefix is absent
        subject = ""
        body = "\n".join(lines).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Awaitable[Dict[str, str]]:
    """Compose a reply to an email thread.

    The LLM should output a subject line starting with ``Subject: `` followed by a
    blank line and the reply body.  Parsing mirrors ``draft_email`` and is tolerant
    of missing prefixes.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}

    first = lines[0]
    if first.lower().startswith("subject:"):
        subject = first[len("Subject:"):].strip()
        body = "\n".join(lines[1:]).strip()
    else:
        subject = ""
        body = "\n".join(lines).strip()
    return {"subject": subject, "body": body}
