"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a subject and body from an intent, context and tone.
- ``reply_email`` generates a reply to an existing thread.

Both functions now use a more robust subject‑line extraction that tolerates leading whitespace,
case variations and missing prefixes, improving reliability of the returned dict.
"""

from __future__ import annotations

import re
from typing import Dict

from app.services.llm import complete


_SUBJECT_RE = re.compile(r"^\s*subject\s*:\s*(.*)$", re.IGNORECASE)


def _extract_subject_and_body(content: str) -> Dict[str, str]:
    """Return a ``{"subject": ..., "body": ...}`` mapping from LLM output.

    The LLM is instructed to place the subject on the first line prefixed with
    ``Subject:``.  Real‑world responses can contain extra whitespace, different
    capitalisation or even omit the prefix.  This helper extracts the first line
    that looks like a subject line and treats the remainder as the body.
    """
    lines = content.splitlines()
    subject = ""
    body_lines: list[str] = []
    for i, line in enumerate(lines):
        match = _SUBJECT_RE.match(line)
        if match:
            subject = match.group(1).strip()
            body_lines = lines[i + 1 :]
            break
    else:
        # No explicit subject line – treat the whole content as body.
        body_lines = lines
    body = "\n".join(body_lines).strip()
    return {"subject": subject, "body": body}


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a business email.

    Parameters
    ----------
    intent:
        The purpose of the email (e.g., "request a meeting").
    context:
        Optional background information; ``"(none)"`` is used if empty.
    tone:
        Desired tone such as "formal" or "friendly".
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
    return _extract_subject_and_body(content)


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an email thread.

    The LLM is asked to start the reply with ``Subject: Re: ...``.  The same
    robust extraction logic as ``draft_email`` is applied.
    """
    content = await complete([
        (
            "system",
            "Write a reply to the email thread following the user's instruction. "
            "First line: 'Subject: Re: ...', then blank line, then body.",
        ),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    return _extract_subject_and_body(content)
