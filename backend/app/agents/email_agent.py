"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions rely on the LLM ``complete`` helper and return a dictionary with
``subject`` and ``body`` keys.

The original implementation extracted the subject line using ``str.removeprefix``
which only works when the line *exactly* starts with ``"Subject:"``.  Real LLM
outputs may contain leading whitespace, different capitalisation (e.g.
"subject:"), or the prefix may be missing entirely.  The updated code normalises
the first line case‑insensitively, strips any leading/trailing whitespace and
falls back to an empty subject when the prefix is absent.  This makes the
functions more tolerant to variations in LLM output while preserving the
existing public interface.
"""
from __future__ import annotations

from app.services.llm import complete


def _extract_subject(lines: list[str]) -> str:
    """Return a cleaned subject line from LLM output.

    The function looks at the first line of *lines* and removes a leading
    ``"Subject:"`` prefix in a case‑insensitive manner.  Whitespace around the
    prefix and the resulting subject is stripped.  If the first line does not
    contain the prefix, the whole line is returned (trimmed).  An empty list
    yields an empty string.
    """
    if not lines:
        return ""
    first = lines[0].strip()
    # Detect "Subject:" prefix case‑insensitively
    prefix = "subject:"
    if first.lower().startswith(prefix):
        return first[len(prefix) :].strip()
    return first


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a business email.

    Parameters
    ----------
    intent: str
        The goal of the email (e.g., "request a meeting").
    context: str
        Optional background or thread information; ``"(none)"`` is used when
        empty.
    tone: str
        Desired tone such as "formal", "friendly", etc.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where *subject* is the first
        line of the LLM response (with the ``Subject:`` prefix removed) and
        *body* contains the remaining content.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    subject = _extract_subject(lines)
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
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
        ``{"subject": <subject>, "body": <body>}`` with the subject line cleaned
        in the same robust way as :func:`draft_email`.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    subject = _extract_subject(lines)
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
