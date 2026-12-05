"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing email thread based on an instruction.

Both functions use the LLM ``complete`` helper and return a ``dict`` with ``subject`` and ``body`` keys.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Generate a new email.

    Parameters
    ----------
    intent:
        A short description of the email's purpose.
    context:
        Optional background information or previous thread content. If empty, a placeholder
        ``"(none)"`` is sent to the LLM.
    tone:
        Desired tone for the email (e.g., ``"formal"`` or ``"friendly"``).

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where ``subject`` is the first line of the
        LLM response (with the leading ``"Subject:"`` stripped) and ``body`` is the remaining
        content.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    # Split once to keep any blank lines inside the body intact.
    subject_line, _, body = content.partition("\n")
    subject = subject_line.removeprefix("Subject:").strip()
    body = body.strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Compose a reply to an existing email thread.

    Parameters
    ----------
    thread:
        The full email thread to which we are replying.
    instruction:
        The user's instruction describing what the reply should achieve.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` extracted from the LLM response.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    subject_line, _, body = content.partition("\n")
    subject = subject_line.removeprefix("Subject:").strip()
    body = body.strip()
    return {"subject": subject, "body": body}
