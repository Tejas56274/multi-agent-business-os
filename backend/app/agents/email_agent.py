"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` generates a reply to an existing thread based on an instruction.

Both functions now share a small helper that extracts the subject line in a
case‑insensitive, whitespace‑tolerant way, improving robustness when the LLM
returns slightly different formatting.
"""

import re
from typing import Dict

from app.services.llm import complete


def _extract_subject_body(content: str) -> Dict[str, str]:
    """Return a ``subject`` and ``body`` extracted from LLM output.

    The LLM is instructed to start the email with a line like ``Subject: …``.
    In practice the line may contain extra spaces or use a different capital‑
    isation. This helper uses a regular expression that matches ``Subject:``
    case‑insensitively and captures everything that follows. If the pattern is
    not found, the whole first line is treated as the subject.
    """
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}

    first_line = lines[0]
    match = re.match(r"(?i)subject\s*:\s*(.*)", first_line)
    subject = match.group(1).strip() if match else first_line.strip()
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a business email.

    Parameters
    ----------
    intent: str
        The goal of the email (e.g., *request a meeting*).
    context: str
        Optional background information or previous thread content.
    tone: str
        Desired tone such as *formal*, *friendly*, etc.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    return _extract_subject_body(content)


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread: str
        The full email thread to which we are replying.
    instruction: str
        The user's instruction describing what the reply should achieve.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    return _extract_subject_body(content)
