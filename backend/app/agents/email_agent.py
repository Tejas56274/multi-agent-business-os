"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions rely on the LLM ``complete`` helper and expect the model to return
plain text where the first line starts with ``Subject:`` followed by a blank line
and the body. The original implementation used ``str.removeprefix`` which works
only when the prefix matches exactly. In practice the LLM may emit variations
such as ``Subject :`` or include leading/trailing whitespace. The updated code
adds a small parsing helper that extracts the subject line in a case‑insensitive
and whitespace‑tolerant manner, falling back to an empty string when no subject
is found. This makes the agents more resilient to minor formatting differences
without changing their external behaviour.
"""
from __future__ import annotations

import re
from typing import Dict

from app.services.llm import complete


def _parse_email_response(content: str) -> Dict[str, str]:
    """Extract ``subject`` and ``body`` from LLM output.

    The LLM is instructed to start the response with ``Subject: <text>`` on the
    first line, then a blank line, then the body. This helper tolerates variations
    such as extra spaces around the colon and leading/trailing whitespace.
    If a subject line cannot be identified, ``subject`` is returned as an empty
    string and the whole content is treated as the body.
    """
    lines = content.splitlines()
    if not lines:
        return {"subject": "", "body": ""}

    # Use a regex that matches "Subject" (case‑insensitive) followed by optional
    # spaces, a colon, optional spaces, then captures the rest of the line.
    subject_match = re.match(r"^\s*subject\s*:\s*(.*)$", lines[0], re.IGNORECASE)
    if subject_match:
        subject = subject_match.group(1).strip()
        body = "\n".join(lines[1:]).strip()
    else:
        # No recognizable subject line – treat the whole content as body.
        subject = ""
        body = "\n".join(lines).strip()
    return {"subject": subject, "body": body}


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a new email based on an intent, optional context and tone.

    Returns a dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    return _parse_email_response(content)


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an existing email thread.

    The LLM is asked to produce a subject line starting with ``Subject: Re:``
    followed by a blank line and the email body. The parsing logic is the same
    as for ``draft_email``.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    return _parse_email_response(content)
    }
    