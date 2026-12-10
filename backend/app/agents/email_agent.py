"""Email Assistant — drafting and replying with tone control.

Provides two async helpers:
* ``draft_email`` – creates a new email given an intent, optional context and a desired tone.
* ``reply_email`` – composes a reply to an existing thread based on an instruction.

Both helpers return a ``dict`` with ``subject`` and ``body`` keys. The original implementation assumed the LLM always returned a line starting with ``Subject:`` which could raise unexpected results if the model deviates. The updated version adds a small parsing utility that safely extracts the subject line (case‑insensitive) and treats the remainder as the body, falling back to sensible defaults when the expected format is missing.
"""
from __future__ import annotations

from typing import Dict, List

from app.services.llm import complete


def _parse_email_content(content: str) -> Dict[str, str]:
    """Extract ``subject`` and ``body`` from raw LLM output.

    The LLM is instructed to start the email with a line like ``Subject: <text>``.
    However, the model may omit the prefix, add extra whitespace, or include
    markdown fences. This helper:

    1. Strips surrounding backticks and optional ``json`` markers.
    2. Splits the text into lines.
    3. Looks for the first line that *starts* with ``Subject:`` (case‑insensitive).
    4. Returns the cleaned subject and the remaining lines as the body.
    5. If no subject line is found, returns an empty subject and the full text as the body.
    """
    # Remove surrounding markdown fences or backticks that some LLMs add.
    cleaned = content.strip().strip("`").removeprefix("json").strip()
    lines: List[str] = cleaned.splitlines()
    if not lines:
        return {"subject": "", "body": ""}

    # Find the first line that looks like a subject header.
    subject_line_index = None
    for i, line in enumerate(lines):
        if line.lower().startswith("subject:"):
            subject_line_index = i
            break

    if subject_line_index is not None:
        subject = lines[subject_line_index][len("Subject:"):].strip()
        # Body is everything after the subject line.
        body_lines = lines[subject_line_index + 1 :]
    else:
        # No explicit subject – treat the whole content as body.
        subject = ""
        body_lines = lines

    body = "\n".join(body_lines).strip()
    return {"subject": subject, "body": body}


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a new business email.

    Parameters
    ----------
    intent: str
        The purpose of the email (e.g., "request a meeting").
    context: str
        Optional background information or previous correspondence.
    tone: str
        Desired tone such as "formal", "friendly", etc.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}``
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
    return _parse_email_content(content)


async def reply_email(thread: str, instruction: str) -> dict:
    """Compose a reply to an existing email thread.

    Parameters
    ----------
    thread: str
        The full email thread to which we are replying.
    instruction: str
        The user's instruction describing the desired reply content.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}``
    """
    content = await complete([
        (
            "system",
            "Write a reply to the email thread following the user's instruction. "
            "First line: 'Subject: Re: ...', then blank line, then body.",
        ),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    return _parse_email_content(content)
