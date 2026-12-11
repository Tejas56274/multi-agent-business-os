"""Email Assistant — drafting and replying with tone control.

Provides functions to draft new emails and reply to existing threads.
Improved parsing of the subject line to handle leading whitespace or missing
"Subject:" prefix gracefully, and added type hints for better readability.
"""
from __future__ import annotations

from typing import Dict

from app.services.llm import complete


def _extract_subject_and_body(content: str) -> tuple[str, str]:
    """Return a (subject, body) tuple from LLM output.

    The LLM is instructed to start the email with a line like
    ``Subject: <title>`` followed by a blank line and the body.  In practice the
    model may add leading whitespace or omit the exact prefix.  This helper
    normalises the output:

    * Strips surrounding whitespace and optional markdown fences.
    * Finds the first line that contains the word ``Subject`` (case‑insensitive).
    * Returns the text after the colon as the subject, or an empty string if
      none is found.
    * The body consists of everything after that line.
    """
    # Clean up possible markdown fences or backticks
    cleaned = content.strip().strip("`").removeprefix("json").strip()
    lines = cleaned.splitlines()
    if not lines:
        return "", ""

    # Locate the subject line – allow optional leading whitespace and case
    subject_line_index = 0
    subject = ""
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.lower().startswith("subject:"):
            subject = stripped[len("subject:"):].strip()
            subject_line_index = i
            break
    else:
        # No explicit subject line; treat the first line as the subject
        subject = lines[0].strip()
        subject_line_index = 0

    # Body is everything after the subject line
    body_lines = lines[subject_line_index + 1 :]
    body = "\n".join(body_lines).strip()
    return subject, body


async def draft_email(intent: str, context: str, tone: str) -> Dict[str, str]:
    """Draft a business email based on an intent, optional context and tone.

    Returns a dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    subject, body = _extract_subject_and_body(content)
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> Dict[str, str]:
    """Generate a reply email for an existing thread.

    The LLM is asked to start with ``Subject: Re: ...``.  The parsing logic is
    tolerant of minor formatting variations.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    subject, body = _extract_subject_and_body(content)
    return {"subject": subject, "body": body}
