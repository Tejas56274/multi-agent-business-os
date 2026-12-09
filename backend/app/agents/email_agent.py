"""Email Assistant — drafting and replying with tone control.

Provides functions to draft new emails and reply to existing threads.
Both functions parse the LLM response to extract a subject line and body.
The parsing is now more robust: it tolerates missing 'Subject:' prefixes,
case variations, and leading empty lines.
"""
from app.services.llm import complete


def _parse_email_response(content: str) -> dict:
    """Extract ``subject`` and ``body`` from LLM output.

    The LLM is instructed to start with a line like ``Subject: <text>``.
    In practice the prefix may be missing, have different casing, or be
    preceded by blank lines. This helper normalises the output so callers
    receive a clean ``subject`` string and the remaining ``body``.
    """
    # Split into lines, discard completely empty lines at the start/end
    lines = [ln.rstrip() for ln in content.splitlines() if ln.strip() != ""]
    if not lines:
        return {"subject": "", "body": ""}

    first = lines[0]
    # Handle optional "Subject:" prefix (case‑insensitive)
    if first.lower().startswith("subject:"):
        subject = first.split(":", 1)[1].strip()
    else:
        subject = first.strip()

    body = "\n".join(lines[1:]).strip()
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

    Returns a dictionary with ``subject`` and ``body`` keys.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    return _parse_email_response(content)
