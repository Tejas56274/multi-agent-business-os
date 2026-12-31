"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, optional context and a desired tone.
- ``reply_email`` composes a reply to an existing email thread based on an instruction.

Both functions rely on the LLM ``complete`` helper and return a dictionary with ``subject`` and ``body`` keys.
"""
from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a business email.

    Parameters
    ----------
    intent: str
        A short description of the email's purpose (e.g., "request a meeting").
    context: str
        Optional background information or previous correspondence. If empty, a placeholder is used.
    tone: str
        Desired tone for the email (e.g., "formal", "friendly").

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}`` where ``subject`` is the first line of the LLM output
        (with the leading ``Subject:`` stripped) and ``body`` contains the remaining text.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    # Extract subject robustly – handle missing prefix or extra whitespace
    if lines:
        first = lines[0].strip()
        if first.lower().startswith("subject:"):
            subject = first[len("Subject:"):].strip()
        else:
            subject = first
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread: str
        The full email thread to which we are replying.
    instruction: str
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
    lines = content.splitlines()
    if lines:
        first = lines[0].strip()
        if first.lower().startswith("subject:"):
            subject = first[len("Subject:"):].strip()
        else:
            subject = first
    else:
        subject = ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}
