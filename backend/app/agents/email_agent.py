"""Email Assistant — drafting and replying with tone control.

Provides two async functions:
- ``draft_email`` creates a new email given an intent, context and desired tone.
- ``reply_email`` composes a reply to an existing thread based on an instruction.

Both functions parse the LLM response which is expected to start with a line
``Subject: <subject>`` followed by a blank line and the body.  The original
implementation assumed the prefix was always present, which could raise
incorrect subjects or empty bodies when the model deviates slightly.  The
updated code adds defensive checks while preserving the original behaviour
when the format is correct.
"""
from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Draft a business email.

    Parameters
    ----------
    intent: str
        The purpose of the email (e.g., "request a meeting").
    context: str
        Optional background information or previous thread content.
    tone: str
        Desired tone such as "formal", "friendly", etc.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}``
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    if lines and lines[0].strip().lower().startswith("subject:"):
        subject = lines[0].split(":", 1)[1].strip()
        body = "\n".join(lines[1:]).strip()
    else:
        # Fallback: treat the whole content as body when the model omits the prefix
        subject = ""
        body = content.strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an existing email thread.

    Parameters
    ----------
    thread: str
        The full email thread to which we are replying.
    instruction: str
        User instruction describing the desired reply content.

    Returns
    -------
    dict
        ``{"subject": <subject>, "body": <body>}``
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    if lines and lines[0].strip().lower().startswith("subject:"):
        subject = lines[0].split(":", 1)[1].strip()
        body = "\n".join(lines[1:]).strip()
    else:
        subject = ""
        body = content.strip()
    return {"subject": subject, "body": body}
