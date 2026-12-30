"""Email Assistant — drafting and replying with tone control."""
from app.services.llm import complete


async def draft_email(intent: str, context: str, tone: str) -> dict:
    """Generate a business email draft.

    The LLM is instructed to return the subject on the first line prefixed with
    ``Subject: `` followed by a blank line and the body. This helper parses the
    response safely, returning empty strings when the expected parts are missing.
    """
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    lines = content.splitlines()
    # Extract subject – tolerate missing prefix or missing line
    subject_line = lines[0] if lines else ""
    subject = subject_line.removeprefix("Subject:").strip() if subject_line.lower().startswith("subject:") else subject_line.strip()
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
    """Generate a reply to an email thread.

    The LLM is asked to start with a ``Subject: Re: ...`` line followed by a
    blank line and the body. The parser mirrors the logic used in ``draft_email``
    for consistency and resilience.
    """
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    lines = content.splitlines()
    subject_line = lines[0] if lines else ""
    subject = subject_line.removeprefix("Subject:").strip() if subject_line.lower().startswith("subject:") else subject_line.strip()
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return {"subject": subject, "body": body}
