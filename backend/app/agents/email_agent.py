"""Email Assistant — drafting and replying with tone control."""
import re
from app.services.llm import complete


def _clean_llm_output(text: str) -> str:
    """Remove common markdown wrappers and leading identifiers.

    LLMs often wrap JSON in backticks or a ``json`` code fence. This helper
    strips those wrappers and any surrounding whitespace, returning the raw
    JSON string ready for parsing.
    """
    # Strip surrounding whitespace first
    cleaned = text.strip()
    # Remove surrounding backticks (```, ```` etc.)
    cleaned = re.sub(r"^`{3,}\s*|\s*`{3,}$", "", cleaned)
    # Remove an optional leading language identifier like 'json'
    cleaned = re.sub(r"^json\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def draft_email(intent: str, context: str, tone: str) -> dict:
    content = await complete([
        ("system",
         f"You draft business emails in a {tone} tone. "
         "Return the subject on the first line prefixed 'Subject: ', then a blank line, then the body. "
         "Be concise; no placeholders left unfilled unless unavoidable."),
        ("user", f"Goal: {intent}\n\nBackground/thread:\n{context or '(none)'}"),
    ])
    cleaned = _clean_llm_output(content)
    lines = cleaned.splitlines()
    subject = lines[0].removeprefix("Subject:").strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    return {"subject": subject, "body": body}


async def reply_email(thread: str, instruction: str) -> dict:
    content = await complete([
        ("system", "Write a reply to the email thread following the user's instruction. "
                   "First line: 'Subject: Re: ...', then blank line, then body."),
        ("user", f"Thread:\n{thread}\n\nInstruction: {instruction}"),
    ])
    cleaned = _clean_llm_output(content)
    lines = cleaned.splitlines()
    return {
        "subject": lines[0].removeprefix("Subject:").strip() if lines else "",
        "body": "\n".join(lines[1:]).strip()
    }
