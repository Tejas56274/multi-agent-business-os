"""LLM structured extraction of invoice fields from OCR text, with validation."""
import json
from app.schemas.invoice import InvoiceFields
from app.services.llm import get_chat_model


def _clean_json_response(text: str) -> str:
    """Remove markdown fences and optional language identifiers from LLM output.

    The LLM may wrap JSON in ```json ... ``` blocks or prepend a plain "json" token.
    This helper normalises the string so that ``InvoiceFields.model_validate_json`` can
    reliably parse it.
    """
    cleaned = text.strip()
    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # Drop the opening fence (which may include a language like ``json``)
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        # Drop a trailing fence if it exists
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    # Remove a leading language identifier (e.g., "json")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].lstrip()
    return cleaned


def extract_invoice_fields(raw_text: str) -> dict:
    llm = get_chat_model(temperature=0)
    schema = json.dumps(InvoiceFields.model_json_schema(), indent=0)
    resp = llm.invoke([
        ("system", "Extract invoice data from OCR text. Reply with JSON ONLY matching this schema "
                   f"(no markdown fences):\n{schema}"),
        ("user", raw_text[:12000]),
    ])
    text = _clean_json_response(resp.content)
    fields = InvoiceFields.model_validate_json(text)

    # sanity check: line items should roughly reconcile with subtotal
    if fields.line_items:
        items_sum = round(sum(i.amount for i in fields.line_items), 2)
        if fields.subtotal and abs(items_sum - fields.subtotal) > max(1.0, 0.02 * fields.subtotal):
            fields.subtotal = items_sum  # trust itemized sum
    return fields.model_dump()
