"""LLM structured extraction of invoice fields from OCR text, with validation."""
import json
from app.schemas.invoice import InvoiceFields
from app.services.llm import get_chat_model


def extract_invoice_fields(raw_text: str) -> dict:
    """Extract invoice fields from OCR text using an LLM.

    The function asks the LLM to return JSON that matches the ``InvoiceFields`` schema.
    It then validates and normalises the data, performing a sanity check on line‑item
    totals versus the reported subtotal.  If the LLM returns malformed JSON, the
    function falls back to an empty result instead of raising an exception, making
    the API more robust.
    """
    llm = get_chat_model(temperature=0)
    schema = json.dumps(InvoiceFields.model_json_schema(), indent=0)
    resp = llm.invoke([
        ("system", "Extract invoice data from OCR text. Reply with JSON ONLY matching this schema "
                   f"(no markdown fences):\n{schema}"),
        ("user", raw_text[:12000]),
    ])
    # Clean the LLM output – strip backticks, optional "json" prefix, and surrounding whitespace.
    text = resp.content.strip().strip("`").removeprefix("json").strip()
    try:
        fields = InvoiceFields.model_validate_json(text)
    except Exception:
        # Return an empty dict on validation failure to avoid crashing the caller.
        return {}

    # Sanity check: line items should roughly reconcile with subtotal.
    if fields.line_items:
        items_sum = round(sum(i.amount for i in fields.line_items), 2)
        if fields.subtotal and abs(items_sum - fields.subtotal) > max(1.0, 0.02 * fields.subtotal):
            fields.subtotal = items_sum  # trust itemised sum
    return fields.model_dump()
