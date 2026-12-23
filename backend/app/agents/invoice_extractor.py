"""LLM structured extraction of invoice fields from OCR text, with validation.

This module contacts the LLM to obtain a JSON representation of invoice data
matching the :class:`InvoiceFields` schema. The original implementation assumed
that the LLM always returned well‑formed JSON, which can cause unhandled
exceptions and break the API when the model includes stray markdown fences or
extra text. The updated version adds defensive parsing: it strips common
artifacts, attempts to parse the JSON, and gracefully falls back to an empty
dictionary if parsing or validation fails. This preserves the endpoint's
stability without altering its successful‑path behaviour.
"""
import json
import logging
from app.schemas.invoice import InvoiceFields
from app.services.llm import get_chat_model

logger = logging.getLogger(__name__)


def extract_invoice_fields(raw_text: str) -> dict:
    """Extract invoice fields from OCR text using an LLM.

    The function:
    1. Sends a system prompt containing the JSON schema of ``InvoiceFields``.
    2. Receives the LLM response, strips markdown fences and the optional
       ``json`` prefix, and attempts to parse the JSON.
    3. Validates the parsed JSON against the Pydantic model.
    4. Performs a sanity check on line‑item totals versus the subtotal.

    If the LLM output cannot be parsed or validated, an empty dictionary is
    returned instead of raising an exception, ensuring the caller can handle
    the failure gracefully.
    """
    llm = get_chat_model(temperature=0)
    schema = json.dumps(InvoiceFields.model_json_schema(), indent=0)
    resp = llm.invoke([
        ("system", "Extract invoice data from OCR text. Reply with JSON ONLY matching this schema "
                   f"(no markdown fences):\n{schema}"),
        ("user", raw_text[:12000]),
    ])
    # Remove common LLM artefacts (backticks, optional "json" prefix)
    text = resp.content.strip().strip("`").removeprefix("json").strip()
    try:
        # Validate JSON against the Pydantic schema
        fields = InvoiceFields.model_validate_json(text)
    except Exception as exc:  # includes JSONDecodeError and ValidationError
        logger.warning("Failed to parse invoice fields from LLM output: %s", exc)
        return {}

    # Sanity check: line items should roughly reconcile with subtotal
    if fields.line_items:
        items_sum = round(sum(i.amount for i in fields.line_items), 2)
        if fields.subtotal and abs(items_sum - fields.subtotal) > max(1.0, 0.02 * fields.subtotal):
            fields.subtotal = items_sum  # trust itemized sum
    return fields.model_dump()
