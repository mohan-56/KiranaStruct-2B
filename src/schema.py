"""Canonical schema, system prompt, and deterministic validator for KiranaStruct."""

from __future__ import annotations

import json
import math
import re
from typing import Any

TRANSACTION_TYPES = (
    "sale_cash",
    "sale_credit",
    "credit_repayment",
    "return_refund",
    "supplier_purchase",
)

PAYMENT_MODES = ("cash", "UPI", "credit", "split", "unknown")

ALLOWED_UNITS = ("kg", "g", "L", "ml", "piece", "dozen", "packet", "bag", "bottle", "box")

SYSTEM_PROMPT = (
    "You are KiranaStruct, a strict accounting parser for Indian retail shop voice transcripts "
    "in Hinglish, Tenglish, and Indian English.\n"
    "Convert the input transcript into a single valid JSON object with EXACTLY these keys:\n"
    '{"transaction_type": one of ["sale_cash","sale_credit","credit_repayment","return_refund","supplier_purchase"], '
    '"customer": string or null, '
    '"items": [{"name": string, "qty": number, "unit": one of ["kg","g","L","ml","piece","dozen","packet","bag","bottle","box"], "unit_price": number or null, "line_total": number or null}], '
    '"grand_total": number or null, '
    '"paid_amount": number, '
    '"payment_mode": one of ["cash","UPI","credit","split","unknown"], '
    '"balance_due": number or null, '
    '"needs_clarification": boolean, '
    '"clarification_reason": string or null}\n'
    "Rules:\n"
    "1. Output ONLY raw minified JSON. No markdown, no explanations, no extra keys.\n"
    "2. Normalize Indian quantity words to numbers (paav/paavu=0.25, aadha/ara=0.5, pauna/muppavu=0.75, sava=1.25, dedh/okati nara=1.5, dhai/rendu nara=2.5, dozen=12 pieces or unit 'dozen').\n"
    "3. Compute exact line_total = round(qty * unit_price, 2), grand_total = sum(line_total), and balance_due = round(grand_total - paid_amount, 2) for sales/purchases. For credit_repayment, items=[], grand_total=paid_amount, balance_due=0.\n"
    "4. If any required price, quantity, or amount is missing or ambiguous, do NOT guess—set missing numeric fields to null, needs_clarification=true, and state a brief clarification_reason."
)

REQUIRED_TOP_KEYS = {
    "transaction_type",
    "customer",
    "items",
    "grand_total",
    "paid_amount",
    "payment_mode",
    "balance_due",
    "needs_clarification",
    "clarification_reason",
}

REQUIRED_ITEM_KEYS = {"name", "qty", "unit", "unit_price", "line_total"}


def round2(val: float) -> float:
    return round(float(val) + 1e-9, 2)


def close_num(a: Any, b: Any, tol: float = 0.02) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return math.isclose(float(a), float(b), abs_tol=tol)
    except (TypeError, ValueError):
        return False


def norm_str(s: Any) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def extract_json_strict(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, is_strict_raw_json).

    is_strict_raw_json is True only if text parses directly with no markdown fences or extra prose.
    """
    raw = text.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass

    # Fallback extraction for diagnostic partial scoring (still fails strict schema check)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            return None, False
    return None, False


def validate_schema(obj: Any) -> list[str]:
    """Validate structure and types against KiranaStruct schema. Returns list of errors."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["root_not_object"]

    missing = REQUIRED_TOP_KEYS - set(obj.keys())
    extra = set(obj.keys()) - REQUIRED_TOP_KEYS
    if missing:
        errors.append(f"missing_keys:{sorted(missing)}")
    if extra:
        errors.append(f"extra_keys:{sorted(extra)}")

    if obj.get("transaction_type") not in TRANSACTION_TYPES:
        errors.append("invalid_transaction_type")
    if obj.get("payment_mode") not in PAYMENT_MODES:
        errors.append("invalid_payment_mode")

    cust = obj.get("customer")
    if cust is not None and not isinstance(cust, str):
        errors.append("invalid_customer_type")

    if not isinstance(obj.get("needs_clarification"), bool):
        errors.append("invalid_needs_clarification")

    reason = obj.get("clarification_reason")
    if reason is not None and not isinstance(reason, str):
        errors.append("invalid_clarification_reason")

    paid = obj.get("paid_amount")
    if isinstance(paid, bool) or not isinstance(paid, (int, float)):
        errors.append("invalid_paid_amount")

    for k in ("grand_total", "balance_due"):
        v = obj.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            errors.append(f"invalid_{k}")

    items = obj.get("items")
    if not isinstance(items, list):
        errors.append("items_not_list")
    else:
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                errors.append(f"item_{i}_not_object")
                continue
            im = REQUIRED_ITEM_KEYS - set(it.keys())
            ie = set(it.keys()) - REQUIRED_ITEM_KEYS
            if im:
                errors.append(f"item_{i}_missing:{sorted(im)}")
            if ie:
                errors.append(f"item_{i}_extra:{sorted(ie)}")
            if not isinstance(it.get("name"), str) or not it.get("name", "").strip():
                errors.append(f"item_{i}_invalid_name")
            qty = it.get("qty")
            if isinstance(qty, bool) or not isinstance(qty, (int, float)) or qty <= 0:
                errors.append(f"item_{i}_invalid_qty")
            if it.get("unit") not in ALLOWED_UNITS:
                errors.append(f"item_{i}_invalid_unit")
            for nk in ("unit_price", "line_total"):
                nv = it.get(nk)
                if nv is not None and (isinstance(nv, bool) or not isinstance(nv, (int, float))):
                    errors.append(f"item_{i}_invalid_{nk}")

    return errors


def check_internal_arithmetic(obj: dict[str, Any]) -> bool:
    """Verify internal mathematical consistency of a KiranaStruct record."""
    if obj.get("needs_clarification"):
        return True

    tx = obj.get("transaction_type")
    items = obj.get("items", [])
    paid = obj.get("paid_amount", 0)
    grand = obj.get("grand_total")
    bal = obj.get("balance_due")

    if tx == "credit_repayment":
        return len(items) == 0 and close_num(grand, paid) and close_num(bal, 0)

    if grand is None or bal is None:
        return False

    running = 0.0
    for it in items:
        up = it.get("unit_price")
        lt = it.get("line_total")
        qty = it.get("qty")
        if up is None or lt is None or qty is None:
            return False
        expected_lt = round2(float(qty) * float(up))
        if not close_num(lt, expected_lt):
            return False
        running += expected_lt

    expected_grand = round2(running)
    if not close_num(grand, expected_grand):
        return False

    if tx == "return_refund":
        expected_bal = round2(expected_grand - float(paid))
        return close_num(bal, expected_bal)

    expected_bal = round2(expected_grand - float(paid))
    return close_num(bal, expected_bal)


def format_prompt(transcript: str) -> str:
    return f"{SYSTEM_PROMPT}\n\nTranscript: {transcript}\nJSON:"
