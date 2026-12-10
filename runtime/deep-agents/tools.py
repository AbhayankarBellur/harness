"""Deterministic tools registered with the Deep Agents runtime."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from langchain_core.tools import BaseTool, tool


def _to_decimal(value: float | int, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number, not bool.")
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite.")
    if dec < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return dec


@tool
def calculate_total(unit_price: float, quantity: int) -> dict[str, int | float]:
    """Calculate the exact total cost for ``quantity`` items at ``unit_price`` each.

    Args:
        unit_price: Price of a single item (non-negative number).
        quantity: Number of items (non-negative integer).

    Returns:
        Dictionary containing the deterministic ``total`` cost.
    """
    price_dec = _to_decimal(unit_price, "unit_price")
    qty_dec = _to_decimal(quantity, "quantity")
    raw_total = price_dec * qty_dec
    normalized = raw_total.normalize()
    total: int | float = (
        int(normalized)
        if normalized == normalized.to_integral_value()
        else float(normalized)
    )
    return {"total": total}


def get_default_tools() -> list[BaseTool]:
    """Return the default deterministic toolset for the P0 agent runtime."""
    return [calculate_total]
