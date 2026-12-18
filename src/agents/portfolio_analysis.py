
import json
import logging
from decimal import Decimal, InvalidOperation
from typing import Any

from src.core.llm import get_llm
from src.workflow.state import AgentResult, FinanceState


logger = logging.getLogger(__name__)

SUPPORTED_ASSET_CLASSES = {
    "equity",
    "debt",
    "cash",
    "gold",
    "other",
}


def _positive_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive number.")

    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field_name} must be numeric.")

    if not number.is_finite() or number <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")

    return number


def analyze_portfolio(
    holdings: list[dict[str, Any]],
    currency: str = "INR",
) -> dict[str, Any]:

    if not holdings:
        raise ValueError("Portfolio must contain at least one holding.")

    if len(holdings) > 500:
        raise ValueError("Portfolio contains too many holdings.")

    currency = currency.strip().upper()

    if not currency:
        raise ValueError("Currency cannot be empty.")

    positions = []
    seen_symbols = set()
    total_value = Decimal("0")

    for holding in holdings:
        symbol = str(holding.get("symbol", "")).strip().upper()

        if not symbol:
            raise ValueError("Every holding must have a symbol.")

        if symbol in seen_symbols:
            raise ValueError(f"Duplicate holding: {symbol}")

        seen_symbols.add(symbol)

        quantity = _positive_decimal(
            holding.get("quantity"),
            f"{symbol} quantity",
        )

        current_price = _positive_decimal(
            holding.get("current_price"),
            f"{symbol} current_price",
        )

        asset_class = str(
            holding.get("asset_class", "other")
        ).strip().lower()

        if asset_class not in SUPPORTED_ASSET_CLASSES:
            raise ValueError(
                f"Unsupported asset class: {asset_class}"
            )

        market_value = quantity * current_price
        total_value += market_value

        positions.append({
            "symbol": symbol,
            "quantity": quantity,
            "current_price": current_price,
            "market_value": market_value,
            "asset_class": asset_class,
        })

    if total_value <= 0:
        raise ValueError("Portfolio total value must be positive.")

    # Sort by market value.
    positions.sort(
        key=lambda position: position["market_value"],
        reverse=True,
    )

    # Calculate individual position weights.
    output_positions = []

    for position in positions:
        weight = (
            position["market_value"] / total_value
        ) * Decimal("100")

        output_positions.append({
            "symbol": position["symbol"],
            "quantity": float(position["quantity"]),
            "current_price": float(position["current_price"]),
            "market_value": float(position["market_value"]),
            "asset_class": position["asset_class"],
            "weight_percent": round(float(weight), 2),
        })

    # Asset-class allocation.
    allocation_values: dict[str, Decimal] = {}

    for position in positions:
        asset_class = position["asset_class"]

        allocation_values[asset_class] = (
            allocation_values.get(asset_class, Decimal("0"))
            + position["market_value"]
        )

    allocation = {
        asset_class: {
            "market_value": float(value),
            "weight_percent": round(
                float(value / total_value * Decimal("100")),
                2,
            ),
        }
        for asset_class, value in allocation_values.items()
    }

    # Top-five concentration using unrounded values.
    top_five_value = sum(
        (
            position["market_value"]
            for position in positions[:5]
        ),
        Decimal("0"),
    )

    top_five_concentration = (
        top_five_value / total_value * Decimal("100")
    )

    # Herfindahl-Hirschman Index.
    hhi = sum(
        (
            position["market_value"] / total_value
        ) ** 2
        for position in positions
    )

    return {
        "currency": currency,
        "total_market_value": float(total_value),
        "number_of_holdings": len(positions),
        "asset_allocation": allocation,
        "holdings": output_positions,
        "largest_holding": positions[0]["symbol"],
        "top_five_concentration_percent": round(
            float(top_five_concentration), 2
        ),
        "concentration_hhi": round(float(hhi), 4),
        "price_basis": "user_supplied",
    }


def portfolio_analysis_handler(
    state: FinanceState,
) -> AgentResult:

    user_context = state.get("user_context", {})
    holdings = user_context.get("portfolio", [])
    currency = user_context.get("currency", "INR")

    route_order = state.get("route_order", 0)

    # Step 1: Deterministic financial calculations.
    try:
        metrics = analyze_portfolio(holdings, currency)

    except ValueError as exc:
        return {
            "agent_name": "portfolio_analysis",
            "route_order": route_order,
            "status": "partial",
            "content": f"Unable to analyze portfolio: {exc}",
            "structured_data": {},
            "sources": [],
            "error": str(exc),
        }

    # Step 2: Prepare structured context for Gemini.
    portfolio_context = json.dumps(
        metrics,
        indent=2,
    )

    prompt = f"""
    You are a professional financial education assistant.

    Analyze the supplied portfolio metrics.

    Your responsibilities:
    1. Explain the portfolio's asset allocation.
    2. Identify its largest holdings.
    3. Explain concentration risk using the supplied metrics.
    4. Explain the Herfindahl-Hirschman Index (HHI).
    5. Highlight observations and potential diversification
       considerations without making personalized recommendations.

    Important rules:
    - Do not recalculate or invent financial metrics.
    - Use only the supplied portfolio data.
    - Do not assume the user's risk tolerance or investment goals.
    - Do not recommend buying or selling specific securities.
    - State that prices were supplied by the user.
    - Explain concepts in beginner-friendly language.
    - Clearly distinguish observations from recommendations.

    Portfolio metrics:
    {portfolio_context}

    Provide a structured, readable explanation.
    """

    # Step 3: Gemini interpretation.
    try:
        print(
            "Sending portfolio metrics to Gemini...",
            flush=True,
        )

        response = get_llm().invoke(prompt)

        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        status = "success"
        error = None

        print("Gemini portfolio analysis completed.", flush=True)

    except Exception as exc:
        logger.exception("Gemini portfolio interpretation failed")

        # Deterministic fallback.
        content = (
            "Portfolio calculations completed, but the AI "
            "interpretation service is unavailable.\n\n"
            f"Total portfolio value: "
            f"{currency} {metrics['total_market_value']:,.2f}\n"
            f"Number of holdings: {metrics['number_of_holdings']}\n"
            f"Largest holding: {metrics['largest_holding']}\n"
            f"Top-five concentration: "
            f"{metrics['top_five_concentration_percent']}%\n"
            f"HHI: {metrics['concentration_hhi']}\n\n"
            "The detailed numerical metrics are available in "
            "the structured response."
        )

        status = "partial"
        error = type(exc).__name__

    return {
        "agent_name": "portfolio_analysis",
        "route_order": route_order,
        "status": status,
        "content": content,
        "structured_data": metrics,
        "sources": [],
        "error": error,
    }
