
import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.core.llm import get_llm
from src.data.market_data import get_market_snapshot
from src.workflow.state import AgentResult, FinanceState


logger = logging.getLogger(__name__)


class MarketIntent(BaseModel):
    symbols: list[str] = Field(default_factory=list)

    market_region: Literal[
        "IN",
        "US",
        "UK",
        "GLOBAL",
    ] | None = None


def market_analysis_handler(
    state: FinanceState,
) -> AgentResult:

    query = state["user_query"]
    route_order = state.get("route_order", 0)
    user_context = state.get("user_context", {})

    print("Market Analysis Agent received:", query)

    # Step 1: Extract market instruments using Gemini.
    extraction_prompt = f"""
    Extract the financial instruments or market indices
    that the user wants to analyze.

    Supported market regions:
    IN = India
    US = United States
    UK = United Kingdom
    GLOBAL = global markets

    Symbol mapping:
    NIFTY 50 -> ^NSEI
    SENSEX -> ^BSESN
    BANK NIFTY -> ^NSEBANK
    S&P 500 -> ^GSPC
    NASDAQ Composite -> ^IXIC
    Dow Jones -> ^DJI

    For Indian listed equities, return the ticker without
    exchange suffix. The data adapter adds .NS.

    Do not invent instruments.
   For a broad Indian market overview, NIFTY 50 and SENSEX
may be used.

Determine the market region from the requested instrument:
- NVIDIA, Apple, Microsoft and other US-listed companies -> US
- Indian-listed companies -> IN
- UK-listed companies -> UK

Use the user's default market region only when the
instrument's market cannot otherwise be determined.

If the intended market is unclear, return no symbols.

    User's default market region:
    {user_context.get("market_region", "IN")}

    User query:
    {query}
    """

    try:
        intent = get_llm().with_structured_output(
            MarketIntent,
            method="function_calling",
        ).invoke(extraction_prompt)

    except Exception as exc:
        logger.exception("Market intent extraction failed")

        return {
            "agent_name": "market_analysis",
            "route_order": route_order,
            "status": "error",
            "content": "Unable to identify the requested market instruments.",
            "structured_data": {},
            "sources": [],
            "error": type(exc).__name__,
        }

    region = (
        intent.market_region
        or user_context.get("market_region")
        or "IN"
    )

    symbols = list(dict.fromkeys(intent.symbols))[:5]

    if not symbols:
        return {
            "agent_name": "market_analysis",
            "route_order": route_order,
            "status": "partial",
            "content": (
                "Please specify a market index or stock symbol "
                "to analyze."
            ),
            "structured_data": {},
            "sources": [],
            "error": None,
        }

    # Step 2: Retrieve market data.
    snapshots = []
    errors = []

    for symbol in symbols:
        try:
            snapshot = get_market_snapshot(symbol, region)
            snapshots.append(snapshot)

        except Exception as exc:
            logger.warning(
                "Market data retrieval failed for %s: %s",
                symbol,
                exc,
            )
            errors.append({
                "symbol": symbol,
                "error": type(exc).__name__,
            })

    if not snapshots:
        return {
            "agent_name": "market_analysis",
            "route_order": route_order,
            "status": "partial",
            "content": (
                "Market data is currently unavailable for "
                "the requested instruments. Please try again later."
            ),
            "structured_data": {"errors": errors},
            "sources": [],
            "error": "All market data requests failed.",
        }

    # Step 3: Ask Gemini to interpret retrieved data.
    prompt = f"""
    You are a financial market education assistant.

    Analyze the supplied market observations.

    Explain:
    - Latest available closing prices.
    - Daily percentage movements.
    - One-month percentage movements.
    - Differences between the instruments, where relevant.

    Rules:
    - Use only supplied market data.
    - Never invent prices or dates.
    - Clearly state the data timestamps.
    - Do not claim that daily closing data is live.
    - Do not forecast future prices.
    - Do not recommend buying or selling securities.
    - Explain that historical movements do not predict future returns.
    - Use beginner-friendly language.

    Market observations:
    {json.dumps(snapshots, indent=2)}

    Retrieval errors:
    {json.dumps(errors, indent=2)}

    User query:
    {query}
    """

    sources = [
        {
            "source_id": f"market:{item['symbol']}:{item['as_of']}",
            "title": f"Yahoo Finance - {item['symbol']}",
            "uri": item["source_url"],
            "source_type": "market_data",
            "retrieved_at": item["as_of"],
        }
        for item in snapshots
    ]

    try:
        response = get_llm().invoke(prompt)

        answer = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        status = "partial" if errors else "success"
        error = None

    except Exception as exc:
        logger.exception("Market interpretation failed")

        answer = (
            "Market data was successfully retrieved, but "
            "the AI interpretation service is unavailable.\n\n"
            + json.dumps(snapshots, indent=2)
        )

        status = "partial"
        error = type(exc).__name__

    return {
        "agent_name": "market_analysis",
        "route_order": route_order,
        "status": status,
        "content": answer,
        "structured_data": {
            "snapshots": snapshots,
            "retrieval_errors": errors,
        },
        "sources": sources,
        "error": error,
    }
