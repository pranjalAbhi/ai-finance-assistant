
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from src.core.llm import get_llm
from src.workflow.state import AgentResult, FinanceState


logger = logging.getLogger(__name__)


class GoalInputs(BaseModel):
    target_amount: float | None = None
    time_horizon_years: float | None = None
    current_savings: float | None = None
    monthly_contribution: float | None = None
    annual_return_percent: float | None = None
    currency: str | None = None


def calculate_goal_scenarios(
    target_amount: float,
    time_horizon_years: float,
    current_savings: float = 0,
    monthly_contribution: float | None = None,
    annual_return_percents: list[float] | None = None,
) -> list[dict[str, Any]]:
    """
    Calculate required monthly investment and projected corpus.

    Assumptions:
    - Monthly contributions occur at the end of each month.
    - Annual return is an effective annual assumption.
    - Monthly returns are derived from that annual assumption.
    - Taxes, charges and inflation are excluded.
    """

    if target_amount <= 0:
        raise ValueError("Target amount must be positive.")

    if time_horizon_years <= 0:
        raise ValueError("Time horizon must be positive.")

    if current_savings < 0:
        raise ValueError("Current savings cannot be negative.")

    if monthly_contribution is not None and monthly_contribution < 0:
        raise ValueError("Monthly contribution cannot be negative.")

    years_in_months = round(time_horizon_years * 12)

    if years_in_months < 1:
        raise ValueError("Time horizon must be at least one month.")

    if annual_return_percents is None:
        annual_return_percents = [6.0, 8.0, 10.0]

    results = []

    for annual_return in annual_return_percents:

        if annual_return <= -100 or annual_return > 100:
            raise ValueError("Annual return assumption is outside the supported range.")

        annual_rate = annual_return / 100

        monthly_rate = (
            (1 + annual_rate) ** (1 / 12) - 1
        )

        # Future value of the existing savings.
        future_existing_savings = (
            current_savings * (1 + monthly_rate) ** years_in_months
        )

        # Future value factor for monthly end-of-period contributions.
        if monthly_rate == 0:
            annuity_factor = float(years_in_months)
        else:
            annuity_factor = (
                ((1 + monthly_rate) ** years_in_months - 1)
                / monthly_rate
            )

        required_shortfall = max(
            0,
            target_amount - future_existing_savings,
        )

        required_monthly_contribution = (
            required_shortfall / annuity_factor
        )

        projected_corpus = None

        if monthly_contribution is not None:
            projected_corpus = (
                future_existing_savings
                + monthly_contribution * annuity_factor
            )

        results.append({
            "annual_return_percent": annual_return,
            "future_value_of_current_savings": round(
                future_existing_savings, 2
            ),
            "required_monthly_contribution": round(
                required_monthly_contribution, 2
            ),
            "projected_corpus_with_current_contribution": (
                round(projected_corpus, 2)
                if projected_corpus is not None
                else None
            ),
            "target_amount": target_amount,
            "time_horizon_months": years_in_months,
        })

    return results


def goal_planning_handler(
    state: FinanceState,
) -> AgentResult:

    query = state["user_query"]
    route_order = state.get("route_order", 0)

    user_context = state.get("user_context", {})
    supplied_goal = user_context.get("goal", {}) or {}

    # Step 1: Extract financial goal inputs using Gemini.
    extraction_prompt = f"""
    Extract explicit financial goal inputs from the user request.

    Fields:
    - target_amount: target corpus in numeric form.
    - time_horizon_years: number of years.
    - current_savings: current amount already accumulated.
    - monthly_contribution: current planned monthly contribution.
    - annual_return_percent: annual return assumption if explicitly supplied.
    - currency: currency code such as INR or USD.

    Rules:
    - Do not invent missing numbers.
    - Return null for information not supplied.
    - Do not confuse monthly contribution with target amount.
    - Keep the user's supplied currency.
    - Do not assume a return rate.

    User request:
    {query}

    Additional goal context:
    {json.dumps(supplied_goal, default=str)}
    """

    try:
        extracted = get_llm().with_structured_output(
            GoalInputs,
            method="function_calling",
        ).invoke(extraction_prompt)

    except Exception as exc:
        logger.exception("Goal input extraction failed")

        return {
            "agent_name": "goal_planning",
            "route_order": route_order,
            "status": "error",
            "content": (
                "Unable to extract your financial goal details. "
                "Please try again."
            ),
            "structured_data": {},
            "sources": [],
            "error": type(exc).__name__,
        }

    # Step 2: Explicit user context overrides extracted values.
    values = extracted.model_dump()

    for key, value in supplied_goal.items():
        if key in values and value is not None:
            values[key] = value

    target_amount = values.get("target_amount")
    time_horizon = values.get("time_horizon_years")

    if target_amount is None or time_horizon is None:
        return {
            "agent_name": "goal_planning",
            "route_order": route_order,
            "status": "partial",
            "content": (
                "To calculate your financial goal, please provide "
                "the target amount and the time horizon in years."
            ),
            "structured_data": {"extracted_inputs": values},
            "sources": [],
            "error": None,
        }

    try:
        target_amount = float(target_amount)
        time_horizon = float(time_horizon)

        current_savings = float(
            values.get("current_savings") or 0
        )

        monthly_contribution = values.get("monthly_contribution")

        if monthly_contribution is not None:
            monthly_contribution = float(monthly_contribution)

        supplied_return = values.get("annual_return_percent")

        if supplied_return is not None:
            return_scenarios = [float(supplied_return)]
        else:
            return_scenarios = [6.0, 8.0, 10.0]

        scenarios = calculate_goal_scenarios(
            target_amount=target_amount,
            time_horizon_years=time_horizon,
            current_savings=current_savings,
            monthly_contribution=monthly_contribution,
            annual_return_percents=return_scenarios,
        )

    except (ValueError, TypeError) as exc:
        return {
            "agent_name": "goal_planning",
            "route_order": route_order,
            "status": "partial",
            "content": f"Unable to calculate your goal: {exc}",
            "structured_data": {},
            "sources": [],
            "error": str(exc),
        }

    currency = (
        values.get("currency")
        or user_context.get("currency")
        or "INR"
    )

    metrics = {
        "currency": currency,
        "target_amount": target_amount,
        "time_horizon_years": time_horizon,
        "current_savings": current_savings,
        "monthly_contribution": monthly_contribution,
        "scenarios": scenarios,
        "assumptions": [
            "Monthly contributions occur at month-end.",
            "Taxes and investment charges are excluded.",
            "Inflation is not included in the target amount.",
            "Return assumptions are hypothetical, not guaranteed.",
        ],
    }

    # Step 3: Gemini explains the computed projections.
    prompt = f"""
    You are a financial goal-planning education assistant.

    Explain the following mathematically calculated scenarios.

    Explain:
    - How the current savings grow under each assumption.
    - The monthly contribution needed to reach the goal.
    - The impact of different return assumptions.
    - The projected corpus if a monthly contribution was provided.

    Rules:
    - Do not recalculate or change supplied metrics.
    - Do not guarantee investment returns.
    - Clearly label all return percentages as assumptions.
    - Explain the effects of inflation being excluded.
    - Do not recommend a particular investment product.
    - Use accessible, beginner-friendly language.
    - This is an educational projection, not financial advice.

    Goal calculations:
    {json.dumps(metrics, indent=2)}

    User question:
    {query}
    """

    try:
        response = get_llm().invoke(prompt)

        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        status = "success"
        error = None

    except Exception as exc:
        logger.exception("Goal explanation failed")

        content = (
            "Your goal projections were calculated successfully, "
            "but the AI explanation service is unavailable.\n\n"
            + json.dumps(metrics, indent=2)
        )

        status = "partial"
        error = type(exc).__name__

    return {
        "agent_name": "goal_planning",
        "route_order": route_order,
        "status": status,
        "content": content,
        "structured_data": metrics,
        "sources": [],
        "error": error,
    }
