
import logging

from pydantic import BaseModel

from src.core.llm import get_llm
from src.rag.retrieval import search_knowledge
from src.workflow.state import AgentResult, FinanceState


logger = logging.getLogger(__name__)


class TaxScope(BaseModel):
    jurisdiction: str | None = None
    tax_year: str | None = None


JURISDICTION_CODES = {
    "INDIA": "IN",
    "IN": "IN",
    "UNITED STATES": "US",
    "USA": "US",
    "US": "US",
    "UNITED KINGDOM": "GB",
    "UK": "GB",
    "GB": "GB",
}


def normalize_jurisdiction(value: str) -> str:
    normalized = value.strip().upper()

    return JURISDICTION_CODES.get(
        normalized,
        normalized,
    )


def tax_education_handler(
    state: FinanceState,
) -> AgentResult:

    query = state["user_query"]
    route_order = state.get("route_order", 0)
    user_context = state.get("user_context", {})

    supplied_jurisdiction = (
        user_context.get("jurisdiction")
        or user_context.get("tax_jurisdiction")
    )

    supplied_tax_year = user_context.get("tax_year")

    # Step 1: Identify tax jurisdiction using Gemini
    # when the user context does not already contain it.
    try:
        if supplied_jurisdiction:
            jurisdiction = normalize_jurisdiction(
                supplied_jurisdiction
            )
            tax_year = supplied_tax_year

        else:
            scope_prompt = f"""
            Identify the tax jurisdiction explicitly mentioned
            in the user's request.

            Do not infer a jurisdiction from location or language.

            Extract:
            - jurisdiction: country or jurisdiction
            - tax_year: fiscal/tax year if mentioned

            Return null when a field is not specified.

            User request:
            {query}
            """

            scope = get_llm().with_structured_output(
                TaxScope,
                method="function_calling",
            ).invoke(scope_prompt)

            jurisdiction = (
                normalize_jurisdiction(scope.jurisdiction)
                if scope.jurisdiction
                else None
            )

            tax_year = scope.tax_year

    except Exception as exc:
        logger.exception("Tax jurisdiction extraction failed")

        return {
            "agent_name": "tax_education",
            "route_order": route_order,
            "status": "error",
            "content": (
                "Unable to identify the applicable tax jurisdiction."
            ),
            "structured_data": {},
            "sources": [],
            "error": type(exc).__name__,
        }

    if not jurisdiction:
        return {
            "agent_name": "tax_education",
            "route_order": route_order,
            "status": "partial",
            "content": (
                "Tax rules depend on the applicable jurisdiction. "
                "Please specify your country or tax jurisdiction."
            ),
            "structured_data": {},
            "sources": [],
            "error": None,
        }

    # Step 2: Retrieve only tax knowledge for this jurisdiction.
    try:
        retrieved_chunks = search_knowledge(
            query,
            limit=5,
            category="tax",
            jurisdiction=jurisdiction,
        )

    except Exception as exc:
        logger.exception("Tax knowledge retrieval failed")

        return {
            "agent_name": "tax_education",
            "route_order": route_order,
            "status": "error",
            "content": "Unable to retrieve verified tax knowledge.",
            "structured_data": {"jurisdiction": jurisdiction},
            "sources": [],
            "error": type(exc).__name__,
        }

    if not retrieved_chunks:
        return {
            "agent_name": "tax_education",
            "route_order": route_order,
            "status": "partial",
            "content": (
                f"Our knowledge base currently does not contain "
                f"relevant verified tax information for "
                f"jurisdiction {jurisdiction}. "
                "Please consult the applicable official tax authority."
            ),
            "structured_data": {
                "jurisdiction": jurisdiction,
                "tax_year": tax_year,
            },
            "sources": [],
            "error": None,
        }

    # Step 3: Prepare retrieved evidence and references.
    context_parts = []
    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        payload = chunk.payload or {}

        title = payload.get("title", "Tax Education Source")
        text = payload.get("text", "")
        uri = payload.get("source", "")

        context_parts.append(
            f"""
            Source [{index}]
            Title: {title}
            Content: {text}
            Reference: {uri}
            """
        )

        sources.append({
            "source_id": (
                f"{payload.get('document_id', 'unknown')}:"
                f"{payload.get('chunk_index', index)}"
            ),
            "title": title,
            "uri": uri,
            "source_type": "tax_knowledge",
            "relevance_score": float(chunk.score),
        })

    # Step 4: Generate jurisdiction-aware explanation.
    prompt = f"""
    You are a tax education assistant.

    Explain tax concepts using only the retrieved knowledge.

    Applicable jurisdiction: {jurisdiction}
    Tax year: {tax_year or "Not specified"}

    Instructions:
    - Explain concepts in beginner-friendly language.
    - Ground factual statements in retrieved evidence.
    - Cite sources using [1], [2], etc.
    - Never invent tax rates, limits, deductions or exemptions.
    - Do not combine tax rules from different jurisdictions.
    - Clearly identify information that depends on tax year.
    - If the evidence does not answer the question, say so.
    - Do not provide personalized tax or legal advice.

    Retrieved tax knowledge:
    {"".join(context_parts)}

    User question:
    {query}
    """

    try:
        response = get_llm().invoke(prompt)

        answer = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        status = "success"
        error = None

    except Exception as exc:
        logger.exception("Tax explanation generation failed")

        answer = (
            "The AI tax explanation service is unavailable. "
            "Verified retrieved excerpts are available in the "
            "source references."
        )

        status = "partial"
        error = type(exc).__name__

    return {
        "agent_name": "tax_education",
        "route_order": route_order,
        "status": status,
        "content": answer,
        "structured_data": {
            "jurisdiction": jurisdiction,
            "tax_year": tax_year,
            "retrieved_chunk_count": len(retrieved_chunks),
        },
        "sources": sources,
        "error": error,
    }
