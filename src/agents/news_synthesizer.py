
import json
import logging

from src.core.llm import get_llm
from src.data.news_feed import fetch_financial_news
from src.workflow.state import AgentResult, FinanceState


logger = logging.getLogger(__name__)


def news_synthesizer_handler(
    state: FinanceState,
) -> AgentResult:

    query = state["user_query"]
    route_order = state.get("route_order", 0)

    user_context = state.get("user_context", {})
    region = user_context.get("news_region", "IN")

    print("News Synthesizer received:", query)

    # Step 1: Retrieve financial headlines.
    try:
        articles = fetch_financial_news(
            query=query,
            region=region,
            limit=8,
        )

    except Exception as exc:
        logger.exception("News retrieval failed")

        return {
            "agent_name": "news_synthesizer",
            "route_order": route_order,
            "status": "error",
            "content": (
                "Financial news is currently unavailable. "
                "Please try again later."
            ),
            "structured_data": {},
            "sources": [],
            "error": type(exc).__name__,
        }

    if not articles:
        return {
            "agent_name": "news_synthesizer",
            "route_order": route_order,
            "status": "partial",
            "content": "No matching financial headlines were found.",
            "structured_data": {"articles": []},
            "sources": [],
            "error": None,
        }

    # Step 2: Prepare source references.
    sources = []

    for index, article in enumerate(articles, start=1):
        sources.append({
            "source_id": f"news:{index}:{article['url']}",
            "title": article["title"],
            "uri": article["url"],
            "source_type": "news",
            "retrieved_at": article["published_at"] or "",
        })

    # Step 3: Summarize headlines with Gemini.
    prompt = f"""
    You are a financial news synthesizer.

    Analyze the retrieved headlines and produce a concise
    financial news digest.

    For each important development:
    - Summarize what the headline reports.
    - Identify the publisher.
    - Explain the possible financial-market relevance.
    - Cite the headline using [1], [2], etc.

    Rules:
    - You have headline-level data, not full article text.
    - Never invent details not supported by the headline.
    - Do not imply that you read the full article.
    - Distinguish reported information from your interpretation.
    - Do not invent price movements or market predictions.
    - Identify publication timestamps when available.
    - Do not recommend buying or selling securities.

    Retrieved headlines:
    {json.dumps(articles, indent=2)}

    User request:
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
        logger.exception("News synthesis failed")

        content = (
            "The AI news synthesis service is unavailable. "
            "Here are the retrieved headlines:\n\n"
            + "\n".join(
                f"- {article['title']} "
                f"({article['publisher']})"
                for article in articles
            )
        )

        status = "partial"
        error = type(exc).__name__

    return {
        "agent_name": "news_synthesizer",
        "route_order": route_order,
        "status": status,
        "content": content,
        "structured_data": {
            "articles": articles,
            "region": region,
            "content_type": "headlines_only",
        },
        "sources": sources,
        "error": error,
    }
