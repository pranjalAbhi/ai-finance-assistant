
import sys
from pathlib import Path
import uuid

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.agents.goal_planning import calculate_goal_scenarios
from src.agents.portfolio_analysis import analyze_portfolio
from src.data.market_data import get_market_snapshot
from src.workflow.graph import build_graph
from src.rag.pipeline import ingest_knowledge_base


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Finance Assistant",
    page_icon="💹",
    layout="wide",
)

st.title("💹 AI Finance Assistant")
st.caption(
    "Democratizing Financial Literacy Through Intelligent Conversational AI"
)
# --------------------------------------------------
# Knowledge base initialization
# --------------------------------------------------

@st.cache_resource
def initialize_knowledge_base():
    return ingest_knowledge_base(
        directory=PROJECT_ROOT / "data" / "knowledge_base",
        default_jurisdiction="IN",
    )


knowledge_base_status = initialize_knowledge_base()

# --------------------------------------------------
# Workflow
# --------------------------------------------------

@st.cache_resource
def get_workflow():
    return build_graph()


workflow = get_workflow()


# --------------------------------------------------
# Session initialization
# --------------------------------------------------

def initialize_session():
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = str(uuid.uuid4())

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "currency" not in st.session_state:
        st.session_state.currency = "INR"

    if "jurisdiction" not in st.session_state:
        st.session_state.jurisdiction = "IN"

    if "market_region" not in st.session_state:
        st.session_state.market_region = "IN"


initialize_session()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("Settings")

    st.session_state.currency = st.selectbox(
        "Currency",
        ["INR", "USD", "GBP", "EUR"],
        index=["INR", "USD", "GBP", "EUR"].index(
            st.session_state.currency
        ),
    )

    st.session_state.jurisdiction = st.selectbox(
        "Tax jurisdiction",
        ["IN", "US", "UK"],
        index=["IN", "US", "UK"].index(
            st.session_state.jurisdiction
        ),
    )

    st.session_state.market_region = st.selectbox(
        "Market region",
        ["IN", "US", "UK"],
        index=["IN", "US", "UK"].index(
            st.session_state.market_region
        ),
    )

    st.divider()

    st.caption("Conversation ID")
    st.code(st.session_state.conversation_id[:12])

    if st.button("🆕 New conversation", width="stretch"):
        st.session_state.conversation_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption(
        "Educational financial information only. "
        "This application does not provide personalized "
        "investment advice."
    )


# --------------------------------------------------
# Four-tab layout
# --------------------------------------------------

chat_tab, portfolio_tab, market_tab, goals_tab = st.tabs(
    ["💬 Chat", "📊 Portfolio", "📈 Market", "🎯 Goals"]
)


# --------------------------------------------------
# Chat tab
# --------------------------------------------------

with chat_tab:

    st.subheader("Financial Assistant")

    # Render conversation history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("status"):
                st.caption(
                    f"Status: {message['status']}"
                )

            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.write(source)


    # Chat input
    user_query = st.chat_input(
        "Ask a financial question..."
    )

    if user_query:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_query)

        user_context = {
            "currency": st.session_state.currency,
            "jurisdiction": st.session_state.jurisdiction,
            "tax_jurisdiction": st.session_state.jurisdiction,
            "market_region": st.session_state.market_region,
            "news_region": st.session_state.market_region,
        }

        payload = {
            "request_id": str(uuid.uuid4()),
            "conversation_id": st.session_state.conversation_id,
            "user_query": user_query,
            "user_context": user_context,
            "agent_results": [],
        }

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    result = workflow.invoke(payload)

                    response = result.get(
                        "final_response",
                        "No response generated.",
                    )

                    status = result.get(
                        "response_status",
                        "unknown",
                    )

                    sources = result.get(
                        "final_sources",
                        [],
                    )

                    st.markdown(response)

                    st.caption(
                        f"Status: {status}"
                    )

                    if sources:
                        with st.expander("Sources"):
                            for source in sources:
                                st.write(source)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response,
                            "status": status,
                            "sources": sources,
                        }
                    )

                except Exception as e:

                    error_message = (
                        f"Something went wrong: {str(e)}"
                    )

                    st.error(error_message)

                    print(
                        f"Streamlit workflow error: {e}"
                    )


# --------------------------------------------------
# Portfolio tab
# --------------------------------------------------


# --------------------------------------------------
# Portfolio tab
# --------------------------------------------------

with portfolio_tab:

    st.subheader("Portfolio Analysis")

    st.caption(
        f"Enter your holdings and analyze your portfolio in "
        f"{st.session_state.currency}."
    )

    with st.form("portfolio_form"):

        st.markdown("#### Your holdings")

        holdings_df = st.data_editor(
            [
                {
                    "symbol": "",
                    "quantity": 0.0,
                    "current_price": 0.0,
                    "asset_class": "equity",
                }
            ],
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "symbol": st.column_config.TextColumn(
                    "Symbol",
                    help="Example: RELIANCE, TCS, HDFCBANK",
                ),
                "quantity": st.column_config.NumberColumn(
                    "Quantity",
                    min_value=0.0,
                    step=1.0,
                ),
                "current_price": st.column_config.NumberColumn(
                    f"Current Price ({st.session_state.currency})",
                    min_value=0.0,
                    format="%.2f",
                ),
                "asset_class": st.column_config.SelectboxColumn(
                    "Asset Class",
                    options=[
                        "equity",
                        "debt",
                        "cash",
                        "gold",
                        "other",
                    ],
                ),
            },
        )

        submitted = st.form_submit_button(
            "Analyze Portfolio",
            width="stretch"
        )

    if submitted:

        holdings = [
            {
                "symbol": str(row["symbol"]).strip().upper(),
                "quantity": float(row["quantity"]),
                "current_price": float(row["current_price"]),
                "asset_class": row["asset_class"],
            }
           for row in holdings_df
            if str(row["symbol"]).strip()
        ]

        if not holdings:
            st.warning("Please enter at least one holding.")

        else:
            try:
                with st.spinner("Analyzing your portfolio..."):

                    metrics = analyze_portfolio(
                        holdings=holdings,
                        currency=st.session_state.currency,
                    )

                st.success("Portfolio analysis completed.")

                st.markdown("#### Analysis results")

                st.json(metrics)

            except Exception as exc:
                st.error(f"Portfolio analysis failed: {exc}")


# --------------------------------------------------
# Market tab
# --------------------------------------------------


# --------------------------------------------------
# Market tab
# --------------------------------------------------

with market_tab:

    st.subheader("Market Overview")

    st.caption(
        "Latest available market data. "
        "Prices may reflect the previous trading session."
    )

    market_indices = {
        "NIFTY 50": "^NSEI",
        "SENSEX": "^BSESN",
        "BANK NIFTY": "^NSEBANK",
    }

    if st.session_state.market_region == "IN":

        cols = st.columns(3)

        for col, (name, symbol) in zip(cols, market_indices.items()):

            with col:

                try:
                    snapshot = get_market_snapshot(
                        symbol=symbol,
                        market_region="IN",
                    )

                    daily_change = snapshot["daily_change_percent"]
                    change_color = (
                        "normal" if daily_change >= 0 else "inverse"
                    )

                    st.metric(
                        label=name,
                        value=f"{snapshot['latest_close']:,.2f}",
                        delta=f"{daily_change:+.2f}%",
                        delta_color=change_color,
                    )

                    st.caption(
                        f"One-month change: "
                        f"{snapshot['one_month_change_percent']:+.2f}%"
                    )

                    st.caption(
                        f"As of: {snapshot['as_of']}"
                    )

                except Exception as exc:
                    st.error(f"{name}: Unable to fetch data.")
                    st.caption(str(exc))

    else:
        st.info(
            "The index dashboard currently supports Indian markets. "
            "You can still use the Chat tab to ask about other markets."
        )

    st.divider()

    st.caption(
        "Data provider: Yahoo Finance. "
        "Market information is for educational purposes only."
    )



# --------------------------------------------------
# Goals tab
# --------------------------------------------------


# --------------------------------------------------
# Goals tab
# --------------------------------------------------


# --------------------------------------------------
# Goals tab
# --------------------------------------------------

with goals_tab:

    st.subheader("Financial Goal Planning")

    currency = st.session_state.currency

    with st.form("goal_planning_form"):

        col1, col2 = st.columns(2)

        with col1:
            target_amount = st.number_input(
                f"Target amount ({currency})",
                min_value=1.0,
                value=5000000.0,
                step=100000.0,
            )

            current_savings = st.number_input(
                f"Current savings ({currency})",
                min_value=0.0,
                value=500000.0,
                step=10000.0,
            )

        with col2:
            time_horizon_years = st.number_input(
                "Investment horizon (years)",
                min_value=1,
                max_value=60,
                value=10,
            )

            monthly_contribution = st.number_input(
                f"Monthly investment ({currency})",
                min_value=0.0,
                value=25000.0,
                step=1000.0,
            )

        submitted = st.form_submit_button(
            "Calculate Goal",
            width="stretch",
        )

    if submitted:

        try:
            with st.spinner("Calculating your goal scenarios..."):

                scenarios = calculate_goal_scenarios(
                    target_amount=target_amount,
                    time_horizon_years=time_horizon_years,
                    current_savings=current_savings,
                    monthly_contribution=monthly_contribution,
                    annual_return_percents=[6, 8, 10],
                )

            st.success("Goal projections calculated.")

            st.markdown("#### Investment scenarios")

            import pandas as pd

            df = pd.DataFrame(scenarios)

            df = df.rename(columns={
                "annual_return_percent": "Annual Return (%)",
                "future_value_of_current_savings": "Future Value of Current Savings",
                "required_monthly_contribution": "Required Monthly Investment",
                "projected_corpus_with_current_contribution": "Projected Corpus",
                "target_amount": "Target Amount",
                "time_horizon_months": "Investment Period (Months)",
            })

            st.dataframe(
                df,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "Illustrative projections only. Assumed returns are not guaranteed. "
                "Taxes, charges and inflation are excluded."
            )

        except Exception as exc:
            st.error(f"Goal calculation failed: {exc}")
