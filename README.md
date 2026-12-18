# Phinny — AI-Powered Multi-Agent Finance Assistant

Phinny is an AI-powered multi-agent finance assistant designed to make financial information more accessible through specialized AI agents, financial data integrations, and retrieval-augmented generation (RAG).

Built with **Python, LangGraph, LangChain, Google Gemini, Qdrant, FastEmbed, Yahoo Finance, and Streamlit**, Phinny coordinates specialized agents for financial education, portfolio analysis, market analysis, financial goal planning, financial news synthesis, and tax education.

**Live Demo:** https://ai-finance-assistant-multi-agent.streamlit.app/  
**Source Code:** https://github.com/pranjalAbhi/ai-finance-assistant

---

## 1. Key Features

- **Multi-agent orchestration:** Uses LangGraph to route user requests to one or more specialized agents.
- **Financial Q&A with RAG:** Retrieves relevant financial knowledge from a Qdrant vector database before generating answers.
- **Portfolio analysis:** Calculates asset allocation, position weights, concentration, and portfolio metrics.
- **Market analysis:** Retrieves available daily market data for supported stocks and indices through Yahoo Finance.
- **Financial goal planning:** Calculates savings and investment scenarios using configurable return assumptions.
- **Financial news synthesis:** Retrieves regional financial headlines and generates concise summaries.
- **Tax education:** Provides jurisdiction-aware explanations grounded in retrieved tax knowledge.
- **Source references:** Preserves source metadata and normalizes citations across agent responses.
- **Interactive dashboard:** Provides Chat, Portfolio, Market, and Goals interfaces through Streamlit.

## 2. System Architecture

Phinny uses a layered architecture:

1. **Presentation layer:** Streamlit interface.
2. **Orchestration layer:** LangGraph router and workflow.
3. **Agent execution layer:** Specialized financial agents.
4. **Data and knowledge layer:** Yahoo Finance, Google News RSS, Qdrant, and financial documents.
5. **LLM layer:** Shared Google Gemini model client used for routing, extraction, interpretation, and synthesis.

### High-level architecture

```mermaid
flowchart TB
    U["User"] --> UI["Streamlit Application"]

    subgraph Presentation["Presentation Layer"]
        UI --> CHAT["Chat"]
        UI --> PORT["Portfolio Dashboard"]
        UI --> MARKET["Market Dashboard"]
        UI --> GOALS["Goal Planning Dashboard"]
    end

    CHAT --> WF["LangGraph Workflow"]

    subgraph Orchestration["Orchestration Layer"]
        WF --> ROUTER["LLM-Based Router"]
        ROUTER --> DECISION{"Routing Decision"}
        DECISION -->|"Clarify"| SYN["Response Synthesizer"]
        DECISION -->|"Out of Scope"| SYN
        DECISION -->|"Execute"| DISPATCH["Dynamic Agent Dispatch"]
    end

    subgraph Agents["Specialized Agents"]
        DISPATCH --> A1["Finance Q&A"]
        DISPATCH --> A2["Portfolio Analysis"]
        DISPATCH --> A3["Market Analysis"]
        DISPATCH --> A4["Goal Planning"]
        DISPATCH --> A5["News Synthesizer"]
        DISPATCH --> A6["Tax Education"]
    end

    subgraph Data["Data and Knowledge Sources"]
        QDRANT[("Qdrant Vector Database")]
        YF["Yahoo Finance"]
        NEWS["Google News RSS"]
        DOCS["Financial Knowledge Documents"]
    end

    A1 <--> QDRANT
    A1 -.-> DOCS
    A2 --> CALC["Portfolio Calculations"]
    A3 <--> YF
    A4 --> GOALCALC["Goal Projection Engine"]
    A5 <--> NEWS
    A6 <--> QDRANT

    A1 --> RESULTS["Shared Agent Results"]
    A2 --> RESULTS
    A3 --> RESULTS
    A4 --> RESULTS
    A5 --> RESULTS
    A6 --> RESULTS

    RESULTS --> SYN
    SYN --> FINAL["Final Response and Sources"]
    FINAL --> UI

    LLM["Shared Gemini LLM Client"] -.-> ROUTER
    LLM -.-> A1
    LLM -.-> A2
    LLM -.-> A3
    LLM -.-> A4
    LLM -.-> A5
    LLM -.-> A6
    LLM -.-> SYN
```

## 3. Multi-Agent Architecture

Phinny uses six specialized agents. The router identifies the user's intent and delegates work to the relevant specialist.

### 3.1 Router

**Implementation:** `src/workflow/nodes.py`

Responsibilities:

- Classifies user intent using structured LLM output.
- Selects one or more specialist agents.
- Uses available user context, such as portfolio holdings, market region, and tax jurisdiction.
- Applies deterministic validation for selected goal-planning and portfolio-analysis requests.
- Requests clarification when required information is missing.
- Rejects unsupported financial transactions.

The router returns one of three actions:

| Action | Description |
|---|---|
| `execute` | Dispatch one or more specialist agents. |
| `clarify` | Ask the user for missing information. |
| `out_of_scope` | Handle requests outside the application's supported scope. |

### 3.2 Finance Q&A Agent

**Implementation:** `src/workflow/nodes.py`

Responsibilities:

- Answers general financial education questions.
- Retrieves relevant knowledge from Qdrant.
- Applies a minimum relevance threshold to retrieved results.
- Generates grounded explanations using retrieved documents.
- Associates citations with source documents.
- Falls back to retrieved excerpts when LLM generation is unavailable.

### 3.3 Portfolio Analysis Agent

**Implementation:** `src/agents/portfolio_analysis.py`

Responsibilities:

- Analyzes user-provided portfolio holdings.
- Calculates total portfolio market value.
- Calculates individual holding weights.
- Calculates asset-class allocation.
- Identifies the largest holding.
- Calculates top-five concentration.
- Calculates the Herfindahl-Hirschman Index (HHI).
- Uses an LLM to explain the calculated metrics.

The underlying financial calculations use Python's `Decimal` type to reduce floating-point precision issues.

Supported asset classes:

- Equity
- Debt
- Cash
- Gold
- Other

Portfolio prices are user-supplied; the portfolio calculation engine does not independently retrieve current holding prices.

### 3.4 Market Analysis Agent

**Implementation:** `src/agents/market_analysis.py`

Responsibilities:

- Extracts requested stocks and market indices.
- Determines the relevant market region.
- Retrieves market observations using Yahoo Finance.
- Analyzes daily and one-month price movements.
- Produces explanations based on retrieved observations.

Supported index mappings include:

| Index | Yahoo Finance symbol |
|---|---|
| NIFTY 50 | `^NSEI` |
| SENSEX | `^BSESN` |
| BANK NIFTY | `^NSEBANK` |
| S&P 500 | `^GSPC` |
| NASDAQ Composite | `^IXIC` |
| Dow Jones | `^DJI` |

Indian equity tickers without an exchange suffix are normalized using `.NS`.

The market data adapter retrieves daily historical bars and does not guarantee real-time quotes.

### 3.5 Goal Planning Agent

**Implementation:** `src/agents/goal_planning.py`

Responsibilities:

- Extracts financial goal inputs from natural-language requests.
- Identifies target amount, investment horizon, current savings, and monthly contribution.
- Calculates required monthly contributions.
- Projects future corpus values.
- Explains different return scenarios.

By default, the agent supports illustrative annual return scenarios of 6%, 8%, and 10%.

The calculation engine uses monthly compounding derived from the effective annual return assumption and assumes contributions occur at the end of each month.

Taxes, charges, and inflation are excluded from the projections.

### 3.6 News Synthesizer Agent

**Implementation:** `src/agents/news_synthesizer.py`

Responsibilities:

- Retrieves financial headlines from Google News RSS.
- Supports India, US, and UK regional feeds.
- Preserves publisher, publication timestamp, and article URL.
- Uses an LLM to produce a concise financial news digest.

The current integration retrieves headline-level metadata, not full article content. The generated summary is therefore constrained to the information available in the headlines.

### 3.7 Tax Education Agent

**Implementation:** `src/agents/tax_education.py`

Responsibilities:

- Identifies the applicable tax jurisdiction.
- Extracts the tax year when specified.
- Retrieves relevant tax-category knowledge from Qdrant.
- Filters retrieval by jurisdiction.
- Generates explanations grounded in retrieved documents.
- Avoids inventing tax rates, deductions, or exemptions.

Tax knowledge must be added to the knowledge base with the appropriate category and jurisdiction metadata for jurisdiction-specific retrieval to return relevant material.

---

## 4. LangGraph Workflow and Parallel Execution

The orchestration engine is implemented using LangGraph.

**Implementation:**
- `src/workflow/graph.py`
- `src/workflow/nodes.py`
- `src/workflow/state.py`

The workflow consists of three main nodes:

1. Router
2. Agent Worker
3. Synthesizer

### Workflow execution

```mermaid
flowchart TD
    START(["START"]) --> R["Router Node"]
    R --> D{"Route Action"}

    D -->|"clarify"| S["Synthesizer Node"]
    D -->|"out_of_scope"| S
    D -->|"execute"| DISPATCH["dispatch_agents()"]

    DISPATCH --> W1["Agent Worker"]
    DISPATCH --> W2["Agent Worker"]
    DISPATCH --> W3["Agent Worker"]

    W1 --> MERGE["Shared Agent Results"]
    W2 --> MERGE
    W3 --> MERGE

    MERGE --> SYN["Synthesizer"]
    S --> END(["END"])
    SYN --> END
```

### Dynamic agent dispatch using Send

The workflow uses LangGraph's `Send` API to dynamically dispatch selected agents.

```python
return [
    Send(
        "agent_worker",
        {
            "user_query": state["user_query"],
            "agent_name": agent_name,
            "route_order": index,
            "user_context": state.get("user_context", {}),
        },
    )
    for index, agent_name in enumerate(selected_agents)
]
```

This allows multiple independent agents to execute as part of the same workflow invocation.

For example, a request involving both portfolio analysis and market performance can be routed to multiple specialists.

### Shared state and result aggregation

**Implementation:** `src/workflow/state.py`

Phinny uses a typed `FinanceState` structure to maintain workflow information.

Each agent returns a standardized result:

```python
class AgentResult(TypedDict):
    agent_name: AgentName
    route_order: int
    status: AgentStatus
    content: str
    structured_data: dict[str, Any]
    sources: list[SourceReference]
    error: str | None
```

Parallel worker results are merged using a LangGraph state reducer:

```python
agent_results: Annotated[list[AgentResult], add]
```

The `add` reducer combines agent result lists rather than allowing parallel updates to overwrite one another.

### Response synthesis

The synthesizer:

- Sorts agent results by their original route order.
- Builds a shared source registry.
- Normalizes citations across agent outputs.
- Combines multiple agent responses.
- Preserves uncertainty and partial failures.
- Returns the final response, source references, and response status.

When only one agent produces a result, its content is returned directly rather than invoking another LLM synthesis call.

---

## 5. Retrieval-Augmented Generation (RAG)

Phinny uses RAG to ground financial education responses in a curated knowledge base.

**Implementation:** `src/rag/`

### RAG architecture

```mermaid
flowchart TD
    subgraph Ingestion["Knowledge Ingestion Pipeline"]
        DOCS["Financial Documents"]
        LOAD["Document Loader"]
        CLEAN["Text Extraction"]
        CHUNK["Text Chunking"]
        EMBED["FastEmbed Document Embeddings"]
        UPSERT["Qdrant Upsert"]

        DOCS --> LOAD
        LOAD --> CLEAN
        CLEAN --> CHUNK
        CHUNK --> EMBED
        EMBED --> UPSERT
    end

    subgraph Retrieval["Query Retrieval Pipeline"]
        QUERY["User Question"]
        QEMBED["FastEmbed Query Embedding"]
        SEARCH["Qdrant Similarity Search"]
        FILTER["Relevance and Metadata Filters"]
        CONTEXT["Retrieved Knowledge"]
        LLM["Google Gemini LLM"]
        ANSWER["Grounded Answer and Sources"]

        QUERY --> QEMBED
        QEMBED --> SEARCH
        SEARCH --> FILTER
        FILTER --> CONTEXT
        CONTEXT --> LLM
        LLM --> ANSWER
    end

    UPSERT --> SEARCH
```

### Document ingestion

The document loader supports:

- PDF
- TXT
- HTML
- HTM

PDF text extraction uses PyMuPDF. HTML content is parsed while excluding script, style, and noscript content.

Document metadata can be provided through:

`data/knowledge_base/manifest.json`

Metadata includes:

- Document title
- Source URL
- Publisher
- Category
- Jurisdiction
- Publication date
- Last verified date

### Text chunking

The current text splitter uses:

| Parameter | Value |
|---|---:|
| Chunk size | 2,000 characters |
| Chunk overlap | 300 characters |
| Boundary handling | Prefers word boundaries |

Overlapping chunks help preserve context across document boundaries.

### Embeddings

Phinny uses FastEmbed with the configured embedding model.

- Default model: `BAAI/bge-small-en-v1.5`
- Default embedding dimension: `384`

Separate embedding methods are used for document passages and user queries.

### Vector storage

Phinny uses Qdrant for vector storage.

- Default collection: `financial_knowledge`
- Vector dimension: configurable; 384 for the default embedding model.
- Distance metric: cosine similarity.

The collection is validated before indexing to ensure that its vector dimension and distance metric match the configured settings.

### Retrieval

The retrieval implementation supports:

- Semantic similarity search.
- Configurable result limit.
- Minimum relevance score.
- Category filtering.
- Jurisdiction filtering.

Default retrieval parameters:

| Parameter | Default |
|---|---:|
| Result limit | 5 |
| Minimum score | 0.55 |

Tax education retrieval uses the `tax` category and applicable jurisdiction filters.

### Current knowledge base

The repository includes curated financial knowledge materials, including:

| Document | Publisher | Category |
|---|---|---|
| Financial Awareness Messages (FAME) | Reserve Bank of India | Personal finance |
| Financial Education Booklet | SEBI | Personal finance |
| Emergency fund material | Project knowledge base | Personal finance |

The emergency fund text is located at `data/knowledge_base/personal_finance/emergency_fund.txt`.

The manifest supplies metadata for indexed documents. Ensure the source files are present in the knowledge-base directory before running ingestion.

---

## 6. Market Data Integration

**Implementation:** `src/data/market_data.py`

Phinny retrieves market observations using Yahoo Finance through the `yfinance` Python library.

The market data adapter:

1. Normalizes requested tickers.
2. Retrieves one month of daily historical data.
3. Identifies the latest available closing bar.
4. Calculates the previous close.
5. Calculates daily price change and percentage change.
6. Calculates one-month percentage movement.
7. Returns the data timestamp and source URL.

### Market data caching

A thread-safe in-process cache reduces repeated external requests.

| Setting | Value |
|---|---:|
| Cache duration | 300 seconds |
| History period | 1 month |
| Data interval | 1 day |

**Important:** The adapter returns the latest available daily closing data. It does not guarantee real-time market prices.

---

## 7. Financial News Integration

**Implementation:** `src/data/news_feed.py`

Phinny retrieves headlines through Google News RSS.

Supported regions:

| Region | RSS configuration |
|---|---|
| India | `en-IN` |
| United States | `en-US` |
| United Kingdom | `en-GB` |

The news adapter:

- Searches a recent seven-day window.
- Retrieves up to 20 headlines per request.
- Defaults to eight headlines in the news agent.
- Extracts publisher and publication timestamp.
- Preserves article links.

The in-process cache has a ten-minute TTL.

The application does not claim to retrieve or read the full article text.

---

## 8. Portfolio Analysis Engine

**Implementation:** `src/agents/portfolio_analysis.py`

Portfolio calculations are performed deterministically in Python before the LLM generates an explanation.

For each holding:

`Market Value = Quantity × Current Price`

Portfolio weight:

`Weight = (Holding Market Value / Total Portfolio Value) × 100`

Top-five concentration:

`Top Five Concentration = (Value of Five Largest Holdings / Total Portfolio Value) × 100`

The concentration HHI is calculated as:

`HHI = Σ (fractional holding weight)²`

The engine validates input values, rejects duplicate symbols, and limits a portfolio to 500 holdings.

---

## 9. Financial Goal Planning Engine

**Implementation:** `src/agents/goal_planning.py`

Goal projections are calculated mathematically rather than relying on the LLM to perform the calculations.

The calculation engine considers:

- Target corpus
- Investment horizon
- Current savings
- Monthly contribution
- Annual return assumption

The annual effective return is converted to a monthly rate:

`r_m = (1 + r_a)^(1/12) - 1`

Future value of existing savings:

`FV_s = P(1 + r_m)^n`

Future value factor for month-end contributions:

`AF = ((1 + r_m)^n - 1) / r_m`

Required monthly contribution:

`PMT = max(0, T - FV_s) / AF`

where:

- `P` = current savings
- `T` = target amount
- `n` = number of months
- `r_a` = annual effective return
- `r_m` = monthly effective return

The implementation also handles a zero monthly return separately.

---

## 10. Streamlit Application

**Implementation:** `src/web_app/app.py`

The application provides four main tabs.

| Tab | Functionality |
|---|---|
| Chat | Conversational access to the multi-agent workflow |
| Portfolio | Enter holdings and calculate portfolio metrics |
| Market | View Indian market index snapshots |
| Goals | Calculate illustrative financial goal scenarios |

### User settings

The sidebar supports:

- Currency: INR, USD, GBP, EUR
- Tax jurisdiction: IN, US, UK
- Market region: IN, US, UK
- New conversation creation

The chat interface maintains conversation messages and passes relevant user context into the LangGraph workflow.

The Portfolio tab accepts user-provided symbols, quantities, prices, and asset classes.

The Market dashboard currently displays NIFTY 50, SENSEX, and BANK NIFTY when the selected region is India. Other market requests can be made through the Chat tab.

The Goals tab exposes the 6%, 8%, and 10% illustrative return scenarios.

---

## 11. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Application language |
| LangGraph | Multi-agent orchestration and workflow execution |
| LangChain | LLM integration |
| Google Gemini | Routing, extraction, interpretation, and synthesis |
| Qdrant | Vector database |
| FastEmbed | Text embedding generation |
| `BAAI/bge-small-en-v1.5` | Default embedding model |
| Yahoo Finance / yfinance | Market data retrieval |
| Google News RSS | Financial headline retrieval |
| PyMuPDF | PDF text extraction |
| Streamlit | Interactive user interface |
| Pydantic | Structured LLM outputs and validation |
| pytest | Automated testing |

---

## 12. Project Structure

```text
ai-finance-assistant/
├── data/
│   └── knowledge_base/
│       ├── manifest.json
│       └── personal_finance/
│           └── emergency_fund.txt
│
├── src/
│   ├── agents/
│   │   ├── goal_planning.py
│   │   ├── market_analysis.py
│   │   ├── news_synthesizer.py
│   │   ├── portfolio_analysis.py
│   │   └── tax_education.py
│   │
│   ├── core/
│   │   └── llm.py
│   │
│   ├── data/
│   │   ├── market_data.py
│   │   └── news_feed.py
│   │
│   ├── rag/
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── ingestion.py
│   │   ├── loaders.py
│   │   ├── pipeline.py
│   │   └── retrieval.py
│   │
│   ├── vectorstore/
│   │   ├── client.py
│   │   └── collections.py
│   │
│   ├── web_app/
│   │   └── app.py
│   │
│   └── workflow/
│       ├── decisions.py
│       ├── graph.py
│       ├── nodes.py
│       └── state.py
│
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## 13. Local Development Setup

### Prerequisites

- Python 3.12 or later
- Google AI API key
- Qdrant server for local persistent vector storage, or an in-memory Qdrant configuration

### Step 1: Clone the repository

```bash
git clone https://github.com/pranjalAbhi/ai-finance-assistant.git
cd ai-finance-assistant
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Step 4: Configure environment variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.8-flash

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=financial_knowledge

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSION=384
```

Do not commit `.env` or expose API keys in source control.

For local persistent vector storage, start a Qdrant server and make sure it is reachable at the configured URL.

For an in-memory Qdrant configuration, set:

```env
QDRANT_URL=:memory:
```

In-memory storage is ephemeral and is not intended to preserve indexed data across application restarts.

### Step 5: Run the application

```bash
python -m streamlit run src/web_app/app.py
```

Streamlit will display the local application URL in the terminal.

### Step 6: Run tests

```bash
python -m pytest -q
```

---

## 14. Deployment

Phinny is deployed using Streamlit Community Cloud.

**Live Application:**  
https://ai-finance-assistant-multi-agent.streamlit.app/

### Deployment configuration

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Select `src/web_app/app.py` as the application entry point.
3. Configure the required secrets in the Streamlit application settings.

Example secrets configuration:

```toml
GOOGLE_API_KEY = "your_google_api_key"
GEMINI_MODEL = "gemini-3.8-flash"

QDRANT_URL = ":memory:"
QDRANT_COLLECTION = "financial_knowledge"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = "384"
```

The application reads Streamlit secrets first and falls back to environment variables for local development.

### Knowledge base initialization

The Streamlit application initializes the knowledge base through a cached resource.

With `QDRANT_URL=:memory:`, Qdrant runs in embedded in-memory mode. The knowledge base is indexed into that in-memory instance when initialized.

The indexed vectors are not durable across application process restarts.

---

## 15. Example Queries

Try these prompts in the Chat tab.

**Financial education**
- What is an ETF, and how does it work?
- Explain the difference between equity and debt mutual funds.
- What is an emergency fund?

**Portfolio analysis**
- Analyze my portfolio allocation and concentration risk.
- Explain my largest holdings and top-five concentration.

**Market analysis**
- Analyze NVIDIA stock performance.
- Compare Apple and Microsoft.
- Explain the latest NIFTY 50 and SENSEX movements.

**Goal planning**
- How much should I invest monthly to accumulate ₹50 lakh in 10 years?
- I have ₹5 lakh in savings. How much more do I need to invest monthly to reach ₹1 crore?

**Financial news**
- Summarize the latest financial news about the Indian economy.
- What are the recent developments affecting US technology stocks?

**Tax education**
- Explain the basic income tax concepts applicable in India.
- Explain capital gains tax concepts for a specified jurisdiction.

Some requests require additional context, such as portfolio holdings or a tax jurisdiction.

---

## 16. Design Principles and Reliability

Phinny follows several implementation principles:

- **Specialized responsibilities:** Each agent handles a defined financial domain.
- **Deterministic calculations:** Portfolio metrics and goal projections are calculated in Python, not delegated to the LLM.
- **Structured outputs:** Pydantic models are used for routing and extraction tasks.
- **Parallel execution:** Independent agents can be dispatched through LangGraph.
- **Shared state:** Agent results are merged through a state reducer.
- **Grounded responses:** Knowledge-based answers use retrieved documents and source references.
- **Failure handling:** Agents return standardized success, partial, or error results.
- **Graceful degradation:** Certain agents can return retrieved data or calculated metrics when LLM generation fails.
- **Configuration separation:** Secrets and runtime settings are externalized.

## 17. Current Limitations

- Market observations are based on daily historical data and are not guaranteed to be real-time.
- Portfolio calculations use prices entered by the user.
- News synthesis uses headline-level information rather than full article contents.
- RAG answer quality depends on the available documents and their metadata.
- Tax explanations are limited by the tax documents indexed for the relevant jurisdiction.
- In-memory Qdrant storage is ephemeral.
- Financial goal projections are hypothetical and exclude inflation, taxes, and investment charges.
- The application does not execute financial transactions or provide personalized investment advice.

## 18. Potential Future Enhancements

Possible areas for future development include:

- Broader financial instrument coverage, including commodities, currencies, cryptocurrencies, mutual funds, and bonds.
- Additional market data providers.
- Persistent managed vector storage for production deployments.
- Expanded jurisdiction-specific tax knowledge.
- More comprehensive financial document ingestion.
- Additional portfolio risk and performance analytics.
- Automated evaluation of agent routing and response quality.
- Improved observability and workflow tracing.
- Authentication and persistent user profiles.

These are potential enhancements, not claims about currently implemented functionality.

---

## 19. Disclaimer

Phinny is an educational and analytical application intended to help users understand financial concepts and explore illustrative financial scenarios.

It does not execute financial transactions, provide personalized investment recommendations, or guarantee investment outcomes.

Market data may be delayed. Financial projections are hypothetical, and users should independently verify important financial and tax information with appropriate qualified professionals.

---

## 20. License

Add a license before distributing or reusing this project under explicit open-source terms.
