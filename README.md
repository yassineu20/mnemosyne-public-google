# Mnemosyne

**A silent memory agent for a multi-agent trading desk, built on Google ADK with Gemini and MCP.**

Submitted to the **Google for Startups AI Agents Challenge (Track 1, Build)**.

---

## What this repository is

This is the **agent layer** of a larger production trading-signal system. The full application (signal ingest, extraction, portfolio sleeves, frontend) is kept private. This repository contains the components built for the Google AI Agents Challenge: the Mnemosyne memory agent, its MCP tool server, and the architecture diagram describing how it fits into the larger system.

It is published for **review by the challenge judges only**. See the [LICENSE](./LICENSE) for terms; this code is not open source.

---

## What Mnemosyne does

Mnemosyne is a memory agent. She runs **before** the speaking reasoning agents (Apollo, Cassandra, Zeus) on every actionable mention surfaced by the pipeline. For each incoming `(ticker, source)` pair she:

1. Calls **six MCP tools** in parallel:
   - **Internal (Postgres-backed)**: `get_ticker_history`, `get_source_history`, `get_prior_verdicts`, `get_open_positions`
   - **External**: `get_yfinance_snapshot`, `get_recent_headlines`
2. Synthesises everything into a **tight prose brief** ordered as base rate → mention density → prior verdict pattern → portfolio exposure → market context.
3. Hands the brief to the speaking agents as shared context.

The speaking agents (Apollo bull, Cassandra bear, Zeus synthesis) reason from the brief. Mnemosyne herself never speaks to the operator. She is the source of memory; the others are the voices.

The same agent is also exposed through a recall endpoint so an operator can ask Mnemosyne directly about any ticker on demand. In that operator mode she skips the source-history tool and leads with what the desk remembers about the ticker.

---

## Architecture

```mermaid
flowchart LR
    classDef gemini fill:#4285F4,color:#fff,stroke:#1a73e8,stroke-width:2px
    classDef mcp fill:#34A853,color:#fff,stroke:#0d8043,stroke-width:2px
    classDef reviewer fill:#FBBC04,color:#000,stroke:#f9a825,stroke-width:1px
    classDef store fill:#EA4335,color:#fff,stroke:#c5221f,stroke-width:1px
    classDef pipe fill:#fff,color:#000,stroke:#5f6368,stroke-width:1px
    classDef out fill:#9AA0A6,color:#fff,stroke:#5f6368,stroke-width:1px

    subgraph SOURCES["Curated Signal Sources"]
        TW[Source Feed]
    end

    subgraph PIPE["Signal Pipeline"]
        ING[Ingest]
        EXT[Extract<br/>thesis + ticker + direction]
        ENR[Enrich<br/>price + fundamentals + news]
        DEC{Decide<br/>mechanical rule}
        POR[Portfolio<br/>4 sleeves]
    end

    subgraph GEMINI["Gemini Memory Layer"]
        MN[Mnemosyne<br/>ADK LlmAgent<br/>Gemini 3.1 Flash Lite]
        MCP[MCP Server<br/>6 tools, stdio]
    end

    subgraph REVIEW["Adversarial Review Desk"]
        AP[Apollo bull]
        CA[Cassandra bear]
        ZE[Zeus synthesis]
    end

    subgraph STORE["Storage"]
        DB[(Postgres)]
        YF[(yfinance)]
    end

    TW --> ING --> EXT --> ENR
    ENR --> MN
    MN -.MCPToolset.-> MCP
    MCP -.4 internal tools.-> DB
    MCP -.2 external tools.-> YF
    MN ==memory brief==> AP
    MN ==memory brief==> CA
    AP --verdict--> DEC
    CA --verdict--> DEC
    DEC --pass only--> ZE
    ZE --> POR
    DEC --> POR

    class MN gemini
    class MCP mcp
    class AP,CA,ZE reviewer
    class DB,YF store
    class TW,ING,EXT,ENR,DEC,POR pipe
```

(Mermaid source also at [`docs/architecture.mmd`](./docs/architecture.mmd))

The Google primitives are highlighted:

- **Mnemosyne** is built with the **Google Agent Development Kit (ADK 2.2)**: `LlmAgent` running on `Runner` with `InMemorySessionService`.
- The synthesis model is **Gemini 3.1 Flash Lite**.
- Tool orchestration runs over the **Model Context Protocol (MCP)** via ADK's `MCPToolset` consumed from a `FastMCP` server over stdio.

---

## Code map

| File | Purpose |
|---|---|
| [`mnemosyne/agent.py`](./mnemosyne/agent.py) | The ADK `LlmAgent` definition, the lazy singleton runner, the `brief(ticker, source)` entry point, and the circuit breaker around it. |
| [`mnemosyne/mcp_server.py`](./mnemosyne/mcp_server.py) | The FastMCP server exposing the six tools. Spawned as a stdio subprocess by ADK's `MCPToolset` when Mnemosyne boots. |
| [`docs/architecture.mmd`](./docs/architecture.mmd) | Mermaid source for the architecture diagram. |

---

## Design notes worth surfacing

These are the decisions a judge reviewing the code might want context on.

**Circuit breaker placement.** The 8-second per-call timeout (`asyncio.wait_for`) lives **inside** `brief()`, not in the caller. With the timeout outside, `TimeoutError` bypassed the failure counter and the circuit only tripped on 503s. Moving it inside means timeouts and API errors both count, so a tool-hang storm and a Gemini 503 storm degrade the same way.

**Operator-mode prompting.** Operator-direct recall passes `source=None` to `brief()`. The agent uses a different prompt that explicitly skips `get_source_history` and drops the source base-rate sentence, so the brief leads with ticker memory instead of a meaningless "insufficient sample" line.

**Retrieval-Augmented Synthesis, not RAG.** Mnemosyne is not a retrieval box. The tools return rich structured data; her job is to **read what they return and write a brief the speaking agents will actually use**. That framing drove both the prompt structure and the choice of tools.

**No silent containment.** Every skip path returns a structured reason (`circuit_open`, `circuit_tripped`, `empty_response`, `timeout_8s`, `api_error:<Type>`) alongside the `None` brief. The caller logs an `operational_events` row and continues without the brief. Errors are visible in flyctl logs; there is no fallback that hides them.

---

## Running

Mnemosyne expects:

- `GEMINI_API_KEY` in the environment
- `DATABASE_URL` pointing at a Postgres with the schema the MCP server expects (`mentions`, `mention_outcomes`, `signal_review`, `portfolio_trades`). The schema lives in the private app.

A standalone harness is not included; this repository documents the agent code as deployed.

---

## Disclaimer

This is a technical showcase of an AI agent system, not a financial promotion, investment advice, or solicitation under the UK Financial Conduct Authority's rules, and any paper-trading figures cited elsewhere are illustrative of system behaviour only and not an inducement to engage in investment activity.
