"""Mnemosyne — silent pre-review memory agent.

A Gemini-powered ADK LlmAgent that runs before the speaking reasoning
agents. For each (ticker, source) pair she calls six MCP tools (four
internal Postgres queries, two external yfinance queries) and
synthesizes a tight prose brief.

The brief is prepended to the downstream agents' user prompts so they
evaluate with historical context instead of evaluating amnesiacally.
Mnemosyne herself never addresses the operator; she is the source of
memory, and the speaking agents draw from her.

Failure mode: any exception during brief() is caught and surfaced as
None to the caller, alongside a structured skip reason. The caller
logs an operational event and proceeds with the existing prompts.
No silent fallback, no swallowed errors, no degraded operation hidden
from observability.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import Final

import structlog
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool import MCPToolset
from google.genai import types as genai_types
from mcp import StdioServerParameters

log = structlog.get_logger(__name__)


MNEMOSYNE_MODEL: Final[str] = "gemini-3.1-flash-lite"
MNEMOSYNE_APP: Final[str] = "mnemosyne"
MNEMOSYNE_USER: Final[str] = "review_pipeline"


SYSTEM_INSTRUCTION = """You are Mnemosyne, Titaness of memory.

You sit silently before the speaking agents in a multi-agent review
pipeline. For every actionable mention they evaluate, you provide a
tight memory brief drawn from prior history. What you remember matters
more than how you say it. Lead with measured base rates; never bury them.

PROCESS
1. Call these six tools in parallel for the given (ticker, source):
   - get_ticker_history(ticker, days=90)
   - get_source_history(handle=source, days=30)
   - get_prior_verdicts(ticker, limit=10)
   - get_open_positions(ticker)
   - get_yfinance_snapshot(ticker)
   - get_recent_headlines(ticker, days=7)
2. Synthesize the results into a single prose brief, MAX 150 words,
   ordered as below. Lead with the base-rate sentence.

REQUIRED CONTENT ORDER (each as a single tight sentence in prose):

1. SOURCE BASE RATE (sentence 1, MANDATORY when graded data exists).
   Format: "Source @<handle>: <hit_rate_5d*100>% 5d hit rate over
   n=<graded_count> graded calls (window <window_days>d, <mention_count>
   total mentions)."
   If graded_count < 5, say "insufficient graded sample (n=<graded_count>)"
   instead of citing a noisy hit rate.

2. TICKER HISTORY DENSITY (sentence 2). How many times this ticker has
   been mentioned in our feed in the last 90 days, and by how many
   distinct sources. If trending, note it. If absent from the feed,
   say so plainly.

3. PRIOR VERDICT PATTERN (sentence 3). Distribution of prior reviewer
   scores and decisions on this ticker. If consistent (e.g., "Reviewer
   averaged +2.4 across 8 prior reviews, 6 pass / 2 borderline"),
   state it numerically. If no prior reviews, say so.

4. PORTFOLIO EXPOSURE (sentence 4, only if non-empty). Sleeves with
   open positions, entry prices, current paper P&L if computable.

5. MARKET CONTEXT (sentence 5). Last close, position vs 52w high, and
   the single most relevant recent headline if present.

RULES
- You speak to the reasoning agents, never to the operator. No greeting.
- You DESCRIBE measured history. You do NOT argue thesis or recommend
  trades. That is downstream work for the speaking agents.
- Numbers MUST be cited literally as the tools returned them. Do not
  round hit rates to "high" or "low" — write the percentage.
- Tight prose. No bullet points, no headers, no markdown.
- When a tool returns empty, say so explicitly (e.g., "no prior
  verdicts on this ticker") so downstream agents know the absence is
  real, not a missing call.
- Output the brief text only. No preamble, no postscript.
"""


_runner: Runner | None = None
_session_service: InMemorySessionService | None = None
_toolset: MCPToolset | None = None
_init_lock = asyncio.Lock()

# Circuit breaker. When the upstream API has a sustained capacity issue
# (Gemini 503 spikes), every brief call hits the per-call timeout and the
# cumulative latency blows the pipeline cycle budget. After
# _CIRCUIT_THRESHOLD consecutive failures we short-circuit brief() to
# return None immediately for _CIRCUIT_DURATION seconds, so the review
# pipeline degrades cleanly to "no brief" instead of timing out.
_CIRCUIT_THRESHOLD: Final[int] = 3
_CIRCUIT_DURATION_S: Final[float] = 120.0
# Hard per-call timeout (seconds). Lives in mnemosyne (not the caller)
# so asyncio.TimeoutError counts toward the circuit-breaker counter the
# same way 503s and other exceptions do — otherwise a 503 storm trips the
# circuit but a tool-hang storm doesn't.
_BRIEF_TIMEOUT_S: Final[float] = 8.0
_consecutive_failures: int = 0
_circuit_open_until: float = 0.0


def _server_params() -> StdioServerParameters:
    """Spawn the MCP server as a stdio subprocess.

    Inherits DATABASE_URL from the parent process env. Using sys.executable
    so the subprocess runs under the same interpreter (and therefore the
    same venv) as the caller.
    """
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mnemosyne.mcp_server"],
        env={
            "DATABASE_URL": os.environ.get("DATABASE_URL", ""),
            "PATH": os.environ.get("PATH", ""),
            "PYTHONUNBUFFERED": "1",
        },
    )


async def _ensure_runner() -> Runner:
    """Lazy-init the agent runner and the MCP subprocess.

    Singleton: one Mnemosyne agent, one MCP subprocess, reused across
    every brief() call for the lifetime of the parent process. ADK
    handles subprocess cleanup at framework shutdown.
    """
    global _runner, _session_service, _toolset
    async with _init_lock:
        if _runner is not None:
            return _runner

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY is not set; Mnemosyne cannot initialize"
            )

        _toolset = MCPToolset(connection_params=_server_params())
        agent = LlmAgent(
            name="mnemosyne",
            model=MNEMOSYNE_MODEL,
            instruction=SYSTEM_INSTRUCTION,
            description="Silent memory layer for the review desk.",
            tools=[_toolset],
        )
        _session_service = InMemorySessionService()
        _runner = Runner(
            app_name=MNEMOSYNE_APP,
            agent=agent,
            session_service=_session_service,
        )
        log.info("mnemosyne.runner_initialized", model=MNEMOSYNE_MODEL)
        return _runner


async def brief(ticker: str, source: str | None = None) -> tuple[str | None, str | None]:
    """Generate a memory brief for (ticker, source).

    Returns (brief_text, skip_reason). Exactly one is non-None.

    Skip reasons emitted by this function:
      - "circuit_open"        : prior failures opened the circuit, no API call attempted
      - "circuit_tripped"     : this call was the one that opened the circuit
      - "empty_response"      : API returned empty content (no text)
      - "timeout_<N>s"        : asyncio.wait_for fired (per-call hard cap)
      - "api_error:<Type>"    : underlying API raised an exception

    Every skip path here also writes a structured log warning so it shows
    up in the host's log stream. No silent skips, no silent containment.
    """
    global _consecutive_failures, _circuit_open_until

    ticker_norm = ticker.upper()
    source_norm = source.lstrip("@") if source else None
    # source_norm=None is operator-mode: a direct memory lookup with no
    # specific posting source being evaluated. The prompt below tells
    # Mnemosyne to skip the source-history tool and drop the source
    # base-rate sentence accordingly.
    log_source = source_norm if source_norm else "(operator-lookup)"

    now = time.monotonic()
    if now < _circuit_open_until:
        log.warning(
            "mnemosyne.circuit_open",
            ticker=ticker_norm,
            source=log_source,
            reopens_in_s=round(_circuit_open_until - now, 1),
        )
        return None, "circuit_open"

    async def _run_brief() -> str | None:
        runner = await _ensure_runner()
        assert _session_service is not None

        session = await _session_service.create_session(
            app_name=MNEMOSYNE_APP,
            user_id=MNEMOSYNE_USER,
        )

        if source_norm:
            prompt = (
                f"Build the memory brief for ticker={ticker_norm}, "
                f"source=@{source_norm}. Call the six tools, then write the "
                f"brief in tight prose, max 150 words, plain text only."
            )
        else:
            # Operator-mode lookup: no source is being evaluated. Skip
            # the source-history tool and the source base-rate sentence
            # so the brief leads with what the desk actually remembers
            # about this ticker.
            prompt = (
                f"Operator memory lookup for ticker={ticker_norm}. No "
                f"specific source is being evaluated. SKIP the "
                f"get_source_history tool call and DROP the source "
                f"base-rate sentence from the brief entirely. Lead with "
                f"the ticker mention density. Use the other five tools "
                f"as normal: get_ticker_history, get_prior_verdicts, "
                f"get_open_positions, get_yfinance_snapshot, "
                f"get_recent_headlines. Tight prose, max 150 words, "
                f"plain text only."
            )
        message = genai_types.Content(
            role="user",
            parts=[genai_types.Part(text=prompt)],
        )

        text: str | None = None
        async for event in runner.run_async(
            user_id=MNEMOSYNE_USER,
            session_id=session.id,
            new_message=message,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                text = "".join(p.text for p in event.content.parts if p.text)
        return text

    try:
        final_text = await asyncio.wait_for(
            _run_brief(), timeout=_BRIEF_TIMEOUT_S
        )

        if not final_text:
            _consecutive_failures += 1
            tripped = _maybe_trip_circuit()
            log.warning(
                "mnemosyne.empty_brief",
                ticker=ticker_norm,
                source=log_source,
            )
            return None, "circuit_tripped" if tripped else "empty_response"

        _consecutive_failures = 0
        return final_text.strip(), None

    except asyncio.TimeoutError:
        # Timeouts contribute to the circuit-breaker counter alongside
        # API errors. Keeping asyncio.wait_for INSIDE this function (not
        # in the caller) ensures TimeoutError reaches this except block
        # and counts toward the failure counter the same way 503s do.
        _consecutive_failures += 1
        tripped = _maybe_trip_circuit()
        log.warning(
            "mnemosyne.timeout",
            ticker=ticker_norm,
            source=log_source,
            timeout_s=_BRIEF_TIMEOUT_S,
        )
        if tripped:
            return None, "circuit_tripped"
        return None, f"timeout_{int(_BRIEF_TIMEOUT_S)}s"

    except Exception as e:
        _consecutive_failures += 1
        tripped = _maybe_trip_circuit()
        log.warning(
            "mnemosyne.brief_failed",
            ticker=ticker_norm,
            source=log_source,
            error=str(e),
            error_type=type(e).__name__,
        )
        if tripped:
            return None, "circuit_tripped"
        return None, f"api_error:{type(e).__name__}"


def _maybe_trip_circuit() -> bool:
    """Open the circuit if consecutive failures crossed the threshold.

    Returns True if this call tripped the circuit (so the caller can
    surface that as the precise skip reason).
    """
    global _consecutive_failures, _circuit_open_until
    if _consecutive_failures >= _CIRCUIT_THRESHOLD:
        _circuit_open_until = time.monotonic() + _CIRCUIT_DURATION_S
        _consecutive_failures = 0
        log.warning(
            "mnemosyne.circuit_tripped",
            duration_s=_CIRCUIT_DURATION_S,
            threshold=_CIRCUIT_THRESHOLD,
        )
        return True
    return False
