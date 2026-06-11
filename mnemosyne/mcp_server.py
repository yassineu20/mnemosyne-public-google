"""MCP server exposing tech-tracker's memory + market tools.

Six read-only tools. Four query our own Postgres for system memory
(prior mentions, source history, prior verdicts, open positions). Two
hit external services (yfinance) for live market context. The MCP
client is Mnemosyne; the protocol is stdio.

The server runs as a subprocess of the main backend, spawned by ADK's
MCPToolset when Mnemosyne boots. It opens its own small asyncpg pool
because it cannot share the parent process's pool across the process
boundary.

Errors are surfaced, not swallowed. Per the project's no-fallbacks
rule, a DB error here raises to the MCP client, which raises to the
review pipeline, which records an audited skip and proceeds without a
brief.
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
import yfinance as yf
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("tech-tracker-memory")

_pool: asyncpg.Pool | None = None


async def _get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL not set for MCP server subprocess")
        _pool = await asyncpg.create_pool(url, min_size=1, max_size=3)
    return _pool


# ──────────────── Internal tools (Postgres) ────────────────


@mcp.tool()
async def get_ticker_history(ticker: str, days: int = 90) -> dict[str, Any]:
    """Recent mentions of TICKER in the last N days, with source, conviction, catalyst."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT m.id, m.account, m.posted_at, m.direction, m.conviction,
                   m.catalyst, m.thesis_summary, m.actionable
            FROM mentions m
            WHERE $1 = ANY(m.tickers)
              AND m.posted_at >= NOW() - make_interval(days => $2)
            ORDER BY m.posted_at DESC
            LIMIT 50
            """,
            ticker.upper(),
            days,
        )
    return {
        "ticker": ticker.upper(),
        "window_days": days,
        "count": len(rows),
        "mentions": [
            {
                "id": r["id"],
                "source": r["account"],
                "posted_at": r["posted_at"].isoformat(),
                "direction": r["direction"],
                "conviction": r["conviction"],
                "catalyst": r["catalyst"],
                "actionable": r["actionable"],
            }
            for r in rows
        ],
    }


@mcp.tool()
async def get_source_history(handle: str, days: int = 30) -> dict[str, Any]:
    """Recent mentions by HANDLE plus realized 5-day outcomes and hit rate."""
    pool = await _get_pool()
    handle_norm = handle.lstrip("@")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT m.id, m.tickers, m.posted_at, m.direction, m.actionable,
                   (SELECT outcome     FROM mention_outcomes o
                    WHERE o.mention_id = m.id AND o.window_days = 5
                    LIMIT 1) AS outcome_5d,
                   (SELECT return_pct  FROM mention_outcomes o
                    WHERE o.mention_id = m.id AND o.window_days = 5
                    LIMIT 1) AS return_5d
            FROM mentions m
            WHERE m.account = $1
              AND m.posted_at >= NOW() - make_interval(days => $2)
            ORDER BY m.posted_at DESC
            LIMIT 50
            """,
            handle_norm,
            days,
        )
    graded = [r for r in rows if r["outcome_5d"] in ("win", "loss")]
    hit_rate = (
        sum(1 for r in graded if r["outcome_5d"] == "win") / len(graded)
        if graded
        else None
    )
    return {
        "source": handle_norm,
        "window_days": days,
        "mention_count": len(rows),
        "graded_count": len(graded),
        "hit_rate_5d": hit_rate,
        "mentions": [
            {
                "id": r["id"],
                "tickers": list(r["tickers"]) if r["tickers"] else [],
                "posted_at": r["posted_at"].isoformat(),
                "direction": r["direction"],
                "actionable": r["actionable"],
                "outcome_5d": r["outcome_5d"] or "unknown",
                "return_5d": float(r["return_5d"]) if r["return_5d"] is not None else None,
            }
            for r in rows[:20]
        ],
    }


@mcp.tool()
async def get_prior_verdicts(ticker: str, limit: int = 10) -> dict[str, Any]:
    """Prior Apollo + Cassandra verdicts on TICKER from signal_review."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT r.mention_id, r.reviewer_score, r.contrarian_score,
                   r.effective_score, r.decision, r.decision_reason,
                   r.reviewed_at, r.reviewer_view, r.contrarian_view,
                   m.account, m.posted_at
            FROM signal_review r
            JOIN mentions m ON m.id = r.mention_id
            WHERE r.ticker = $1
            ORDER BY r.reviewed_at DESC NULLS LAST
            LIMIT $2
            """,
            ticker.upper(),
            limit,
        )
    return {
        "ticker": ticker.upper(),
        "count": len(rows),
        "verdicts": [
            {
                "source": r["account"],
                "posted_at": r["posted_at"].isoformat() if r["posted_at"] else None,
                "reviewed_at": r["reviewed_at"].isoformat() if r["reviewed_at"] else None,
                "apollo_score": r["reviewer_score"],
                "cassandra_score": r["contrarian_score"],
                "effective_score": r["effective_score"],
                "decision": r["decision"],
                "decision_reason": r["decision_reason"],
                "apollo_view": r["reviewer_view"],
            }
            for r in rows
        ],
    }


@mcp.tool()
async def get_open_positions(ticker: str) -> dict[str, Any]:
    """Open shared-sleeve positions for TICKER (excludes per-user positions)."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT portfolio_id, entry_at, entry_price, shares, cost_basis_gbp,
                   target_price, stop_price
            FROM portfolio_trades
            WHERE ticker = $1
              AND exit_at IS NULL
              AND user_email IS NULL
            ORDER BY entry_at DESC
            """,
            ticker.upper(),
        )
    return {
        "ticker": ticker.upper(),
        "open_count": len(rows),
        "positions": [
            {
                "sleeve": r["portfolio_id"],
                "entry_at": r["entry_at"].isoformat(),
                "entry_price": float(r["entry_price"]),
                "shares": float(r["shares"]),
                "cost_basis_gbp": float(r["cost_basis_gbp"]),
                "target_price": float(r["target_price"]) if r["target_price"] else None,
                "stop_price": float(r["stop_price"]),
            }
            for r in rows
        ],
    }


# ──────────────── External tools (yfinance) ────────────────


def _yfinance_snapshot_sync(ticker: str) -> dict[str, Any]:
    t = yf.Ticker(ticker)
    hist = t.history(period="30d", interval="1d", auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"yfinance returned empty history for {ticker}")
    closes = hist["Close"].dropna()
    if closes.empty:
        raise RuntimeError(f"yfinance returned no closes for {ticker}")
    last_close = float(closes.iloc[-1])
    info = t.info or {}
    high_52w = info.get("fiftyTwoWeekHigh") or info.get("52WeekHigh")
    return {
        "ticker": ticker,
        "last_close": last_close,
        "prior_5d_return": (
            float(closes.iloc[-1] / closes.iloc[-6] - 1) if len(closes) >= 6 else None
        ),
        "prior_30d_return": (
            float(closes.iloc[-1] / closes.iloc[0] - 1) if len(closes) > 1 else None
        ),
        "market_cap": float(info["marketCap"]) if info.get("marketCap") else None,
        "forward_pe": float(info["forwardPE"]) if info.get("forwardPE") else None,
        "52w_high": float(high_52w) if high_52w else None,
        "52w_low": float(info["fiftyTwoWeekLow"]) if info.get("fiftyTwoWeekLow") else None,
        "pct_off_52w_high": (
            float(last_close / float(high_52w) - 1) if high_52w else None
        ),
    }


@mcp.tool()
async def get_yfinance_snapshot(ticker: str) -> dict[str, Any]:
    """Live yfinance snapshot: last close, recent returns, market cap, fwd PE, 52w range."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _yfinance_snapshot_sync, ticker.upper())


def _yfinance_news_sync(ticker: str, days: int) -> list[dict[str, Any]]:
    t = yf.Ticker(ticker)
    raw = t.news or []
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    out: list[dict[str, Any]] = []
    for n in raw[:20]:
        if not isinstance(n, dict):
            continue
        content = n.get("content")
        title = (content or n).get("title")
        ts = n.get("providerPublishTime")
        if ts is None and content and content.get("pubDate"):
            try:
                ts = int(
                    datetime.fromisoformat(
                        content["pubDate"].replace("Z", "+00:00")
                    ).timestamp()
                )
            except (ValueError, TypeError):
                ts = None
        if ts is None or ts < cutoff:
            continue
        publisher = (content or {}).get("provider", {}).get("displayName") or n.get(
            "publisher"
        )
        out.append({"title": title, "publisher": publisher, "ts": ts})
    return out


@mcp.tool()
async def get_recent_headlines(ticker: str, days: int = 7) -> dict[str, Any]:
    """Recent news headlines for TICKER via yfinance, last N days."""
    loop = asyncio.get_running_loop()
    headlines = await loop.run_in_executor(
        None, _yfinance_news_sync, ticker.upper(), days
    )
    return {
        "ticker": ticker.upper(),
        "window_days": days,
        "count": len(headlines),
        "headlines": headlines,
    }


if __name__ == "__main__":
    # stdio transport — spawned as a subprocess by ADK's MCPToolset.
    mcp.run()
