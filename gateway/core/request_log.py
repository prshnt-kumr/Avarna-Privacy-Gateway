"""
Request Log — Full Pipeline Audit Trail (v2 — Agent Chain Grouping)
====================================================================
Captures every stage of a proxy request for dashboard visualization.

v2 adds:
  - AgentChain: groups multiple LLM calls from one user turn into a single chain
  - ToolCallInfo: tracks which tools were invoked, with masked/unmasked args
  - Download support: get_all_entries() for full export

Each user question triggers an "agent chain" that may contain multiple LLM calls:
  Chain: "Tell me about David Kim and his age"
    ├── Step 1: LLM decides → tool_call: hospital_knowledge_base
    ├── Step 2: LLM decides → tool_call: calculator
    └── Step 3: LLM generates final text response

Calls are grouped by session_id + time proximity (within CHAIN_WINDOW_SECONDS).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

# Calls within this window from the same session are grouped into one chain
CHAIN_WINDOW_SECONDS = 30.0


@dataclass
class EntityInfo:
    """A detected PII entity."""
    original: str       # "John Smith"
    token: str          # "[PERSON_1]" or "(passthrough)"
    entity_type: str    # "PERSON"
    classifier_is_pii: Optional[bool] = None       # context-classifier decision
    classifier_method: Optional[str] = None        # "rules" | "llm" | "fallback"
    classifier_reason: Optional[str] = None        # human-readable explanation


@dataclass
class ToolCallInfo:
    """A tool call made by the LLM during an agent chain."""
    tool_name: str              # "hospital_knowledge_base"
    arguments_masked: str       # '{"query": "patient [PERSON_1]"}'
    arguments_unmasked: str     # '{"query": "patient David Kim"}'
    tokens_restored: int = 0
    timestamp: float = 0.0


@dataclass
class RequestLogEntry:
    """Complete audit trail for one LLM call within a chain."""
    id: str = ""
    chain_id: str = ""          # Links this call to its parent chain
    step_number: int = 0        # 1, 2, 3... within the chain
    timestamp: float = 0.0
    session_id: str = ""
    agent_label: str = ""
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    status_code: int = 200

    # Pipeline stages
    original_messages: list[dict] = field(default_factory=list)
    masked_messages: list[dict] = field(default_factory=list)
    llm_response_raw: str = ""        # LLM response (still has tokens)
    llm_response_unmasked: str = ""   # Final response (tokens restored)

    # What type of response: "tool_call" or "content" or "error"
    response_type: str = ""           # "tool_call", "content", "error"

    # Tool calls in this response (if response_type == "tool_call")
    tool_calls: list[ToolCallInfo] = field(default_factory=list)

    # PII entities found in the INPUT messages
    entities: list[EntityInfo] = field(default_factory=list)
    entities_masked: int = 0
    tokens_restored: int = 0

    # Request metadata
    is_streaming: bool = False
    error: str = ""

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict for API response."""
        return {
            "id": self.id,
            "chain_id": self.chain_id,
            "step_number": self.step_number,
            "timestamp": self.timestamp,
            "time_ago": _time_ago(self.timestamp),
            "session_id": self.session_id,
            "agent_label": self.agent_label,
            "provider": self.provider,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "status_code": self.status_code,
            "original_messages": _sanitize_messages(self.original_messages),
            "masked_messages": _sanitize_messages(self.masked_messages),
            "llm_response_raw": self.llm_response_raw,
            "llm_response_unmasked": self.llm_response_unmasked,
            "response_type": self.response_type,
            "tool_calls": [
                {
                    "tool_name": tc.tool_name,
                    "arguments_masked": tc.arguments_masked,
                    "arguments_unmasked": tc.arguments_unmasked,
                    "tokens_restored": tc.tokens_restored,
                }
                for tc in self.tool_calls
            ],
            "entities": [
                {
                    "original": e.original,
                    "token": e.token,
                    "type": e.entity_type,
                    "classifier_is_pii": e.classifier_is_pii,
                    "classifier_method": e.classifier_method,
                    "classifier_reason": e.classifier_reason,
                }
                for e in self.entities
            ],
            "entities_masked": self.entities_masked,
            "tokens_restored": self.tokens_restored,
            "is_streaming": self.is_streaming,
            "error": self.error,
        }


@dataclass
class AgentChain:
    """
    Groups multiple LLM calls from one user conversation turn.

    One user question → one chain → multiple steps (LLM calls).
    """
    chain_id: str = ""
    session_id: str = ""
    agent_label: str = ""
    started_at: float = 0.0
    last_activity: float = 0.0
    model: str = ""
    provider: str = ""

    # The user's original query (from the first message in the first call)
    user_query: str = ""

    # All steps in this chain
    steps: list[RequestLogEntry] = field(default_factory=list)

    # Aggregated stats
    total_entities_masked: int = 0
    total_tokens_restored: int = 0
    total_latency_ms: float = 0.0
    total_tool_calls: int = 0
    tools_used: list[str] = field(default_factory=list)
    final_response: str = ""
    has_error: bool = False

    def _recalculate(self):
        """Recalculate aggregate stats from steps."""
        self.total_entities_masked = sum(s.entities_masked for s in self.steps)
        self.total_tokens_restored = sum(s.tokens_restored for s in self.steps)
        self.total_latency_ms = sum(s.latency_ms for s in self.steps)

        tools = []
        for s in self.steps:
            for tc in s.tool_calls:
                tools.append(tc.tool_name)
                self.total_tool_calls += 1
        self.tools_used = list(dict.fromkeys(tools))  # unique, order preserved

        self.has_error = any(s.error for s in self.steps)

        # Final response is from the last step with content
        for s in reversed(self.steps):
            if s.response_type == "content" and s.llm_response_unmasked:
                self.final_response = s.llm_response_unmasked
                break

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        self._recalculate()
        return {
            "chain_id": self.chain_id,
            "session_id": self.session_id,
            "agent_label": self.agent_label,
            "started_at": self.started_at,
            "time_ago": _time_ago(self.started_at),
            "model": self.model,
            "provider": self.provider,
            "user_query": self.user_query,
            "total_steps": len(self.steps),
            "total_entities_masked": self.total_entities_masked,
            "total_tokens_restored": self.total_tokens_restored,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_tool_calls": self.total_tool_calls,
            "tools_used": self.tools_used,
            "final_response": self.final_response,  # Full response in detail view
            "has_error": self.has_error,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_summary_dict(self) -> dict:
        """Compact summary for list view (no step details)."""
        self._recalculate()
        return {
            "chain_id": self.chain_id,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "time_ago": _time_ago(self.started_at),
            "model": self.model,
            "provider": self.provider,
            "user_query": self.user_query[:200],
            "total_steps": len(self.steps),
            "total_entities_masked": self.total_entities_masked,
            "total_tokens_restored": self.total_tokens_restored,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_tool_calls": self.total_tool_calls,
            "tools_used": self.tools_used,
            "final_response": self.final_response[:200],
            "has_error": self.has_error,
        }


class RequestLogStore:
    """
    In-memory ring buffer of recent proxy requests with chain grouping.

    Thread-safe. Keeps the last `max_entries` requests.
    Dashboard polls this for live updates.
    """

    def __init__(self, max_entries: int = 200):
        self._entries: list[RequestLogEntry] = []
        self._chains: dict[str, AgentChain] = {}  # chain_id → AgentChain
        self._session_active_chain: dict[str, str] = {}  # session_id → active chain_id
        self._lock = Lock()
        self._max = max_entries

    def create_entry(
        self,
        session_id: str = "",
        agent_label: str = "",
        model: str = "",
    ) -> RequestLogEntry:
        """Create a new log entry, auto-assigning it to a chain."""
        now = time.time()

        with self._lock:
            # Find or create chain for this session
            chain_id = self._resolve_chain_id(session_id, now)
            chain = self._chains.get(chain_id)

            if chain is None:
                chain = AgentChain(
                    chain_id=chain_id,
                    session_id=session_id,
                    agent_label=agent_label,
                    started_at=now,
                    last_activity=now,
                    model=model,
                )
                self._chains[chain_id] = chain

            step_number = len(chain.steps) + 1

            entry = RequestLogEntry(
                id=str(uuid.uuid4())[:8],
                chain_id=chain_id,
                step_number=step_number,
                timestamp=now,
                session_id=session_id,
                agent_label=agent_label,
                model=model,
            )

            chain.steps.append(entry)
            chain.last_activity = now
            chain.model = model
            self._session_active_chain[session_id] = chain_id

            self._entries.append(entry)
            if len(self._entries) > self._max:
                self._entries = self._entries[-self._max:]

        return entry

    def _resolve_chain_id(self, session_id: str, now: float) -> str:
        """
        Find the active chain for this session, or start a new one.
        A chain is "active" if the last activity was within CHAIN_WINDOW_SECONDS.
        """
        active_chain_id = self._session_active_chain.get(session_id)
        if active_chain_id:
            chain = self._chains.get(active_chain_id)
            if chain and (now - chain.last_activity) < CHAIN_WINDOW_SECONDS:
                return active_chain_id

        # Start a new chain
        return str(uuid.uuid4())[:8]

    def update_chain_user_query(self, chain_id: str, user_query: str):
        """Set the user query for a chain (from the first message)."""
        with self._lock:
            chain = self._chains.get(chain_id)
            if chain and not chain.user_query:
                chain.user_query = user_query

    # ─── Query Methods ────────────────────────────────────────────

    def get_recent(self, limit: int = 50) -> list[dict]:
        """Get recent entries as dicts, newest first (legacy — individual calls)."""
        with self._lock:
            entries = list(reversed(self._entries[-limit:]))
        return [e.to_dict() for e in entries]

    def get_recent_chains(self, limit: int = 50) -> list[dict]:
        """Get recent agent chains, newest first (grouped view)."""
        with self._lock:
            chains = sorted(
                self._chains.values(),
                key=lambda c: c.started_at,
                reverse=True,
            )[:limit]
        return [c.to_dict() for c in chains]

    def get_chain(self, chain_id: str) -> Optional[dict]:
        """Get a specific chain with all its steps."""
        with self._lock:
            chain = self._chains.get(chain_id)
            if chain:
                return chain.to_dict()
        return None

    def get_entry(self, entry_id: str) -> Optional[dict]:
        """Get a specific entry by ID."""
        with self._lock:
            for e in self._entries:
                if e.id == entry_id:
                    return e.to_dict()
        return None

    def get_all_entries(self) -> list[dict]:
        """Get ALL entries for download/export."""
        with self._lock:
            return [e.to_dict() for e in self._entries]

    def get_all_chains(self) -> list[dict]:
        """Get ALL chains for download/export."""
        with self._lock:
            chains = sorted(
                self._chains.values(),
                key=lambda c: c.started_at,
                reverse=True,
            )
        return [c.to_dict() for c in chains]

    def get_summary(self) -> dict:
        """Dashboard summary stats."""
        with self._lock:
            total = len(self._entries)
            total_chains = len(self._chains)
            if total == 0:
                return {
                    "total_requests": 0,
                    "total_chains": 0,
                    "total_entities_masked": 0,
                    "total_tokens_restored": 0,
                    "providers": {},
                    "models": {},
                    "avg_latency_ms": 0,
                    "error_count": 0,
                    "entity_types": {},
                }

            total_entities = sum(e.entities_masked for e in self._entries)
            total_tokens = sum(e.tokens_restored for e in self._entries)
            total_latency = sum(e.latency_ms for e in self._entries)
            errors = sum(1 for e in self._entries if e.error or e.status_code >= 400)

            providers: dict[str, int] = {}
            models: dict[str, int] = {}
            entity_types: dict[str, int] = {}
            tools_used: dict[str, int] = {}

            for e in self._entries:
                providers[e.provider] = providers.get(e.provider, 0) + 1
                models[e.model] = models.get(e.model, 0) + 1
                for ent in e.entities:
                    entity_types[ent.entity_type] = entity_types.get(ent.entity_type, 0) + 1
                for tc in e.tool_calls:
                    tools_used[tc.tool_name] = tools_used.get(tc.tool_name, 0) + 1

            return {
                "total_requests": total,
                "total_chains": total_chains,
                "total_entities_masked": total_entities,
                "total_tokens_restored": total_tokens,
                "providers": providers,
                "models": models,
                "entity_types": entity_types,
                "tools_used": tools_used,
                "avg_latency_ms": round(total_latency / total, 1),
                "error_count": errors,
            }

    def clear(self):
        """Clear all entries and chains."""
        with self._lock:
            self._entries.clear()
            self._chains.clear()
            self._session_active_chain.clear()


def _time_ago(timestamp: float) -> str:
    """Human-readable time ago string."""
    diff = time.time() - timestamp
    if diff < 60:
        return f"{int(diff)}s ago"
    if diff < 3600:
        return f"{int(diff / 60)}m ago"
    if diff < 86400:
        return f"{int(diff / 3600)}h ago"
    return f"{int(diff / 86400)}d ago"


def _sanitize_messages(messages: list[dict]) -> list[dict]:
    """
    Sanitize messages for display — extract role + content + tool_calls.
    Handles both string and multimodal (list) content.
    """
    result = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")

        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    text_parts.append("[image]")
            content = " ".join(text_parts)

        entry = {"role": role, "content": content}

        # Include tool_call_id for tool messages
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = msg["tool_call_id"]

        # Include name for tool messages
        if msg.get("name"):
            entry["name"] = msg["name"]

        result.append(entry)
    return result
