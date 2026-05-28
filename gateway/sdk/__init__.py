"""
Privacy Gateway Agent SDK
=========================
Drop-in wrapper that makes any LLM call PII-safe.

Usage:
    from gateway.sdk import PrivacySession

    with PrivacySession(gateway_url="http://localhost:7860") as session:
        # Every LLM call through the session is automatically masked/unmasked
        result = session.call_llm(
            prompt="What is John Doe's salary?",
            context="Employee John Doe earns $120k. Email: john.doe@company.com"
        )
        # result.final_response has real PII restored
        # The LLM never saw "John Doe" or "john.doe@company.com"
"""

from .privacy_session import PrivacySession
from .openai_wrapper import PrivacyOpenAI
from .agent_middleware import AgentPrivacyMiddleware

__all__ = ["PrivacySession", "PrivacyOpenAI", "AgentPrivacyMiddleware"]
