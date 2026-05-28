"""
Stream Processor — SSE Token-Aware Buffer
==========================================
When the LLM streams back responses, tokens like [PERSON_1] can span
multiple SSE chunks:

    data: {"choices": [{"delta": {"content": "The patient ["}}]}
    data: {"choices": [{"delta": {"content": "PERSON_1] was"}}]}

This processor buffers chunks intelligently:
  - If a "[" is detected, buffer until "]" arrives
  - Unmask the complete token
  - Forward the unmasked text to the client

Edge cases handled:
  - Token split across 2+ chunks
  - No tokens in chunk (flush immediately)
  - Buffer gets too long (no closing "]" — flush as-is)
  - Tool call deltas in streaming
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional, Generator

from .models import UnmaskRequest
from .pipeline import PrivacyGateway

logger = logging.getLogger(__name__)

# Regex to find complete tokens like [PERSON_1], [EMAIL_2], [US_SSN_1]
TOKEN_PATTERN = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]")

# Maximum buffer size before we flush without waiting for "]"
MAX_BUFFER_SIZE = 200


class StreamUnmasker:
    """
    Buffers streaming SSE chunks and unmasks PII tokens.

    Usage:
        unmasker = StreamUnmasker(gateway, session_id)
        for sse_line in llm_stream:
            for output_line in unmasker.process_line(sse_line):
                yield output_line
        # Flush remaining buffer
        for output_line in unmasker.flush():
            yield output_line
    """

    def __init__(self, gateway: PrivacyGateway, session_id: str):
        self.gateway = gateway
        self.session_id = session_id
        self._buffer = ""
        self._total_restored = 0

    def process_line(self, sse_line: str) -> Generator[str, None, None]:
        """
        Process a single SSE line from the LLM stream.

        Yields zero or more SSE lines to forward to the client.
        """
        # Pass through non-data lines
        if not sse_line.startswith("data: "):
            yield sse_line
            return

        data_str = sse_line[6:]  # Strip "data: " prefix

        # Handle [DONE] signal
        if data_str.strip() == "[DONE]":
            # Flush any remaining buffer
            yield from self.flush()
            yield sse_line
            return

        # Parse the JSON chunk
        try:
            chunk = json.loads(data_str)
        except (json.JSONDecodeError, ValueError):
            yield sse_line
            return

        # Extract delta content
        choices = chunk.get("choices", [])
        if not choices:
            yield sse_line
            return

        delta = choices[0].get("delta", {})
        content = delta.get("content")

        if content is None:
            # No content delta (could be role, tool_calls, etc.)
            # Handle tool call argument deltas
            tool_calls = delta.get("tool_calls")
            if tool_calls:
                yield from self._process_tool_call_delta(chunk, tool_calls)
            else:
                yield sse_line
            return

        # Add content to buffer
        self._buffer += content

        # Try to extract and unmask complete tokens
        yield from self._flush_buffer(chunk)

    def _flush_buffer(self, original_chunk: dict) -> Generator[str, None, None]:
        """
        Try to flush the buffer, unmasking any complete tokens.
        """
        if not self._buffer:
            return

        # Check if buffer contains an opening "[" without closing "]"
        last_open = self._buffer.rfind("[")
        if last_open >= 0 and "]" not in self._buffer[last_open:]:
            # Potential incomplete token — check buffer size
            if len(self._buffer) - last_open < MAX_BUFFER_SIZE:
                # Buffer the incomplete part, flush the complete part
                complete = self._buffer[:last_open]
                if complete:
                    unmasked = self._unmask_text(complete)
                    self._buffer = self._buffer[last_open:]
                    yield self._rebuild_chunk(original_chunk, unmasked)
                # else: keep buffering
                return

        # No incomplete token, or buffer too large — flush everything
        unmasked = self._unmask_text(self._buffer)
        self._buffer = ""
        yield self._rebuild_chunk(original_chunk, unmasked)

    def _process_tool_call_delta(
        self, chunk: dict, tool_calls: list
    ) -> Generator[str, None, None]:
        """
        Unmask tool call argument deltas.
        Tool arguments arrive as streamed fragments — we unmask them
        to give the agent real data for tool execution.
        """
        for tc in tool_calls:
            fn = tc.get("function", {})
            args_fragment = fn.get("arguments", "")
            if args_fragment:
                unmasked = self._unmask_text(args_fragment)
                fn["arguments"] = unmasked

        yield f"data: {json.dumps(chunk)}"

    def _unmask_text(self, text: str) -> str:
        """Unmask tokens in text using the gateway's vault."""
        if not TOKEN_PATTERN.search(text):
            return text

        try:
            unmask_req = UnmaskRequest(text=text, session_id=self.session_id)
            unmask_resp = self.gateway.unmask(unmask_req)
            self._total_restored += unmask_resp.tokens_restored
            return unmask_resp.unmasked_text
        except Exception as e:
            logger.warning("Stream unmask failed: %s", e)
            return text

    def _rebuild_chunk(self, original_chunk: dict, new_content: str) -> str:
        """Rebuild an SSE data line with new content."""
        # Deep copy the chunk structure, replace content
        chunk = json.loads(json.dumps(original_chunk))
        if chunk.get("choices"):
            delta = chunk["choices"][0].get("delta", {})
            delta["content"] = new_content
        return f"data: {json.dumps(chunk)}"

    def flush(self) -> Generator[str, None, None]:
        """Flush any remaining buffered content."""
        if self._buffer:
            unmasked = self._unmask_text(self._buffer)
            # Build a minimal delta chunk for the remaining content
            chunk = {
                "choices": [{"delta": {"content": unmasked}, "index": 0}]
            }
            yield f"data: {json.dumps(chunk)}"
            self._buffer = ""

    @property
    def total_restored(self) -> int:
        return self._total_restored
