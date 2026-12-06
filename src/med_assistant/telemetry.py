"""Structured logging and per-run telemetry collection."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from typing import Iterator

from pydantic import BaseModel, Field


def get_logger(name: str) -> logging.Logger:
    """Configure and return a structured logger without exposing secrets."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class TokenUsage(BaseModel):
    """Token accounting for an LLM or VLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class ToolCallRecord(BaseModel):
    """Telemetry record for a single tool invocation."""

    tool_name: str
    success: bool
    latency_ms: float
    error_message: str | None = None


class RunTelemetry(BaseModel):
    """Aggregated telemetry for a single pipeline or baseline execution."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    case_id: str
    started_at: float = Field(default_factory=time.perf_counter)
    total_latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    providers_used: list[str] = Field(default_factory=list)
    node_latencies_ms: dict[str, float] = Field(default_factory=dict)

    def add_tokens(self, usage: TokenUsage) -> None:
        self.token_usage = self.token_usage + usage

    def record_provider(self, provider_name: str) -> None:
        if provider_name and provider_name not in self.providers_used:
            self.providers_used.append(provider_name)

    def record_tool_call(
        self,
        tool_name: str,
        success: bool,
        latency_ms: float,
        error_message: str | None = None,
    ) -> None:
        self.tool_calls.append(
            ToolCallRecord(
                tool_name=tool_name,
                success=success,
                latency_ms=round(latency_ms, 2),
                error_message=error_message,
            )
        )

    @property
    def tool_call_success_rate(self) -> float:
        if not self.tool_calls:
            return 1.0
        succeeded = sum(1 for tc in self.tool_calls if tc.success)
        return succeeded / len(self.tool_calls)

    def finalize(self) -> None:
        self.total_latency_ms = round((time.perf_counter() - self.started_at) * 1000.0, 2)


@contextmanager
def measure_latency() -> Iterator[list[float]]:
    """Context manager yielding a single-element list populated with elapsed ms."""
    result = [0.0]
    start = time.perf_counter()
    try:
        yield result
    finally:
        result[0] = round((time.perf_counter() - start) * 1000.0, 2)
