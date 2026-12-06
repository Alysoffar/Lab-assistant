"""Protocol interfaces for LLM and Vision providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from med_assistant.telemetry import TokenUsage


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for text-generation providers."""

    name: str

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, TokenUsage]:
        """Generate a text completion and return (text, TokenUsage)."""
        ...


@runtime_checkable
class VisionProvider(Protocol):
    """Protocol for multimodal vision-language providers."""

    name: str

    def analyze_image(
        self, image_path: str, prompt: str
    ) -> tuple[str, TokenUsage]:
        """Analyze an image with a text prompt and return (response_text, TokenUsage)."""
        ...
