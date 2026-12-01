"""AI provider interface (plan sections 16 and 22.1). Providers turn a prompt into JSON; prompts live in prompts.py."""

from dataclasses import dataclass, field
from typing import Any, Protocol


class AIError(Exception):
    """The AI call did not give a usable answer (network, provider error, blocked or malformed output)."""


class AIQuotaError(AIError):
    """The global daily AI budget is used up (AI_MAX_CALLS_PER_DAY)."""


@dataclass(frozen=True, slots=True)
class ImagePart:
    data: bytes
    mime_type: str


@dataclass(frozen=True, slots=True)
class AIRequest:
    """One model call: fixed instructions, the user's data as text, an optional image, and the JSON shape wanted."""

    system: str
    prompt: str
    schema: dict[str, Any]
    image: ImagePart | None = None
    temperature: float = 0.4
    # Free-form tags that make the request recognisable to the fake provider (never sent to a real model).
    tags: dict[str, str] = field(default_factory=dict)


class AIProvider(Protocol):
    name: str

    async def generate_json(self, request: AIRequest) -> dict[str, Any]:
        """The model's answer as a JSON object. Raises AIError."""
        ...

    async def aclose(self) -> None: ...
