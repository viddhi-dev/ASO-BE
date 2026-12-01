"""Deterministic AI provider for tests and local UI work without a key (AI_PROVIDER=fake). No network."""

from typing import Any

from app.ai.base import AIError, AIRequest

FAKE_HEADLINE = "Read by AI"
FAKE_SUBHEADLINE = "Fake vision provider"


def fake_rewrite(main: str, text: str, limit: int) -> str:
    """The main keyword first, then the current text, cut to the limit at a word boundary."""
    base = f"{main.capitalize()}. {text}".strip() if text.strip() else f"{main.capitalize()} made simple."
    if len(base) <= limit:
        return base
    cut = base[:limit].rsplit(" ", 1)[0]
    return cut or base[:limit]


class FakeProvider:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[AIRequest] = []

    async def generate_json(self, request: AIRequest) -> dict[str, Any]:
        self.calls.append(request)
        task = request.tags.get("task")
        if task == "rewrite":
            return {"text": fake_rewrite(request.tags["main"], request.tags["text"], int(request.tags["limit"]))}
        if task == "image_text":
            return {"headline": FAKE_HEADLINE, "subheadline": FAKE_SUBHEADLINE}
        raise AIError(f"The fake provider has no answer for task {task!r}")

    async def aclose(self) -> None:
        return None
