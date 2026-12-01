"""Google Gemini provider: generateContent over HTTPS with a JSON response (plan section 16, decision 21)."""

import asyncio
import base64
import json
import logging
from typing import Any

import httpx

from app.ai.base import AIError, AIRequest

logger = logging.getLogger(__name__)

RETRY_DELAY_SECONDS = 1.0
# Status codes worth one more try: the provider is busy or briefly down. 429 is the free tier's rate limit.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def create_gemini_client(base_url: str, timeout_seconds: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(timeout_seconds), follow_redirects=False)


def _body(request: AIRequest) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"text": request.prompt}]
    if request.image is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": request.image.mime_type,
                    "data": base64.b64encode(request.image.data).decode("ascii"),
                }
            }
        )
    return {
        "systemInstruction": {"parts": [{"text": request.system}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": request.temperature,
            "responseMimeType": "application/json",
            "responseSchema": request.schema,
        },
    }


def parse_answer(payload: Any) -> dict[str, Any]:
    """The JSON object in the first candidate's text parts. Raises AIError for blocked or malformed answers."""
    if not isinstance(payload, dict):
        raise AIError("Unexpected Gemini response")
    feedback = payload.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise AIError(f"Gemini blocked the request: {feedback['blockReason']}")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise AIError("Gemini returned no answer")
    content = candidates[0].get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        raise AIError(f"Gemini returned no text (finish reason {candidates[0].get('finishReason')})")
    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
    try:
        answer = json.loads(text)
    except ValueError as exc:
        raise AIError("Gemini returned text that is not JSON") from exc
    if not isinstance(answer, dict):
        raise AIError("Gemini returned JSON that is not an object")
    return answer


class GeminiProvider:
    name = "gemini"

    def __init__(self, client: httpx.AsyncClient, *, api_key: str, model: str) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model

    async def generate_json(self, request: AIRequest) -> dict[str, Any]:
        url = f"/v1beta/models/{self._model}:generateContent"
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        body = _body(request)
        for attempt in (1, 2):
            try:
                response = await self._client.post(url, headers=headers, json=body)
            except httpx.HTTPError as exc:
                if attempt == 1:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise AIError(f"Gemini is not reachable: {type(exc).__name__}") from exc
            if response.status_code in RETRYABLE_STATUS and attempt == 1:
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue
            if response.status_code != httpx.codes.OK:
                # The body can echo the request; log only the status.
                logger.warning("Gemini call failed with HTTP %s", response.status_code)
                raise AIError(f"Gemini answered HTTP {response.status_code}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise AIError("Gemini answered with invalid JSON") from exc
            return parse_answer(payload)
        raise AIError("Gemini did not answer")  # pragma: no cover - the loop always returns or raises

    async def aclose(self) -> None:
        await self._client.aclose()
