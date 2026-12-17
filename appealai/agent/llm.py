"""Client for any OpenAI compatible chat server (llama.cpp, vLLM), with output constrained to a JSON schema."""

from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from appealai.agent.budget import OUTPUT_TOKENS

T = TypeVar("T", bound=BaseModel)


class DraftError(RuntimeError):
    """The model returned something that is not a valid instance of the schema."""


class ChatClient(Protocol):
    def structured(
        self, messages: list[dict[str, str]], schema: type[T], json_schema: dict[str, Any] | None = None
    ) -> T: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout: float = 600,
        max_tokens: int = OUTPUT_TOKENS,
        temperature: float = 0.2,
        client: httpx.Client | None = None,
    ):
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, headers=headers)
        self.last_usage: dict[str, Any] = {}

    def structured(
        self, messages: list[dict[str, str]], schema: type[T], json_schema: dict[str, Any] | None = None
    ) -> T:
        """Ask for output matching json_schema (default: schema's own), then validate it as schema."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": json_schema or schema.model_json_schema(),
                    "strict": True,
                },
            },
        }
        r = self._http.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        self.last_usage = {**data.get("usage", {}), **data.get("timings", {})}
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if choice.get("finish_reason") == "length":
            raise DraftError(f"the model ran out of tokens after {len(content)} characters")
        try:
            return schema.model_validate_json(content)
        except ValidationError as e:
            raise DraftError(f"the model returned invalid output: {e.errors()[0]['msg']}") from e
