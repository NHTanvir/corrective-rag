"""Ask Claude for text, or for JSON that follows a schema."""

import json
from typing import Any

MODEL = "claude-opus-5-5"
# These models can decline a request and let another model answer it instead.
_WITH_FALLBACK = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}


class ModelError(RuntimeError):
    pass


class Claude:
    def __init__(self, model: str = MODEL, client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model = client, model

    def text(self, system: str, prompt: str) -> str:
        return self._send(system, prompt, "medium", {})

    def data(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        output = {"format": {"type": "json_schema", "schema": schema}}
        return json.loads(self._send(system, prompt, "low", output))

    def _send(self, system: str, prompt: str, effort: str, output: dict[str, Any]) -> str:
        options: dict[str, Any] = {}
        if self.model in _WITH_FALLBACK:
            options = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        if "haiku-4-5" not in self.model:
            output = output | {"effort": effort}
        if output:
            options["output_config"] = output
        reply = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            **options,
        )
        if reply.stop_reason == "refusal":
            raise ModelError(f"{self.model} declined the request")
        if reply.stop_reason == "max_tokens":
            raise ModelError("the reply was cut off at the token limit")
        return "".join(block.text for block in reply.content if block.type == "text").strip()
