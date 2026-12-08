"""The provider boundary for the fraud risk scoring agent.

`APP_AI_BASE_URL` is an OpenAI-compatible Chat Completions endpoint, so a call is
always ``POST {APP_AI_BASE_URL}/chat/completions`` carrying ``APP_AI_MODEL`` (a
Codalio alias — sent as-is) and ``APP_AI_API_KEY`` as a bearer token. The three
names are read from the environment for every evaluation; no URL, key or model
name is written into this file.

Everything the model returns is untrusted. The agent declares its three tools to
the model over the standard ``tools`` field, executes only a call whose name is
on the allowlist and whose arguments validate against the tool's own parameter
schema, and validates the final answer against ``ai/<slug>/schema.json`` with
``jsonschema`` before it is used.

Failures raise :class:`LlmError` subclasses so the HTTP layer can answer 402 for
insufficient credits and 503 (fail safe) for everything else.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import jsonschema

SLUG = "automated-fraud-risk-scoring-engine"
AI_DIRECTORY = Path(__file__).resolve().parents[1] / "ai"
INSUFFICIENT_CREDITS = "insufficient_credits"


class LlmError(RuntimeError):
    """Base class for every failure of the provider boundary."""


class LlmConfigurationError(LlmError):
    """The provider connection is not configured for this environment."""


class InsufficientCredits(LlmError):
    """HTTP 402 with error.code == 'insufficient_credits'.

    Never retried: the operator has to top the AI account up. The message is the
    provider's own sentence so the caller can show it.
    """


class LlmProviderError(LlmError):
    """Timeout, unreachable host, auth failure, rate limit or a 5xx answer."""


class LlmOutputInvalid(LlmError):
    """The model's answer was not the JSON object the schema requires."""


# --- prompt and schema ----------------------------------------------------


def read_prompt(slug: str = SLUG) -> str:
    """Read ``ai/<slug>/prompt.md`` fresh, on every call.

    Never memoised: Project settings rewrites the file in the running preview and
    the next evaluation must use the new text without a restart.
    """
    path = AI_DIRECTORY / slug / "prompt.md"
    if not path.is_file():
        raise LlmConfigurationError(f"Prompt file is missing: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise LlmConfigurationError(f"Prompt file is empty: {path}")
    return text


def read_schema(slug: str = SLUG) -> dict[str, Any]:
    """Read ``ai/<slug>/schema.json`` fresh, on every call."""
    path = AI_DIRECTORY / slug / "schema.json"
    if not path.is_file():
        raise LlmConfigurationError(f"Schema file is missing: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise LlmConfigurationError(f"Schema file is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise LlmConfigurationError(f"Schema file is not a JSON object: {path}")
    return document


def validate_output(schema: dict[str, Any], data: Any) -> dict[str, Any]:
    """Validate the model's answer against the full capability schema."""
    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))
    if errors:
        first = errors[0]
        location = "/".join(str(part) for part in first.path) or "<root>"
        raise LlmOutputInvalid(f"Model output did not match the schema at {location}: {first.message}")
    return data


# --- transport ------------------------------------------------------------


@dataclass
class Response:
    status: int
    body: str


class Transport(Protocol):
    def post(
        self,
        *,
        url: str,
        headers: dict[str, str],
        body: str,
        timeout: float,
    ) -> Response: ...


class HttpTransport:
    """The only object that touches the network."""

    def post(
        self,
        *,
        url: str,
        headers: dict[str, str],
        body: str,
        timeout: float,
    ) -> Response:
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, headers=headers, content=body)
        except httpx.TimeoutException as exc:
            raise LlmProviderError(f"AI provider timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError(f"AI provider is unreachable: {exc}") from exc
        return Response(status=response.status_code, body=response.text)


# --- the client -----------------------------------------------------------


class ChatClient:
    """Sends one conversation to the configured Chat Completions endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        transport: Transport | None = None,
    ) -> None:
        self.base_url = (base_url or "").strip()
        self.api_key = (api_key or "").strip()
        self.model = (model or "").strip()
        self.timeout = timeout
        self.transport = transport or HttpTransport()

    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def endpoint(self) -> str:
        base = self.base_url if self.base_url.endswith("/") else f"{self.base_url}/"
        return f"{base}chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the assistant message object from one completion."""
        if not self.configured():
            raise LlmConfigurationError(
                "AI provider is not configured: APP_AI_BASE_URL, APP_AI_API_KEY and "
                "APP_AI_MODEL must be set."
            )

        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = response_format

        response = self.transport.post(
            url=self.endpoint(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            body=json.dumps(payload),
            timeout=self.timeout,
        )

        if response.status == 402:
            raise _insufficient_credits(response.body)
        if not 200 <= response.status < 300:
            raise LlmProviderError(_provider_message(response.status))

        body = _parse_body(response.body)
        choices = body.get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise LlmProviderError("AI provider returned no message.")
        return message


def _insufficient_credits(raw: str) -> LlmError:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        body = {}
    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    message = message or "The AI account is out of credits."
    if code == INSUFFICIENT_CREDITS:
        return InsufficientCredits(str(message))
    return LlmProviderError(str(message))


def _provider_message(status: int) -> str:
    if status in (401, 403):
        return "AI provider rejected the credentials."
    if status == 404:
        return "AI provider endpoint was not found."
    if status == 429:
        return "AI provider rate limit reached."
    return f"AI provider returned {status}."


def _parse_body(raw: str) -> dict[str, Any]:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LlmProviderError("AI provider returned a non-JSON body.") from exc
    if not isinstance(body, dict):
        raise LlmProviderError("AI provider returned an unexpected body.")
    return body


# --- tool calling ---------------------------------------------------------

ToolExecutor = Callable[[str, dict[str, Any]], dict[str, Any]]


def assess_with_tools(
    client: ChatClient,
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    tool_specs: list[dict[str, Any]],
    executor: ToolExecutor,
    schema: dict[str, Any],
    max_rounds: int = 4,
) -> dict[str, Any]:
    """Run the model's tool loop and return its schema-validated verdict.

    The model may call the three declared tools as often as it needs (bounded by
    ``max_rounds``); each call is checked against the allowlist and the tool's
    parameter schema before it is executed. The first message that carries no
    tool call must be the JSON verdict.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload)},
    ]
    by_name = {spec["function"]["name"]: spec["function"] for spec in tool_specs}

    for _ in range(max_rounds):
        message = client.complete(messages, tools=tool_specs, response_format={"type": "json_object"})
        calls = message.get("tool_calls") or []

        if calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": calls,
                }
            )
            for call in calls:
                messages.append(_tool_result_message(call, by_name, executor))
            continue

        return validate_output(schema, _parse_verdict(message.get("content")))

    raise LlmOutputInvalid("The agent did not return a structured verdict within its tool budget.")


def _tool_result_message(
    call: Any,
    by_name: dict[str, dict[str, Any]],
    executor: ToolExecutor,
) -> dict[str, Any]:
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    raw_arguments = function.get("arguments") if isinstance(function, dict) else None

    if name not in by_name:
        raise LlmOutputInvalid(f"The agent requested an unknown tool: {name!r}")

    arguments = _parse_arguments(raw_arguments)
    try:
        jsonschema.validate(arguments, by_name[name]["parameters"])
    except jsonschema.ValidationError as exc:
        raise LlmOutputInvalid(f"Tool arguments for {name} are invalid: {exc.message}") from exc

    result = executor(name, arguments)
    return {
        "role": "tool",
        "tool_call_id": call.get("id") or name,
        "name": name,
        "content": json.dumps(result),
    }


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LlmOutputInvalid(f"Tool arguments are not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LlmOutputInvalid("Tool arguments are not a JSON object.")
    return parsed


def _parse_verdict(content: Any) -> Any:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str) or not content.strip():
        raise LlmOutputInvalid("The agent returned an empty verdict.")
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise LlmOutputInvalid(f"The agent's verdict is not valid JSON: {exc}") from exc
