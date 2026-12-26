from dataclasses import dataclass, field
from typing import Any, Protocol

from app import config


class ProviderError(RuntimeError):
    """Error raised when the external LLM/embedding provider fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model_name: str = ""
    raw_content: Any = None


class LLMProvider(Protocol):
    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def generate(
        self,
        system_instruction: str,
        contents: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        ...


def _classify_provider_exception(exc: Exception) -> ProviderError:
    message = str(exc)
    lower = message.lower()

    if "timeout" in lower or "timed out" in lower or "deadline" in lower:
        return ProviderError(
            "The AI service timed out. Please try again.",
            status_code=504,
        )
    if "429" in message or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
        return ProviderError(
            "The AI service rate limit or quota was exceeded. Please try again shortly.",
            status_code=429,
        )
    if "api key" in lower or "401" in message or "permission_denied" in lower:
        return ProviderError(
            "The AI service rejected the configured API key.",
            status_code=503,
        )
    return ProviderError(
        "The AI service encountered an unexpected error. Please try again later.",
        status_code=502,
    )


class GeminiProvider:
    """Google Gemini provider backed by the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        embedding_model: str | None = None,
        timeout_seconds: float | None = None,
    ):
        self._explicit_api_key = api_key
        self.model_name = model_name or config.GEMINI_MODEL
        self.embedding_model = embedding_model or config.GEMINI_EMBEDDING_MODEL
        self.timeout_seconds = timeout_seconds or config.GEMINI_TIMEOUT_SECONDS
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = (
            self._explicit_api_key.strip()
            if self._explicit_api_key is not None
            else None
        )
        if not api_key:
            try:
                api_key = config.get_gemini_api_key()
            except RuntimeError as exc:
                raise ProviderError(str(exc), status_code=503) from exc

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderError(
                "google-genai SDK is not installed.",
                status_code=503,
            ) from exc

        http_options = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
        self._client = genai.Client(api_key=api_key, http_options=http_options)
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.embedding_model,
                contents=texts,
            )
            embeddings = getattr(response, "embeddings", None) or []
            vectors = [list(item.values) for item in embeddings]
            if len(vectors) != len(texts):
                raise ProviderError(
                    "Embedding provider returned an unexpected number of vectors.",
                    status_code=502,
                )
            return vectors
        except ProviderError:
            raise
        except Exception as exc:
            raise _classify_provider_exception(exc) from exc

    def generate(
        self,
        system_instruction: str,
        contents: list[dict[str, Any]],
        tool_declarations: list[dict[str, Any]] | None = None,
    ) -> LLMResult:
        client = self._get_client()
        try:
            from google.genai import types

            formatted_contents = []
            for item in contents:
                if isinstance(item, dict) and "raw_content" in item:
                    formatted_contents.append(item["raw_content"])
                elif isinstance(item, dict) and item.get("role") == "tool":
                    parts = [
                        types.Part.from_function_response(
                            name=fr["name"],
                            response=fr["response"],
                        )
                        for fr in item["function_responses"]
                    ]
                    formatted_contents.append(types.Content(role="user", parts=parts))
                else:
                    role = "model" if item["role"] == "assistant" else "user"
                    formatted_contents.append(
                        types.Content(
                            role=role,
                            parts=[types.Part.from_text(text=item["content"])],
                        )
                    )

            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": 0.2,
            }
            if tool_declarations:
                cfg_kwargs["tools"] = [
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(**decl) for decl in tool_declarations
                        ]
                    )
                ]

            response = client.models.generate_content(
                model=self.model_name,
                contents=formatted_contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )

            tool_calls: list[ToolCall] = []
            text_parts: list[str] = []
            raw_content = None

            candidates = getattr(response, "candidates", None) or []
            if candidates:
                raw_content = getattr(candidates[0], "content", None)
                parts = getattr(raw_content, "parts", None) or []
                for part in parts:
                    fc = getattr(part, "function_call", None)
                    if fc is not None and getattr(fc, "name", None):
                        fc_args = fc.args if isinstance(getattr(fc, "args", None), dict) else {}
                        tool_calls.append(
                            ToolCall(
                                name=str(fc.name),
                                args=dict(fc_args),
                            )
                        )
                    part_text = getattr(part, "text", None)
                    if isinstance(part_text, str) and part_text:
                        text_parts.append(part_text)

            text = "\n".join(text_parts).strip()
            if not text and not tool_calls:
                try:
                    fallback_text = getattr(response, "text", None)
                except Exception:
                    fallback_text = None
                text = fallback_text.strip() if isinstance(fallback_text, str) else ""

            return LLMResult(
                text=text,
                tool_calls=tool_calls,
                model_name=self.model_name,
                raw_content=raw_content,
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise _classify_provider_exception(exc) from exc


def get_default_provider() -> LLMProvider:
    """FastAPI dependency returning the configured GeminiProvider."""
    return GeminiProvider()

