from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class LLMConfig:
    model: str = "gpt-5.4"
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    timeout: int = 60
    max_retries: int = 1

    @classmethod
    def from_env(cls, model: Optional[str] = None) -> "LLMConfig":
        return cls(
            model=model or os.getenv("DEBUGPILOT_MODEL", "gpt-5.4"),
            base_url=os.getenv("DEBUGPILOT_BASE_URL", ""),
            api_key=os.getenv("DEBUGPILOT_API_KEY", ""),
            api_key_env=os.getenv("DEBUGPILOT_API_KEY_ENV", "OPENAI_API_KEY"),
            temperature=float(os.getenv("DEBUGPILOT_TEMPERATURE", "0")),
            timeout=int(os.getenv("DEBUGPILOT_TIMEOUT", "60")),
            max_retries=int(os.getenv("DEBUGPILOT_MAX_RETRIES", "1")),
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["api_key"] = "<env>" if (self.api_key or os.getenv(self.api_key_env)) else ""
        return data


@dataclass
class LLMResponse:
    content: str
    model: str
    finish_reason: str
    raw: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LLMClient:
    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig.from_env()

    def complete(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        # DISABLED_NON_LLM: test/smoke mode returned an empty synthetic response.
        # if self.config.model == "test":
        #     return LLMResponse(
        #         content="",
        #         model="test",
        #         finish_reason="test_empty_response",
        #         raw={
        #             "mode": "test",
        #             "messages_count": len(messages),
        #             "response_format": response_format,
        #         },
        #     )
        if self.config.model == "test":
            raise RuntimeError("LLM test model is disabled; configure a real LLM model.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required for non-test LLM calls") from exc

        api_key = self.config.api_key or os.getenv(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key. Set DEBUGPILOT_API_KEY or {self.config.api_key_env}."
            )

        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url
        client = OpenAI(**client_kwargs)

        request = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "timeout": self.config.timeout,
            **kwargs,
        }
        if response_format:
            request["response_format"] = response_format

        try:
            response = client.chat.completions.create(**request)
            choice = response.choices[0]
            return LLMResponse(
                content=choice.message.content or "",
                model=self.config.model,
                finish_reason=choice.finish_reason or "",
                raw=response.model_dump() if hasattr(response, "model_dump") else {},
            )
        except Exception as exc:
            raise RuntimeError(f"LLM request failed: {type(exc).__name__}: {exc}") from exc


def build_messages(system: str, user: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
