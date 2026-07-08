from __future__ import annotations

import time
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .data_loader import write_json
from .query_budget import QueryBudget
from utils.llm_client import LLMClient, LLMConfig, LLMResponse


class LLMOutputFailure(ValueError):
    """Raised when a strict LLM stage cannot produce applicable JSON after retries."""


class LLMRuntime:
    def __init__(
        self,
        root: Path,
        budget: QueryBudget,
        config: Optional[LLMConfig] = None,
    ) -> None:
        self.root = root
        self.budget = budget
        self.client = LLMClient(config)
        self.query_log: List[Dict[str, Any]] = []

    @property
    def config(self) -> LLMConfig:
        return self.client.config

    def query(
        self,
        phase: str,
        prompt_name: str,
        messages: List[Dict[str, str]],
        metadata: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        if not self.budget.can_consume():
            raise RuntimeError("Query budget exhausted")

        request_messages = self._messages_with_json_instruction(prompt_name, messages, response_format)
        started = time.time()
        self.budget.consume()
        query_index = len(self.query_log) + 1
        print(
            f"[llm] start #{query_index} phase={phase} prompt={prompt_name} "
            f"budget={self.budget.used_queries}/{self.budget.max_queries}",
            flush=True,
        )
        try:
            response = self.client.complete(messages=request_messages, response_format=response_format)
        except Exception as exc:
            self.query_log.append(
                {
                    "index": query_index,
                    "phase": phase,
                    "prompt_name": prompt_name,
                    "model": self.config.model,
                    "messages": request_messages,
                    "metadata": metadata or {},
                    "response": None,
                    "error": str(exc),
                    "elapsed_seconds": round(time.time() - started, 6),
                    "budget": self.budget.to_dict(),
                }
            )
            print(
                f"[llm] failed #{query_index} phase={phase} "
                f"elapsed={round(time.time() - started, 3)}s error={type(exc).__name__}: {exc}",
                flush=True,
            )
            raise
        self.query_log.append(
            {
                "index": query_index,
                "phase": phase,
                "prompt_name": prompt_name,
                "model": self.config.model,
                "messages": request_messages,
                "metadata": metadata or {},
                "response": response.to_dict(),
                "elapsed_seconds": round(time.time() - started, 6),
                "budget": self.budget.to_dict(),
            }
        )
        print(
            f"[llm] done #{query_index} phase={phase} "
            f"elapsed={round(time.time() - started, 3)}s finish={response.finish_reason}",
            flush=True,
        )
        return response

    def _messages_with_json_instruction(
        self,
        prompt_name: str,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        if not response_format or response_format.get("type") != "json_object":
            return messages
        if prompt_name == "specification_expansion.txt":
            return messages
        if any("json" in str(message.get("content", "")).lower() for message in messages):
            return messages
        patched = list(messages)
        patched.append(
            {
                "role": "user",
                "content": "Return a valid JSON object only.",
            }
        )
        return patched

    def hook(
        self,
        phase: str,
        prompt_name: str,
        messages: List[Dict[str, str]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "phase": phase,
            "prompt_name": prompt_name,
            "model": self.config.model,
            "messages": messages,
            "metadata": metadata or {},
            "budget": self.budget.to_dict(),
            "status": "hook_only",
        }

    def write_log(self, output_path: Path) -> None:
        write_json(
            output_path,
            {
                "config": self.config.to_dict(),
                "budget": self.budget.to_dict(),
                "usage": self.usage_summary(),
                "queries": self.query_log,
            },
        )

    def usage_summary(self) -> Dict[str, Any]:
        prompt_tokens = 0
        cached_prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        for item in self.query_log:
            usage = self._usage_from_log_item(item)
            prompt_tokens += usage["prompt_tokens"]
            cached_prompt_tokens += usage["cached_prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            total_tokens += usage["total_tokens"]
        return {
            "query_count": len(self.query_log),
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_prompt_tokens,
            "billable_prompt_tokens": max(prompt_tokens - cached_prompt_tokens, 0),
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": self._estimate_cost_usd(prompt_tokens, cached_prompt_tokens, completion_tokens),
            "cost_source": self._cost_source(),
        }

    def _usage_from_log_item(self, item: Dict[str, Any]) -> Dict[str, int]:
        response = item.get("response")
        if not isinstance(response, dict):
            return {"prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        raw = response.get("raw")
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if not isinstance(usage, dict):
            return {"prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        prompt_tokens = self._int_usage(usage, "prompt_tokens")
        completion_tokens = self._int_usage(usage, "completion_tokens")
        total_tokens = self._int_usage(usage, "total_tokens")
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        prompt_details = usage.get("prompt_tokens_details")
        cached_prompt_tokens = 0
        if isinstance(prompt_details, dict):
            cached_prompt_tokens = self._int_usage(prompt_details, "cached_tokens")
        return {
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def _int_usage(self, usage: Dict[str, Any], key: str) -> int:
        value = usage.get(key, 0)
        if isinstance(value, bool):
            return 0
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _estimate_cost_usd(self, prompt_tokens: int, cached_prompt_tokens: int, completion_tokens: int) -> float:
        input_per_1m, cached_per_1m, completion_per_1m = self._price_per_1m()
        billable_prompt_tokens = max(prompt_tokens - cached_prompt_tokens, 0)
        return round(
            billable_prompt_tokens / 1_000_000.0 * input_per_1m
            + cached_prompt_tokens / 1_000_000.0 * cached_per_1m
            + completion_tokens / 1_000_000.0 * completion_per_1m,
            8,
        )

    def _price_per_1m(self) -> tuple[float, float, float]:
        input_price = self._float_env("DEBUGPILOT_COST_PER_1M_INPUT")
        cached_price = self._float_env("DEBUGPILOT_COST_PER_1M_CACHED_INPUT")
        completion_price = self._float_env("DEBUGPILOT_COST_PER_1M_OUTPUT")
        if input_price or cached_price or completion_price:
            return input_price, cached_price, completion_price

        model = self.config.model.lower()
        if model == "gpt-5.4":
            return 2.5, 0.25, 15.0
        return 0.0, 0.0, 0.0

    def _cost_source(self) -> str:
        if self._has_price_env():
            return "DEBUGPILOT_COST_PER_1M_* env vars"
        if self.config.model.lower() == "gpt-5.4":
            return "built_in_gpt-5.4_per_1m_pricing"
        return "not_configured"

    def _float_env(self, name: str) -> float:
        import os

        value = os.getenv(name, "")
        if not value:
            return 0.0
        try:
            return float(value)
        except ValueError:
            return 0.0

    def _has_price_env(self) -> bool:
        import os

        return bool(
            os.getenv("DEBUGPILOT_COST_PER_1M_INPUT")
            or os.getenv("DEBUGPILOT_COST_PER_1M_CACHED_INPUT")
            or os.getenv("DEBUGPILOT_COST_PER_1M_OUTPUT")
        )

    def _parse_json(self, content: str) -> Dict[str, Any] | None:
        text = content.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                return None
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None

    def strict_json_apply(
        self,
        phase: str,
        prompt_name: str,
        messages: List[Dict[str, str]],
        apply_fn: Callable[[Dict[str, Any]], Any],
        metadata: Optional[Dict[str, Any]] = None,
        max_attempts: int = 3,
        retry_with_error_feedback: bool = False,
    ) -> Tuple[Dict[str, Any], Any]:
        attempts = []
        last_error = ""
        active_messages = list(messages)
        for attempt_index in range(1, max_attempts + 1):
            if not self.budget.can_consume():
                raise RuntimeError(
                    f"{phase} failed before attempt {attempt_index}: query budget exhausted"
                )
            try:
                response = self.query(
                    phase=phase,
                    prompt_name=prompt_name,
                    messages=active_messages,
                    metadata={
                        **(metadata or {}),
                        "attempt": attempt_index,
                        "strict_apply": True,
                        "retry_with_error_feedback": retry_with_error_feedback,
                    },
                    response_format={"type": "json_object"},
                )
            except Exception as exc:
                last_error = f"llm_request_error: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "response": None,
                        "parsed": None,
                        "reason": last_error,
                    }
                )
                if retry_with_error_feedback:
                    active_messages = self._messages_with_retry_error_feedback(
                        active_messages,
                        attempt_index,
                        last_error,
                        response_content=None,
                    )
                continue
            parsed = self._parse_json(response.content)
            if parsed is None:
                last_error = "empty_or_invalid_json"
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "response": response.to_dict(),
                        "parsed": None,
                        "reason": last_error,
                    }
                )
                if retry_with_error_feedback:
                    active_messages = self._messages_with_retry_error_feedback(
                        active_messages,
                        attempt_index,
                        last_error,
                        response_content=response.content,
                    )
                continue

            try:
                applied_result = apply_fn(parsed)
            except Exception as exc:
                last_error = f"schema_or_apply_error: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "response": response.to_dict(),
                        "parsed": parsed,
                        "reason": last_error,
                    }
                )
                if retry_with_error_feedback:
                    active_messages = self._messages_with_retry_error_feedback(
                        active_messages,
                        attempt_index,
                        last_error,
                        response_content=response.content,
                    )
                continue

            hook = {
                "enabled": True,
                "applied": True,
                "reason": "parsed_and_applied",
                "attempts": attempts
                + [
                    {
                        "attempt": attempt_index,
                        "response": response.to_dict(),
                        "parsed": parsed,
                        "reason": "parsed_and_applied",
                    }
                ],
                "response": response.to_dict(),
                "parsed": parsed,
            }
            return hook, applied_result

        raise LLMOutputFailure(f"{phase} failed after {max_attempts} LLM attempts: {last_error}")

    def _messages_with_retry_error_feedback(
        self,
        messages: List[Dict[str, str]],
        attempt_index: int,
        error_report: str,
        response_content: Optional[str],
    ) -> List[Dict[str, str]]:
        updated = list(messages)
        if response_content is not None:
            updated.append(
                {
                    "role": "assistant",
                    "content": response_content,
                }
            )
        updated.append(
            {
                "role": "user",
                "content": (
                    f"Your previous JSON answer for attempt {attempt_index} could not be applied.\n"
                    f"Error report: {error_report}\n\n"
                    "Update your previous answer instead of starting over. Preserve the same task and "
                    "return one corrected JSON object only. Pay special attention to the reported "
                    "schema, validation, line coverage, and partition-case constraints."
                ),
            }
        )
        return updated
