from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from .models import BlockTreeNode, ConsistencyResult, Oracle, Specification


class ConsistencyChecker:
    def check_with_report(
        self,
        observed_state: Any,
        oracle: Oracle,
        specification: Specification,
        node: BlockTreeNode,
        debugging_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        result = self.check(observed_state, oracle)
        consistent_targets = []
        if result.status == "consistent":
            consistent_targets.append(result.target)
        summary = self._summary(node, result)
        return {
            "phase": "Consistency Checking",
            "node_id": node.node_id,
            "oracle": oracle.to_dict(),
            "observed": observed_state,
            "steps": [
                {
                    "index": 0,
                    "name": "collect_outputs",
                    "status": "io_extracted" if self._has_outputs(observed_state) else "fallback",
                    "detail": "Observed state includes node-level IO outputs when available.",
                },
                {
                    "index": 1,
                    "name": "key_value_exact_matching",
                    "status": result.status if result.method in ("key_value", "exact_string") else "not_final",
                    "consistent_targets": consistent_targets,
                },
                {
                    "index": 2,
                    "name": "normalized_matching",
                    "status": result.status if result.method == "normalized_string" else "not_needed",
                    "consistent_targets": consistent_targets,
                },
                {
                    "index": 3,
                    "name": "llm_judgment_fallback",
                    "status": "not_called",
                    "detail": "Prompt hook is recorded, but no LLM API is called in the current skeleton.",
                },
            ],
            "debugging_context": [dict(entry) for entry in debugging_context],
            "result": result.to_dict(),
            "current_debugging_summary": summary,
        }

    def apply_llm_consistency(
        self,
        consistency_result: Dict[str, Any],
        parsed: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError("Consistency LLM returned no valid JSON")
        status = parsed.get("status")
        if status not in {"consistent", "inconsistent", "unknown"}:
            raise ValueError(f"Invalid consistency status: {status!r}")
        consistent_targets = self._target_list(parsed, "consistent_targets")
        inconsistent_targets = self._target_list(parsed, "inconsistent_targets")
        summary = self._required_text(parsed, "summary")

        if status == "consistent" and inconsistent_targets:
            raise ValueError("Consistency status is consistent but inconsistent_targets is non-empty")
        if status == "inconsistent" and not inconsistent_targets:
            raise ValueError("Consistency status is inconsistent but inconsistent_targets is empty")

        updated = dict(consistency_result)
        result = dict(updated["result"])
        result["status"] = status
        result["method"] = "llm_semantic"
        result["reason"] = summary
        result["consistent_targets"] = consistent_targets
        result["inconsistent_targets"] = inconsistent_targets
        updated["result"] = result
        updated["current_debugging_summary"] = summary
        updated["llm_applied"] = True
        updated["llm_validation"] = {
            "valid": True,
            "consistent_targets": consistent_targets,
            "inconsistent_targets": inconsistent_targets,
        }

        steps = [dict(step) for step in updated.get("steps", [])]
        for step in steps:
            if step.get("name") == "llm_judgment_fallback":
                step["status"] = status
                step["consistent_targets"] = consistent_targets
                step["inconsistent_targets"] = inconsistent_targets
                step["detail"] = summary
        updated["steps"] = steps
        return updated

    def check(self, observed_state: Any, oracle: Oracle) -> ConsistencyResult:
        found, observed = self._lookup(observed_state, oracle.target)
        if not found:
            return ConsistencyResult(
                target=oracle.target,
                observed=None,
                expected=oracle.expected,
                status="unknown",
                method="key_value",
                reason="Target was not found in observed output state.",
            )

        if str(observed) == str(oracle.expected):
            return ConsistencyResult(
                target=oracle.target,
                observed=observed,
                expected=oracle.expected,
                status="consistent",
                method="exact_string",
                reason="Observed and expected strings match exactly.",
            )

        if self._normalize(observed) == self._normalize(oracle.expected):
            return ConsistencyResult(
                target=oracle.target,
                observed=observed,
                expected=oracle.expected,
                status="consistent",
                method="normalized_string",
                reason="Observed and expected values match after normalization.",
            )

        return ConsistencyResult(
            target=oracle.target,
            observed=observed,
            expected=oracle.expected,
            status="inconsistent",
            method="normalized_string",
            reason="Observed target exists but does not match expected value.",
        )

    def _lookup(self, observed_state: Any, target: str) -> tuple[bool, Optional[Any]]:
        if isinstance(observed_state, Mapping):
            if target in observed_state:
                return True, observed_state[target]
            variables = observed_state.get("variables")
            if isinstance(variables, list):
                for var in variables:
                    if isinstance(var, Mapping) and var.get("name") == target:
                        return True, var.get("value")
            for value in observed_state.values():
                found, observed = self._lookup(value, target)
                if found:
                    return True, observed
        elif isinstance(observed_state, list):
            for item in observed_state:
                found, observed = self._lookup(item, target)
                if found:
                    return True, observed
        return False, None

    def _has_outputs(self, observed_state: Any) -> bool:
        found, outputs = self._lookup(observed_state, "outputs")
        return bool(found and isinstance(outputs, Mapping) and outputs.get("variables"))

    def _normalize(self, value: Any) -> str:
        text = str(value).strip().strip("\"'")
        text = re.sub(r"\s+", " ", text)
        try:
            return str(float(text))
        except ValueError:
            return text

    def _summary(self, node: BlockTreeNode, result: ConsistencyResult) -> str:
        if result.status == "consistent":
            return (
                f"{node.node_id} is consistent with the current oracle for {result.target}; "
                "mark it as fault-unrelated for this round."
            )
        if result.status == "inconsistent":
            return (
                f"{node.node_id} is inconsistent with the current oracle for {result.target}; "
                "treat it as fault-related and move debugging into this node."
            )
        return (
            f"{node.node_id} cannot be judged mechanically for {result.target}; "
            "keep it available for later LLM-based checking."
        )

    def _target_list(self, data: Dict[str, Any], key: str) -> List[str]:
        value = data.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list")
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{key}[{index}] must be a non-empty string")
            result.append(item.strip())
        return result

    def _required_text(self, data: Dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()
