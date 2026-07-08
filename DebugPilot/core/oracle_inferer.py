from __future__ import annotations

from typing import Any, Dict, List

from .models import BlockTreeNode, Oracle, Specification


class OracleInferer:
    def infer(
        self,
        node: BlockTreeNode,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        oracle = self._infer_deterministic_node_oracle(node, specification)
        return {
            "phase": "Oracle Inference",
            "node_id": node.node_id,
            "debugging_context": [dict(entry) for entry in debugging_context],
            "oracle": oracle.to_dict(),
        }

    def apply_llm_oracle(
        self,
        oracle_result: Dict[str, Any],
        parsed: Dict[str, Any] | None,
        specification: Specification,
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError("Oracle Inference LLM returned no valid JSON")
        analysis = self._required_text(parsed, "analysis")
        oracle = parsed.get("oracle")
        if not isinstance(oracle, dict):
            raise ValueError("oracle must be an object")
        target = self._required_text(oracle, "target")
        if "expected" not in oracle:
            raise ValueError("oracle.expected is required")
        expected = oracle.get("expected")
        if expected is None:
            raise ValueError("oracle.expected must not be null")
        source_spec_id = oracle.get("source_spec_id", specification.id)
        if not isinstance(source_spec_id, str) or not source_spec_id.strip():
            raise ValueError("oracle.source_spec_id must be a non-empty string when provided")

        updated = dict(oracle_result)
        updated["oracle"] = {
            "target": target,
            "expected": expected,
            "analysis": analysis,
            "source_spec_id": source_spec_id.strip(),
        }
        updated["llm_applied"] = True
        updated["llm_validation"] = {
            "valid": True,
            "target": target,
            "source_spec_id": source_spec_id.strip(),
        }
        return updated

    def _infer_deterministic_node_oracle(self, node: BlockTreeNode, specification: Specification) -> Oracle:
        return Oracle(
            target="top_level",
            expected=specification.expected_outputs.get("top_level", "no unexpected test failure"),
            analysis=(
                f"Analysis: no task-specific deterministic oracle is available for {node.node_id}; "
                "inherit the top-level test expectation. A precise node-level oracle requires an LLM result."
            ),
            source_spec_id=specification.id,
        )

    def _required_text(self, data: Dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()
