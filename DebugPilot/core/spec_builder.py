from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from .models import Specification


class SpecificationBuilder:
    def build_initial(self, debug_data: Dict[str, Any], root_node_id: str) -> Specification:
        start_info = debug_data["start_info"]
        test_context = start_info.get("test_context", "")
        requirements = [
            "The failing test should complete according to its intended assertions and without the reported failure."
        ]

        constraints = []
        failure = start_info.get("test_failure", "")
        if failure:
            constraints.append(f"Observed failure: {failure}")
        if test_context:
            constraints.append(f"Test context: {test_context}")

        return Specification(
            id="S0",
            scope_node_id=root_node_id,
            requirements=requirements,
            constraints=constraints,
            known_inputs={},
            expected_outputs={"top_level": "no unexpected test failure"},
            steps=self._generic_initial_steps(start_info),
        )

    def from_llm_json(
        self,
        parsed: Dict[str, Any] | None,
        root_node_id: str,
    ) -> Specification:
        if not isinstance(parsed, dict):
            raise ValueError("Specification Builder returned no valid JSON object")

        spec_id = self._text_field(parsed, "id", default="S0")
        scope_node_id = self._text_field(parsed, "scope_node_id", default=root_node_id)
        if scope_node_id != root_node_id:
            raise ValueError(
                f"Specification scope_node_id {scope_node_id!r} does not match root node {root_node_id!r}"
            )

        requirements = self._string_list(parsed, "requirements", required=True)
        constraints = self._string_list(parsed, "constraints", required=False)
        known_inputs = self._dict_field(parsed, "known_inputs", required=False)
        expected_outputs = self._dict_field(parsed, "expected_outputs", required=False)
        steps = self._steps(parsed.get("steps"), spec_id)
        validated_expectations = parsed.get("validated_expectations", [])
        if not isinstance(validated_expectations, list):
            raise ValueError("validated_expectations must be a list when provided")

        return Specification(
            id=spec_id,
            scope_node_id=scope_node_id,
            parent_id=parsed.get("parent_id"),
            insert_position=parsed.get("insert_position"),
            requirements=requirements,
            constraints=constraints,
            known_inputs=known_inputs,
            expected_outputs=expected_outputs or {"top_level": "no unexpected test failure"},
            steps=steps,
            validated_expectations=validated_expectations,
        )

    def _find_failing_test_snippet(self, debug_data: Dict[str, Any]) -> Dict[str, Any]:
        start_info = debug_data["start_info"]
        test_unit = start_info.get("test_unit", "")
        inline_snippet = self._inline_test_snippet(start_info)
        if inline_snippet:
            return {
                "signature": test_unit,
                "snippet": inline_snippet,
            }
        code_info = debug_data.get("code_info", {})
        if isinstance(code_info, dict):
            candidates = [test_unit]
            if "#" in test_unit:
                candidates.append(test_unit.split("#", 1)[0])
            for signature in candidates:
                record = code_info.get(signature)
                if isinstance(record, dict):
                    return {
                        "signature": signature,
                        "snippet": record.get("whole", ""),
                    }
        return {}

    def _inline_test_snippet(self, start_info: Dict[str, Any]) -> str:
        for key in ("test_snippet", "test_code", "test_unit_code", "test_method_code"):
            value = start_info.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""

    def _generic_initial_steps(
        self,
        start_info: Dict[str, Any],
    ) -> list[Dict[str, Any]]:
        semantic_behavior = "Execute the failing test and preserve its intended assertions."
        if start_info.get("test_task"):
            semantic_behavior = start_info["test_task"]
        return [
            {
                "id": "S0.s1",
                "semantic_behavior": semantic_behavior,
                "input": self._empty_variable_table(),
                "expected_output": self._empty_variable_table(),
                "constraints": [
                    "Treat the failing test intent as the primary source of expected behavior.",
                    "Do not copy suspicious implementation behavior into the Specification.",
                ],
                "children": [],
            }
        ]

    def _steps(self, value: Any, spec_id: str) -> List[Dict[str, Any]]:
        if not isinstance(value, list) or not value:
            raise ValueError("steps must be a non-empty list")
        seen_ids: Set[str] = set()
        next_index = [1]
        return [
            self._step(step, spec_id, index + 1, seen_ids, next_index)
            for index, step in enumerate(value)
        ]

    def _step(
        self,
        value: Any,
        spec_id: str,
        index: int,
        seen_ids: Set[str],
        next_index: List[int],
    ) -> Dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"step {index} must be an object")
        step_id = self._text_field(value, "id", default="")
        if not step_id:
            step_id = self._next_step_id(spec_id, seen_ids, next_index)
        self._validate_step_id(step_id, spec_id, seen_ids)
        semantic_behavior = self._text_field(value, "semantic_behavior", required=True)
        input_data = self._variable_table_field(value, "input")
        expected_output = self._variable_table_field(value, "expected_output")
        constraints = self._string_list(value, "constraints", required=False)
        children_value = value.get("children", [])
        if not isinstance(children_value, list):
            raise ValueError(f"children for {step_id} must be a list")
        children = [
            self._step(child, spec_id, child_index + 1, seen_ids, next_index)
            for child_index, child in enumerate(children_value)
        ]
        return {
            "id": step_id,
            "semantic_behavior": semantic_behavior,
            "input": input_data,
            "expected_output": expected_output,
            "constraints": constraints,
            "children": children,
        }

    def _empty_variable_table(self) -> Dict[str, Any]:
        return {"variables": []}

    def _variable_table_field(self, data: Dict[str, Any], key: str) -> Dict[str, Any]:
        value = data.get(key, {})
        if value is None:
            return self._empty_variable_table()
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be an object")
        variables = value.get("variables", [])
        if variables is None:
            variables = []
        if not isinstance(variables, list):
            raise ValueError(f"{key}.variables must be a list")
        return {"variables": self._compact_variable_rows(variables, key)}

    def _compact_variable_rows(self, variables: List[Any], key: str) -> List[List[str]]:
        rows: List[List[str]] = []
        for index, item in enumerate(variables):
            if isinstance(item, dict):
                row = [str(item.get("type", "")), str(item.get("name", ""))]
            elif isinstance(item, list):
                row = [str(part) for part in item[:2]]
            else:
                raise ValueError(f"{key}.variables[{index}] must be a [type, name] list or object")
            while len(row) < 2:
                row.append("")
            rows.append(row[:2])
        return rows

    def _next_step_id(self, spec_id: str, seen_ids: Set[str], next_index: List[int]) -> str:
        while True:
            step_id = f"{spec_id}.s{next_index[0]}"
            next_index[0] += 1
            if step_id not in seen_ids:
                return step_id

    def _validate_step_id(self, step_id: str, spec_id: str, seen_ids: Set[str]) -> None:
        if not re.fullmatch(rf"{re.escape(spec_id)}\.s\d+", step_id):
            raise ValueError(f"step id {step_id!r} must use global short form {spec_id}.s<N>.")
        if step_id in seen_ids:
            raise ValueError(f"Duplicate step id in Specification: {step_id}")
        seen_ids.add(step_id)

    def _text_field(
        self,
        data: Dict[str, Any],
        key: str,
        default: str = "",
        required: bool = False,
    ) -> str:
        value = data.get(key, default)
        if required and not value:
            raise ValueError(f"{key} is required")
        if value is None:
            return default
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        value = value.strip()
        if required and not value:
            raise ValueError(f"{key} is required")
        return value

    def _string_list(self, data: Dict[str, Any], key: str, required: bool) -> List[str]:
        value = data.get(key, [])
        if required and not value:
            raise ValueError(f"{key} is required")
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a list")
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{key}[{index}] must be a non-empty string")
            result.append(item.strip())
        if required and not result:
            raise ValueError(f"{key} is required")
        return result

    def _dict_field(self, data: Dict[str, Any], key: str, required: bool) -> Dict[str, Any]:
        value = data.get(key, {})
        if required and not value:
            raise ValueError(f"{key} is required")
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be an object")
        return value
