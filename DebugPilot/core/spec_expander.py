from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Dict, List, Set

from .models import BlockTreeNode, Specification


class SpecificationExpander:
    def expand_child(
        self,
        specification: Specification,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        child_id: str,
        debug_data: Dict[str, Any],
        context: str = "",
    ) -> Dict[str, Any]:
        if child_id not in nodes[parent_id].children:
            raise ValueError(f"{child_id} is not a child of {parent_id}")
        parent = nodes[parent_id]
        child = nodes[child_id]
        patch = self._build_patch(specification, parent, child, nodes, debug_data, context)
        expanded = deepcopy(specification.to_dict())
        self._apply_patches_strict(expanded, [patch])
        return {
            "expanded_specification": expanded,
            "patches": [patch],
        }

    def apply_llm_patch(
        self,
        specification: Specification,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        parsed: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError(f"Specification Expansion returned no valid JSON object for {parent_id}")

        patch = self._validate_llm_patch(specification, nodes, parent_id, parsed)
        expanded = deepcopy(specification.to_dict())
        self._apply_patches_strict(expanded, [patch])
        return {
            "expanded_specification": expanded,
            "patches": [patch],
            "llm_applied": True,
        }

    def _build_patch(
        self,
        specification: Specification,
        parent: BlockTreeNode,
        node: BlockTreeNode,
        nodes: Dict[str, BlockTreeNode],
        debug_data: Dict[str, Any],
        context: str,
    ) -> Dict[str, Any]:
        parent_step_id = self._step_id_for_node(specification, parent)
        step_id = self._next_step_id(specification)
        return {
            "operation": "append_child_step",
            "parent_step_id": parent_step_id,
            "source_node_id": node.node_id,
            "patch_step": {
                "id": step_id,
                "source_node_id": node.node_id,
                "semantic_behavior": node.description or node.summary,
                "input": self._variable_table_for_node(node, "specification_inputs"),
                "expected_output": self._expected_output_for_node(node),
                "constraints": self._constraints_for_node(node),
                "children": [],
            },
            "evidence": {
                "parent": node.parent,
                "siblings": [nodes[sibling].node_id for sibling in nodes.get(node.parent or "", node).children]
                if node.parent in nodes
                else [],
                "debugging_context": context,
            },
        }

    def _step_id_for_node(self, specification: Specification, node: BlockTreeNode) -> str:
        if node.node_id == specification.scope_node_id and specification.steps:
            return specification.steps[0]["id"]
        found = self._find_step_for_node(specification.steps, node.node_id)
        if found:
            return found["id"]
        return specification.steps[-1]["id"] if specification.steps else specification.id

    def _find_step_for_node(self, steps: List[Dict[str, Any]], node_id: str) -> Dict[str, Any] | None:
        for step in steps:
            if step.get("source_node_id") == node_id:
                return step
            found = self._find_step_for_node(step.get("children", []), node_id)
            if found:
                return found
        return None

    def _next_step_id(self, specification: Specification, reserved_ids: Set[str] | None = None) -> str:
        reserved_ids = reserved_ids or set()
        max_index = 0
        for step_id in self._all_step_ids(specification.steps):
            match = re.fullmatch(rf"{re.escape(specification.id)}\.s(\d+)", step_id)
            if match:
                max_index = max(max_index, int(match.group(1)))
        index = max_index + 1
        while f"{specification.id}.s{index}" in reserved_ids:
            index += 1
        return f"{specification.id}.s{index}"

    def _all_step_ids(self, steps: List[Dict[str, Any]]) -> List[str]:
        ids = []
        for step in steps:
            step_id = step.get("id")
            if isinstance(step_id, str):
                ids.append(step_id)
            ids.extend(self._all_step_ids(step.get("children", [])))
        return ids

    def _expected_output_for_node(self, node: BlockTreeNode) -> Dict[str, Any]:
        return self._variable_table_for_node(node, "consistency_outputs")

    def _variable_table_for_node(self, node: BlockTreeNode, key: str) -> Dict[str, Any]:
        io_data = node.io if isinstance(node.io, dict) else {}
        prompt_io = io_data.get("prompt_io") if isinstance(io_data.get("prompt_io"), dict) else {}
        variables = prompt_io.get(key, []) if isinstance(prompt_io, dict) else []
        return {"variables": self._compact_variable_rows(variables)}

    def _compact_variable_rows(self, variables: Any) -> List[List[str]]:
        if not isinstance(variables, list):
            return []
        rows: List[List[str]] = []
        for item in variables:
            if isinstance(item, dict):
                row = [str(item.get("type", "")), str(item.get("name", ""))]
            elif isinstance(item, list):
                row = [str(part) for part in item[:2]]
            else:
                continue
            while len(row) < 2:
                row.append("")
            rows.append(row[:2])
        return rows

    def _constraints_for_node(self, node: BlockTreeNode) -> List[str]:
        return [
            "The operation should preserve the parent Specification constraints.",
            "If local implementation behavior conflicts with the parent Specification, prefer the intended semantic behavior.",
        ]

    def _apply_patches_strict(self, specification_dict: Dict[str, Any], patches: List[Dict[str, Any]]) -> None:
        steps_by_id = {}
        self._index_steps(specification_dict.get("steps", []), steps_by_id)
        for patch in patches:
            target = steps_by_id.get(patch["parent_step_id"])
            if target is None:
                raise ValueError(f"parent_step_id does not exist: {patch['parent_step_id']}")
            target.setdefault("children", []).append(patch["patch_step"])

    def _index_steps(self, steps: List[Dict[str, Any]], index: Dict[str, Dict[str, Any]]) -> None:
        for step in steps:
            index[step["id"]] = step
            self._index_steps(step.get("children", []), index)

    def _validate_llm_patch(
        self,
        specification: Specification,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        patch: Dict[str, Any],
        reserved_ids: Set[str] | None = None,
    ) -> Dict[str, Any]:
        reserved_ids = reserved_ids if reserved_ids is not None else set()
        operation = patch.get("operation")
        if operation != "append_child_step":
            raise ValueError(f"Unsupported Specification Expansion operation: {operation!r}")

        steps_by_id: Dict[str, Dict[str, Any]] = {}
        self._index_steps(specification.steps, steps_by_id)
        parent_step_id = self._required_text(patch, "parent_step_id")
        if parent_step_id not in steps_by_id:
            raise ValueError(f"parent_step_id does not exist: {parent_step_id}")
        expected_parent_step_id = self._step_id_for_node(specification, nodes[parent_id])
        if parent_step_id != expected_parent_step_id:
            raise ValueError(
                f"parent_step_id {parent_step_id!r} does not match current expansion parent "
                f"{expected_parent_step_id!r}"
            )

        source_node_id = self._required_text(patch, "source_node_id")
        if source_node_id not in nodes:
            raise ValueError(f"source_node_id does not exist in block tree: {source_node_id}")
        if nodes[source_node_id].parent != parent_id and source_node_id != parent_id:
            raise ValueError(f"source_node_id {source_node_id} is not under expansion parent {parent_id}")

        patch_step = patch.get("patch_step")
        if not isinstance(patch_step, dict):
            raise ValueError("patch_step must be an object")
        normalized_step = self._validate_patch_step(
            patch_step,
            specification.id,
            steps_by_id,
            reserved_ids,
            source_node_id,
        )

        normalized = {
            "operation": operation,
            "parent_step_id": parent_step_id,
            "source_node_id": source_node_id,
            "patch_step": normalized_step,
        }
        if isinstance(patch.get("evidence"), dict):
            normalized["evidence"] = patch["evidence"]
        return normalized

    def _validate_patch_step(
        self,
        step: Dict[str, Any],
        spec_id: str,
        existing_steps: Dict[str, Dict[str, Any]],
        reserved_ids: Set[str],
        source_node_id: str,
    ) -> Dict[str, Any]:
        step_id = self._required_text(step, "id")
        if not re.fullmatch(rf"{re.escape(spec_id)}\.s\d+", step_id):
            raise ValueError(f"patch_step id {step_id!r} must use global short form {spec_id}.s<N>.")
        if step_id in existing_steps or step_id in reserved_ids:
            raise ValueError(f"Duplicate patch_step id: {step_id}")
        reserved_ids.add(step_id)
        semantic_behavior = self._required_text(step, "semantic_behavior")
        input_data = self._validate_variable_table(step.get("input", {}), "patch_step.input")
        expected_output = self._validate_variable_table(step.get("expected_output", {}), "patch_step.expected_output")
        constraints = step.get("constraints", [])
        if not isinstance(constraints, list) or any(not isinstance(item, str) for item in constraints):
            raise ValueError("patch_step.constraints must be a list of strings")
        children = step.get("children", [])
        if not isinstance(children, list):
            raise ValueError("patch_step.children must be a list")
        return {
            "id": step_id,
            "source_node_id": source_node_id,
            "semantic_behavior": semantic_behavior,
            "input": input_data,
            "expected_output": expected_output,
            "constraints": constraints,
            "children": children,
        }

    def _validate_variable_table(self, value: Any, label: str) -> Dict[str, Any]:
        if value is None:
            return {"variables": []}
        if not isinstance(value, dict):
            raise ValueError(f"{label} must be an object")
        variables = value.get("variables", [])
        if variables is None:
            variables = []
        if not isinstance(variables, list):
            raise ValueError(f"{label}.variables must be a list")
        return {"variables": self._compact_variable_rows(variables)}

    def _required_text(self, data: Dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()
