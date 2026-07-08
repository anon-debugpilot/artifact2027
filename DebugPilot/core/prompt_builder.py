from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from .models import BlockTreeNode, Specification


class PromptBuilder:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.prompt_dir = root / "prompt"

    def build(
        self,
        prompt_name: str,
        payload: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self._prompt_text(prompt_name)},
            {
                "role": "user",
                "content": json.dumps(payload, indent=2, ensure_ascii=False),
            },
        ]

    def selection_payload(
        self,
        specification: Specification,
        current_node: BlockTreeNode,
        selection_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification(specification, current_node),
            "current_node": self._selection_node_context(debug_data, current_node),
            "tree_relation": self._selection_tree_relation(selection_result, nodes, current_node),
            "debugging_context": debugging_context,
            "selection_policy": self._selection_policy_text(selection_result),
        }

    def partition_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        partition_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification(specification, node),
            "current_node": self._compact_code_node_context(debug_data, node),
            "tree_relation": self._partition_tree_relation(nodes, node),
            "debugging_context": debugging_context,
            "deterministic_partition_result": partition_result,
        }

    def specification_child_expansion_payload(
        self,
        specification: Specification,
        parent: BlockTreeNode,
        child: BlockTreeNode,
        child_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification(specification, parent),
            "child_node": self._spec_expansion_child_context(debug_data, child),
            "spec_expansion_position": self._spec_expansion_position(specification, parent, [child_result]),
            "relevant_api_success": self._spec_expansion_api_success(debug_data, parent),
            "deterministic_patch": self._patches_without_evidence(child_result.get("patches", [])),
            "debugging_context": debugging_context,
        }

    def oracle_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        oracle_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification(specification, node),
            "current_node": self._oracle_node_context(debug_data, node),
            "debugging_context": debugging_context,
            "deterministic_oracle": oracle_result.get("oracle", {}),
        }

    def consistency_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        consistency_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification(specification, node),
            "current_node": self._consistency_node_context(debug_data, node),
            "oracle": consistency_result.get("oracle", {}),
            "debugging_context": debugging_context,
        }

    def final_payload(
        self,
        specification_dict: Dict[str, Any],
        final_node: BlockTreeNode,
        debugging_context: List[Dict[str, Any]],
        stop_reason: str,
        debug_data: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            "marked_specification": self._marked_specification_dict(
                specification_dict,
                final_node,
                path_step_limit=2,
            ),
            "deterministic_final_node": self._final_node_context(debug_data, final_node),
            "debugging_context": debugging_context,
            "stop_reason": stop_reason,
        }

    def _marked_specification(
        self,
        specification: Specification,
        current_node: BlockTreeNode,
        path_step_limit: int | None = None,
    ) -> Dict[str, Any]:
        return self._marked_specification_dict(
            specification.to_dict(),
            current_node,
            path_step_limit=path_step_limit,
        )

    def _marked_specification_dict(
        self,
        specification_dict: Dict[str, Any],
        current_node: BlockTreeNode,
        path_step_limit: int | None = None,
    ) -> Dict[str, Any]:
        marked_step_id = self._step_id_for_node_dict(specification_dict, current_node)
        step_path = self._step_path_for_id(specification_dict.get("steps", []), marked_step_id)
        selected_steps = step_path[-1:] if step_path else []
        if not selected_steps:
            fallback = self._find_step_for_node(specification_dict.get("steps", []), current_node.node_id)
            selected_steps = [fallback] if fallback else []
        if path_step_limit is not None and path_step_limit > 0:
            selected_steps = step_path[-path_step_limit:] if step_path else selected_steps[-path_step_limit:]
        return {
            "id": specification_dict.get("id", ""),
            "scope_node_id": specification_dict.get("scope_node_id", ""),
            "parent_id": specification_dict.get("parent_id"),
            "insert_position": specification_dict.get("insert_position"),
            "requirements": specification_dict.get("requirements", []),
            "constraints": specification_dict.get("constraints", []),
            "known_inputs": specification_dict.get("known_inputs", {}),
            "expected_outputs": specification_dict.get("expected_outputs", {}),
            "validated_expectations": specification_dict.get("validated_expectations", []),
            "marked_current_step_id": marked_step_id,
            "step_scope": "current_patch_steps_only",
            "existing_step_ids": self._all_step_ids(specification_dict.get("steps", [])),
            "steps": self._step_list_view(selected_steps),
        }

    def _spec_expansion_position(
        self,
        specification: Specification,
        parent: BlockTreeNode,
        child_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        current_parent_step_id = self._step_id_for_node(specification, parent)
        suggestions = []
        for item in child_results:
            patches = item.get("patches", [])
            if not patches:
                continue
            patch = patches[0]
            patch_step = patch.get("patch_step", {})
            suggestions.append(
                {
                    "source_node_id": patch.get("source_node_id"),
                    "parent_step_id": patch.get("parent_step_id"),
                    "suggested_new_step_id": patch_step.get("id"),
                }
            )
        return {
            "current_parent_step_id": current_parent_step_id,
            "id_policy": "Use global short Specification ids of the form S0.s<N>. Do not encode block node ids or paths.",
            "suggested_child_step_ids": suggestions,
        }

    def _step_id_for_node(self, specification: Specification, node: BlockTreeNode) -> str:
        return self._step_id_for_node_dict(specification.to_dict(), node)

    def _step_id_for_node_dict(self, specification_dict: Dict[str, Any], node: BlockTreeNode) -> str:
        steps = specification_dict.get("steps", [])
        if node.node_id == specification_dict.get("scope_node_id") and steps:
            return steps[0]["id"]
        found = self._find_step_for_node(steps, node.node_id)
        if found:
            return found["id"]
        return steps[-1]["id"] if steps else specification_dict.get("id", "")

    def _find_step_for_node(self, steps: List[Dict[str, Any]], node_id: str) -> Dict[str, Any] | None:
        for step in steps:
            if step.get("source_node_id") == node_id:
                return step
            found = self._find_step_for_node(step.get("children", []), node_id)
            if found:
                return found
        return None

    def _step_path_for_id(self, steps: Any, step_id: str) -> List[Dict[str, Any]]:
        if not isinstance(steps, list) or not step_id:
            return []
        for step in steps:
            if not isinstance(step, dict):
                continue
            if step.get("id") == step_id:
                return [step]
            child_path = self._step_path_for_id(step.get("children", []), step_id)
            if child_path:
                return [step, *child_path]
        return []

    def _step_list_view(self, steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self._step_without_children(step) for step in steps if isinstance(step, dict)]

    def _step_without_children(self, step: Dict[str, Any]) -> Dict[str, Any]:
        data = deepcopy(step)
        data["children"] = []
        return data

    def _all_step_ids(self, steps: Any) -> List[str]:
        if not isinstance(steps, list):
            return []
        ids = []
        for step in steps:
            if not isinstance(step, dict):
                continue
            step_id = step.get("id")
            if isinstance(step_id, str) and step_id:
                ids.append(step_id)
            ids.extend(self._all_step_ids(step.get("children", [])))
        return ids

    def _node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        data = node.to_dict()
        data["io"] = self._prompt_io(node)
        data["code_context"] = self._code_context(debug_data, node)
        return data

    def _selection_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        return self._compact_code_node_context(debug_data, node)

    def _compact_code_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        code_context = self._code_context(debug_data, node)
        return {
            "node_id": node.node_id,
            "title": node.title,
            "description": node.description,
            "code_context": {
                "method_name": code_context.get("method_name", node.method_name),
                "node_code": code_context.get("node_code", ""),
            },
        }

    def _consistency_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        return self._compact_io_code_node_context(debug_data, node)

    def _oracle_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        return self._compact_io_code_node_context(debug_data, node)

    def _spec_expansion_child_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        code_context = self._code_context(debug_data, node)
        prompt_io = self._prompt_io(node)
        return {
            "node_id": node.node_id,
            "title": node.title,
            "description": node.description,
            "io": {
                "specification_inputs": prompt_io.get("specification_inputs", []),
            },
            "code_context": {
                "method_name": code_context.get("method_name", node.method_name),
                "node_code": code_context.get("node_code", ""),
            },
        }

    def _compact_io_code_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        code_context = self._code_context(debug_data, node)
        prompt_io = self._prompt_io(node)
        return {
            "node_id": node.node_id,
            "title": node.title,
            "description": node.description,
            "io": {
                "oracle_inputs": prompt_io.get("oracle_inputs", []),
                "consistency_outputs": prompt_io.get("consistency_outputs", []),
            },
            "code_context": {
                "method_name": code_context.get("method_name", node.method_name),
                "node_code": code_context.get("node_code", ""),
            },
        }

    def _final_node_context(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        code_context = self._code_context(debug_data, node)
        return {
            "node_id": node.node_id,
            "title": node.title,
            "description": node.description,
            "code_context": {
                "method_code": code_context.get("method_code", ""),
            },
        }

    def _prompt_io(self, node: BlockTreeNode) -> Dict[str, Any]:
        io_data = node.io if isinstance(node.io, dict) else {}
        prompt_io = io_data.get("prompt_io")
        if isinstance(prompt_io, dict):
            return prompt_io
        execution_range = io_data.get("execution_range", {})
        if isinstance(execution_range, dict):
            compact_range = [
                execution_range.get("start", -1),
                execution_range.get("end", -1),
            ]
        else:
            compact_range = [-1, -1]
        return {
            "execution_range": compact_range,
            "format": {
                "specification_inputs": "[type,name]",
                "oracle_inputs": "[type,name,value]",
                "consistency_outputs": "[type,name,value]",
            },
            "specification_inputs": self._compact_io_section(
                io_data.get("specification_inputs", {}),
                include_values=False,
            ),
            "oracle_inputs": self._compact_io_section(
                io_data.get("oracle_inputs", {}),
                include_values=True,
            ),
            "consistency_outputs": self._compact_io_section(
                io_data.get("consistency_outputs", {}),
                include_values=True,
            ),
        }

    def _compact_io_section(self, section: Any, include_values: bool) -> List[List[str]]:
        if not isinstance(section, dict):
            return []
        variables = section.get("variables", [])
        if not isinstance(variables, list):
            return []
        compact = []
        for var in variables:
            if not isinstance(var, dict):
                continue
            compact.append(self._compact_var(var, include_values))
            for child in var.get("children", []):
                if isinstance(child, dict):
                    compact.append(self._compact_var(child, include_values))
        return compact

    def _compact_var(self, var: Dict[str, Any], include_values: bool) -> List[str]:
        compact = [
            str(var.get("type", "")),
            str(var.get("name", "")),
        ]
        if include_values:
            compact.append(str(var.get("value", "")))
        return compact

    def _prompt_nodes(self, nodes: Any) -> List[Dict[str, Any]]:
        if not isinstance(nodes, list):
            return []
        compact_nodes = []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            compact = dict(node)
            io_data = compact.get("io", {})
            if isinstance(io_data, dict):
                compact["io"] = self._prompt_io_from_dict(io_data)
            compact_nodes.append(compact)
        return compact_nodes

    def _prompt_io_from_dict(self, io_data: Dict[str, Any]) -> Dict[str, Any]:
        prompt_io = io_data.get("prompt_io")
        if isinstance(prompt_io, dict):
            return prompt_io
        return {
            "execution_range": self._compact_execution_range(io_data.get("execution_range", {})),
            "format": {
                "specification_inputs": "[type,name]",
                "oracle_inputs": "[type,name,value]",
                "consistency_outputs": "[type,name,value]",
            },
            "specification_inputs": self._compact_io_section(
                io_data.get("specification_inputs", {}),
                include_values=False,
            ),
            "oracle_inputs": self._compact_io_section(
                io_data.get("oracle_inputs", {}),
                include_values=True,
            ),
            "consistency_outputs": self._compact_io_section(
                io_data.get("consistency_outputs", {}),
                include_values=True,
            ),
        }

    def _compact_execution_range(self, execution_range: Any) -> List[Any]:
        if not isinstance(execution_range, dict):
            return [-1, -1]
        return [
            execution_range.get("start", -1),
            execution_range.get("end", -1),
        ]

    def _selection_tree_relation(
        self,
        selection_result: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode] | None,
        current_node: BlockTreeNode,
    ) -> Dict[str, Any]:
        if nodes and current_node.node_id in nodes:
            children = [
                self._selection_child_summary(nodes[child_id])
                for child_id in current_node.children
                if child_id in nodes and nodes[child_id].flag == 0
            ]
            root_cause_option = self._root_cause_selection_option(nodes, current_node)
            if root_cause_option:
                children.append(root_cause_option)
            return {"children": children}
        relation = selection_result.get("tree_relation", {})
        raw_children = relation.get("children", []) if isinstance(relation, dict) else []
        children = []
        if isinstance(raw_children, list):
            for child in raw_children:
                if not isinstance(child, dict):
                    continue
                flag = child.get("flag")
                if flag not in (None, 0):
                    continue
                children.append(
                    {
                        "node_id": child.get("node_id", ""),
                        "title": child.get("title", ""),
                        "description": child.get("description", ""),
                    }
                )
        return {"children": children}

    def _selection_child_summary(self, node: BlockTreeNode) -> Dict[str, Any]:
        return {
            "node_id": node.node_id,
            "type": node.type,
            "title": node.title,
            "description": node.description,
        }

    def _root_cause_selection_option(
        self,
        nodes: Dict[str, BlockTreeNode],
        current_node: BlockTreeNode,
    ) -> Dict[str, Any] | None:
        method_call_children = [
            child_id
            for child_id in current_node.children
            if child_id in nodes and nodes[child_id].type == "method"
        ]
        if current_node.children and not method_call_children:
            return None
        return {
            "node_id": "__root_cause__",
            "type": "root_cause_option",
            "title": "Root Cause",
            "description": (
                "Stop at the current node only when its own code has a clear inconsistency "
                "that explains the failure and can be fixed locally."
            ),
        }

    def _partition_tree_relation(
        self,
        nodes: Dict[str, BlockTreeNode] | None,
        current_node: BlockTreeNode,
    ) -> Dict[str, Any]:
        if not nodes or current_node.node_id not in nodes:
            return {"children": []}
        return {
            "children": [
                self._selection_child_summary(nodes[child_id])
                for child_id in current_node.children
                if child_id in nodes
            ]
        }

    def _selection_policy_text(self, selection_result: Dict[str, Any]) -> str:
        reason = selection_result.get("reason", "")
        base = (
            "Select exactly one option from tree_relation.children. Normal child options are "
            "unvisited candidates only; do not reselect children already judged in previous rounds. "
            "The special __root_cause__ option, when present, stops at the current node."
        )
        if isinstance(reason, str) and reason.strip():
            return f"{base} Deterministic baseline: {reason.strip()}"
        return base

    def _patches_without_evidence(self, patches: Any) -> List[Dict[str, Any]]:
        if not isinstance(patches, list):
            return []
        stripped = []
        for patch in patches:
            if not isinstance(patch, dict):
                continue
            compact = deepcopy(patch)
            compact.pop("evidence", None)
            stripped.append(compact)
        return stripped

    def _code_context(self, debug_data: Dict[str, Any] | None, node: BlockTreeNode) -> Dict[str, Any]:
        if not debug_data:
            return {"method_code": "", "node_code": "", "source": "debug_data_unavailable"}
        code_info = debug_data.get("code_info", {})
        method_record = code_info.get(node.method_name, {}) if isinstance(code_info, dict) else {}
        method_code = method_record.get("whole", "") if isinstance(method_record, dict) else ""
        return {
            "method_name": node.method_name,
            "src_path": method_record.get("src_path", "") if isinstance(method_record, dict) else "",
            "method_range": {
                "start_line": method_record.get("start_line", -1) if isinstance(method_record, dict) else -1,
                "end_line": method_record.get("end_line", -1) if isinstance(method_record, dict) else -1,
            },
            "method_code": method_code,
            "node_range": node.code_range,
            "node_code": self._slice_numbered_code(method_code, node.code_range),
        }

    def _slice_numbered_code(self, method_code: str, code_range: Dict[str, int]) -> str:
        start = code_range.get("start_line", -1)
        end = code_range.get("end_line", -1)
        if start == -1 or end == -1 or not method_code:
            return ""
        selected = []
        for line in method_code.splitlines():
            stripped = line.lstrip()
            digits = []
            for char in stripped:
                if not char.isdigit():
                    break
                digits.append(char)
            if not digits:
                continue
            line_no = int("".join(digits))
            if start <= line_no <= end:
                selected.append(line)
        return "\n".join(selected) if selected else method_code

    def _executed_code_lines(self, debug_data: Dict[str, Any] | None, node: BlockTreeNode) -> List[Dict[str, Any]]:
        if not debug_data:
            return []
        start = node.trace_range.get("start", -1)
        end = node.trace_range.get("end", -1)
        original = debug_data.get("original", [])
        if start == -1 or end == -1 or not isinstance(original, list):
            return []

        by_line: Dict[int, List[int]] = {}
        for trace_id in range(start, end + 1):
            index = trace_id - 1
            if index < 0 or index >= len(original):
                continue
            trace = original[index]
            if not isinstance(trace, dict):
                continue
            if trace.get("method") != node.method_name:
                continue
            line = trace.get("line")
            if isinstance(line, bool):
                continue
            try:
                line_no = int(line)
            except (TypeError, ValueError):
                continue
            if line_no < node.code_range.get("start_line", -1) or line_no > node.code_range.get("end_line", -1):
                continue
            by_line.setdefault(line_no, []).append(trace_id)

        return [
            {
                "line": line_no,
                "trace_ids": trace_ids,
                "trace_range": {"start": min(trace_ids), "end": max(trace_ids)},
            }
            for line_no, trace_ids in sorted(by_line.items())
        ]

    def _tree_relation(
        self,
        nodes: Dict[str, BlockTreeNode] | None,
        node_id: str,
    ) -> Dict[str, Any]:
        if not nodes or node_id not in nodes:
            return {}
        node = nodes[node_id]
        parent = nodes.get(node.parent or "")
        return {
            "current": self._node_summary(node),
            "parent": self._node_summary(parent) if parent else None,
            "children": [self._node_summary(nodes[child_id]) for child_id in node.children if child_id in nodes],
            "siblings": [
                self._node_summary(nodes[sibling_id])
                for sibling_id in parent.children
                if sibling_id in nodes and sibling_id != node_id
            ]
            if parent
            else [],
        }

    def _node_summary(self, node: BlockTreeNode | None) -> Dict[str, Any]:
        if node is None:
            return {}
        return {
            "node_id": node.node_id,
            "type": node.type,
            "method_name": node.method_name,
            "sibling_index": node.sibling_index,
            "title": node.title,
            "description": node.description,
            "flag": node.flag,
            "code_range": node.code_range,
            "trace_range": node.trace_range,
        }

    def _spec_expansion_api_success(
        self,
        debug_data: Dict[str, Any] | None,
        selected_node: BlockTreeNode,
    ) -> List[Dict[str, Any]]:
        if not debug_data or selected_node.type != "method":
            return []
        records = debug_data.get("relevant_api_success", [])
        if not isinstance(records, list):
            return []
        result = []
        for record in records:
            if not isinstance(record, dict):
                continue
            if record.get("method_name") == selected_node.method_name:
                result.append(record)
            if len(result) >= 3:
                break
        return result

    def _prompt_text(self, prompt_name: str) -> str:
        path = self.prompt_dir / prompt_name
        return path.read_text(encoding="utf-8")
