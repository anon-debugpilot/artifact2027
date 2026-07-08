from __future__ import annotations

import re
from typing import Any, Dict, List

from .models import BlockTreeNode, Specification


class Selector:
    ROOT_CAUSE_OPTION_ID = "__root_cause__"
    ROOT_CAUSE_ALIASES = {ROOT_CAUSE_OPTION_ID, "root_cause", "Root Cause", "ROOT_CAUSE"}

    def select_child(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        parent = nodes[parent_id]
        candidates = [nodes[child_id] for child_id in parent.children]
        eligible = [node for node in candidates if node.flag == 0]
        root_cause_option = self._root_cause_option(nodes, parent_id)

        selected = self._select_by_failure_line(debug_data, parent, eligible)
        reason = "Matched the failing test stack line to a child call site."
        if selected is None:
            selected = self._select_by_failure_text(debug_data, eligible)
            reason = "Matched a child method name in the failure text."
        if selected is None and eligible:
            selected = sorted(eligible, key=lambda node: node.sibling_index)[0]
            reason = "Selected the first unvisited eligible child."
        if selected is None:
            selected_node_id = self.ROOT_CAUSE_OPTION_ID if root_cause_option["enabled"] else parent.node_id
            reason = (
                "No unvisited eligible child exists; select Root Cause."
                if root_cause_option["enabled"]
                else "No unvisited eligible child exists; keep the current node."
            )
        else:
            selected_node_id = selected.node_id

        return {
            "phase": "Selection",
            "parent_node_id": parent_id,
            "selected_node_id": selected_node_id,
            "selection_type": "root_cause" if selected_node_id == self.ROOT_CAUSE_OPTION_ID else "child",
            "reason": reason,
            "policy": {
                "eligible_flags": [0],
                "priority": "unvisited children only; do not revisit prior child judgments",
                "forbidden_flags": [1, 2, 3],
                "root_cause_option": root_cause_option,
            },
            "tree_relation": self._tree_relation(nodes, parent_id),
            "debugging_context": self._context_snapshot(debugging_context),
        }

    def apply_llm_selection(
        self,
        selection_result: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        parsed: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError(f"Selection LLM returned no valid JSON for {parent_id}")
        selected_node_id = parsed.get("selected_node_id")
        if not isinstance(selected_node_id, str) or not selected_node_id.strip():
            raise ValueError("Selection selected_node_id must be a non-empty string")
        selected_node_id = selected_node_id.strip()
        parent = nodes[parent_id]

        if selected_node_id in self.ROOT_CAUSE_ALIASES or selected_node_id == parent_id:
            root_cause_option = selection_result.get("policy", {}).get("root_cause_option", {})
            if not isinstance(root_cause_option, dict) or not root_cause_option.get("enabled"):
                raise ValueError("Selection chose Root Cause, but the root-cause option is not enabled")
            updated = dict(selection_result)
            updated["selected_node_id"] = parent_id
            updated["selection_type"] = "root_cause"
            updated["root_cause_option_id"] = self.ROOT_CAUSE_OPTION_ID
            updated["reason"] = self._optional_text(parsed, "reason", selection_result.get("reason", ""))
            updated["analysis"] = self._optional_text(parsed, "analysis", "")
            updated["llm_applied"] = True
            updated["llm_validation"] = {
                "valid": True,
                "parent_node_id": parent_id,
                "selection_type": "root_cause",
                "eligible_children": [
                    child_id for child_id in parent.children if nodes[child_id].flag == 0
                ],
            }
            return updated

        if selected_node_id not in nodes:
            raise ValueError(f"Selection selected_node_id does not exist: {selected_node_id}")
        if selected_node_id not in parent.children:
            raise ValueError(f"Selection selected_node_id {selected_node_id} is not a child of {parent_id}")

        selected = nodes[selected_node_id]
        if selected.flag != 0:
            raise ValueError(
                f"Selection selected forbidden flag {selected.flag} for {selected_node_id}; only unvisited flag 0 is allowed"
            )

        eligible = [nodes[child_id] for child_id in parent.children if nodes[child_id].flag == 0]

        updated = dict(selection_result)
        updated["selected_node_id"] = selected_node_id
        updated["selection_type"] = "child"
        updated["reason"] = self._optional_text(parsed, "reason", selection_result.get("reason", ""))
        updated["analysis"] = self._optional_text(parsed, "analysis", "")
        updated["llm_applied"] = True
        updated["llm_validation"] = {
            "valid": True,
            "parent_node_id": parent_id,
            "selected_flag": selected.flag,
            "eligible_children": [node.node_id for node in eligible],
        }
        return updated

    def _select_by_failure_line(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        candidates: List[BlockTreeNode],
    ) -> BlockTreeNode | None:
        failure = debug_data["start_info"].get("test_failure", "")
        failing_test_line = self._extract_failure_line(failure, parent.method_name)
        if failing_test_line is None:
            return None
        for node in candidates:
            call_id = node.call_id
            call_line = self._call_line(debug_data, call_id)
            if call_line == failing_test_line:
                return node
        return None

    def _call_line(self, debug_data: Dict[str, Any], call_id: int) -> int | None:
        call_info = debug_data["call_info"]
        if isinstance(call_info, list) and 0 <= call_id < len(call_info):
            return call_info[call_id].get("line")
        if isinstance(call_info, dict):
            record = call_info.get(call_id) or call_info.get(str(call_id))
            if isinstance(record, dict):
                return record.get("line")
        return None

    def _select_by_failure_text(
        self,
        debug_data: Dict[str, Any],
        candidates: List[BlockTreeNode],
    ) -> BlockTreeNode | None:
        failure = debug_data["start_info"].get("test_failure", "")
        for node in candidates:
            if node.method_name.split("#", 1)[0] in failure:
                return node
        return None

    def _extract_failure_line(self, failure: str, test_method_name: str) -> int | None:
        class_part = test_method_name.split("#", 1)[0].rsplit(".", 1)[0]
        simple_class = class_part.rsplit(".", 1)[-1]
        pattern = rf"\bat {re.escape(class_part)}\.[^(]+\(.*{re.escape(simple_class)}\.java:(\d+)\)"
        match = re.search(pattern, failure)
        return int(match.group(1)) if match else None

    def _tree_relation(self, nodes: Dict[str, BlockTreeNode], parent_id: str) -> Dict[str, Any]:
        parent = nodes[parent_id]
        return {
            "parent": self._node_summary(parent),
            "children": [self._node_summary(nodes[child_id]) for child_id in parent.children],
            "root_cause_option": self._root_cause_option(nodes, parent_id),
            "siblings": [
                self._node_summary(nodes[sibling_id])
                for sibling_id in nodes[parent.parent].children
            ]
            if parent.parent in nodes
            else [],
        }

    def _node_summary(self, node: BlockTreeNode) -> Dict[str, Any]:
        return {
            "node_id": node.node_id,
            "sibling_index": node.sibling_index,
            "title": node.title,
            "description": node.description,
            "flag": node.flag,
            "method_name": node.method_name,
        }

    def _root_cause_option(self, nodes: Dict[str, BlockTreeNode], parent_id: str) -> Dict[str, Any]:
        parent = nodes[parent_id]
        method_call_children = [
            child_id
            for child_id in parent.children
            if nodes[child_id].type == "method"
        ]
        enabled = bool(method_call_children) or not parent.children
        return {
            "enabled": enabled,
            "node_id": self.ROOT_CAUSE_OPTION_ID,
            "title": "Root Cause",
            "description": (
                "Stop at the current node when its own code has a clear inconsistency "
                "that explains the failure and can be fixed locally."
            ),
            "method_call_children": method_call_children,
        }

    def _context_snapshot(self, debugging_context: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [dict(entry) for entry in debugging_context]

    def _optional_text(self, data: Dict[str, Any], key: str, default: str) -> str:
        value = data.get(key, default)
        if value is None:
            return default
        if not isinstance(value, str):
            raise ValueError(f"Selection {key} must be a string when provided")
        return value.strip()
