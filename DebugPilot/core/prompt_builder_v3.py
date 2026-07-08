from __future__ import annotations

import re
from typing import Any, Dict, List

from .models import BlockTreeNode, Specification
from .prompt_builder import PromptBuilder


class PromptBuilderV3(PromptBuilder):
    def __init__(self, root: Any, top_records: int = 5) -> None:
        super().__init__(root)
        self.top_records = top_records

    def selection_payload(
        self,
        specification: Specification,
        current_node: BlockTreeNode,
        selection_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        payload = super().selection_payload(
            specification,
            current_node,
            selection_result,
            debugging_context,
            debug_data=debug_data,
            nodes=nodes,
        )
        self._attach_child_success(payload, debug_data, nodes)
        return payload

    def partition_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        partition_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        payload = super().partition_payload(
            specification,
            node,
            partition_result,
            debugging_context,
            debug_data=debug_data,
            nodes=nodes,
        )
        self._attach_child_success(payload, debug_data, nodes)
        return payload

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
        payload = super().specification_child_expansion_payload(
            specification,
            parent,
            child,
            child_result,
            debugging_context,
            debug_data=debug_data,
            nodes=nodes,
        )
        payload["relevant_api_success"] = self._relevant_api_success(debug_data, child)
        return payload

    def oracle_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        oracle_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        payload = super().oracle_payload(
            specification,
            node,
            oracle_result,
            debugging_context,
            debug_data=debug_data,
            nodes=nodes,
        )
        payload["relevant_api_success"] = self._relevant_api_success(debug_data, node)
        return payload

    def consistency_payload(
        self,
        specification: Specification,
        node: BlockTreeNode,
        consistency_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
    ) -> Dict[str, Any]:
        payload = super().consistency_payload(
            specification,
            node,
            consistency_result,
            debugging_context,
            debug_data=debug_data,
            nodes=nodes,
        )
        payload["relevant_api_success"] = self._relevant_api_success(debug_data, node)
        return payload

    def final_payload(
        self,
        specification_dict: Dict[str, Any],
        final_node: BlockTreeNode,
        debugging_context: List[Dict[str, Any]],
        stop_reason: str,
        debug_data: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        payload = super().final_payload(
            specification_dict,
            final_node,
            debugging_context,
            stop_reason,
            debug_data=debug_data,
        )
        payload["relevant_api_success"] = self._relevant_api_success(debug_data, final_node)
        return payload

    def _relevant_api_success(
        self,
        debug_data: Dict[str, Any] | None,
        node: BlockTreeNode,
    ) -> Dict[str, Any]:
        if not debug_data or node.type != "method":
            return self._empty_success(node)
        records = debug_data.get("relevant_api_success", [])
        lookup_method = normalize_method_name(node.method_name)
        if isinstance(records, dict):
            by_method = records.get("by_method", {})
            method_record = by_method.get(lookup_method) if isinstance(by_method, dict) else None
            if isinstance(method_record, dict):
                return self._compact_method_record(node.method_name, method_record)
            return self._empty_success(node)

        if isinstance(records, list):
            observations = []
            for record in records:
                if not isinstance(record, dict):
                    continue
                record_method = normalize_method_name(str(record.get("method_name", "")))
                if record_method == lookup_method:
                    observations.append(record)
            return {
                "method_name": node.method_name,
                "success_call_count": len(observations),
                "records": observations[: self.top_records],
            } if observations else self._empty_success(node)
        return self._empty_success(node)

    def _compact_method_record(
        self,
        node_method_name: str,
        method_record: Dict[str, Any],
    ) -> Dict[str, Any]:
        observations = method_record.get("records", [])
        if not isinstance(observations, list):
            observations = []
        compact_records = []
        for observation in observations[: self.top_records]:
            if not isinstance(observation, dict):
                continue
            compact_records.append(
                {
                    "test_unit": observation.get("test_unit", ""),
                    "call_index": observation.get("call_index"),
                    "thread_id": observation.get("thread_id"),
                    "inputs": observation.get("inputs", []),
                    "outputs": observation.get("outputs", []),
                    "exception": observation.get("exception", False),
                }
            )
        return {
            "method_name": node_method_name,
            "success_call_count": int(method_record.get("success_call_count") or len(observations)),
            "records": compact_records,
        } if compact_records else {"method_name": node_method_name, "success_call_count": 0}

    def _empty_success(self, node: BlockTreeNode) -> Dict[str, Any]:
        return {
            "method_name": node.method_name,
            "success_call_count": 0,
        }

    def _attach_child_success(
        self,
        payload: Dict[str, Any],
        debug_data: Dict[str, Any] | None,
        nodes: Dict[str, BlockTreeNode] | None,
    ) -> None:
        if not nodes:
            return
        tree_relation = payload.get("tree_relation")
        if not isinstance(tree_relation, dict):
            return
        children = tree_relation.get("children")
        if not isinstance(children, list):
            return
        for child in children:
            if not isinstance(child, dict):
                continue
            node_id = child.get("node_id")
            node = nodes.get(node_id) if isinstance(node_id, str) else None
            if node is None or node.type != "method":
                continue
            child["relevant_api_success"] = self._relevant_api_success(debug_data, node)


def normalize_method_name(method_name: str) -> str:
    value = method_name.strip()
    value = re.sub(r"#\d+$", "", value)
    if value.startswith("L") and ";#" in value:
        owner, rest = value[1:].split(";#", 1)
        owner = owner.replace("/", ".")
        method = rest.split("(", 1)[0]
        return f"{owner}.{method}"
    return value.replace("/", ".")
