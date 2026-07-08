from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .models import BlockTreeNode


class BlockTreeBuilder:
    def build_method_tree(self, debug_data: Dict[str, Any]) -> Tuple[Dict[str, BlockTreeNode], str]:
        call_info = debug_data["call_info"]
        code_info = debug_data["code_info"]
        root_call_id = debug_data["start_info"]["test_trace"]

        nodes: Dict[str, BlockTreeNode] = {}
        call_to_node = {}

        child_order = self._child_order(call_info)

        for call_id, call in enumerate(call_info):
            method_name = call["method_name"]
            code_meta = code_info.get(method_name, {})
            has_code_info = bool(code_meta)
            node_id = f"method_{call_id}"
            call_to_node[call_id] = node_id
            sibling_index = child_order.get(call_id, 0)
            nodes[node_id] = BlockTreeNode(
                node_id=node_id,
                type="method",
                method_name=method_name,
                call_id=call_id,
                parent=None,
                children=[],
                sibling_index=sibling_index,
                title=f"method {method_name}",
                description=self._call_description(call, method_name, sibling_index),
                code_range={
                    "start_line": code_meta.get("start_line", -1),
                    "end_line": code_meta.get("end_line", -1),
                },
                trace_range={
                    "start": call.get("start", -1),
                    "end": call.get("end", -1),
                },
                summary=f"Method invocation: {method_name}",
                metadata={
                    "has_code_info": has_code_info,
                    "missing_code_info": not has_code_info,
                },
            )

        for call_id, call in enumerate(call_info):
            parent_id = call_to_node[call_id]
            for child_call_id in call.get("call_list", []):
                child_id = call_to_node.get(child_call_id)
                if child_id is None:
                    continue
                nodes[child_id].parent = parent_id
                nodes[parent_id].children.append(child_id)

        root_id = call_to_node[root_call_id]
        self._validate_node_locations(nodes)
        return nodes, root_id

    def _child_order(self, call_info: List[Dict[str, Any]]) -> Dict[int, int]:
        order = {0: 0}
        for call in call_info:
            for index, child_call_id in enumerate(call.get("call_list", [])):
                order[child_call_id] = index
        return order

    def _call_description(self, call: Dict[str, Any], method_name: str, sibling_index: int) -> str:
        return f"call {method_name}:{call.get('line', -1)} invocation {sibling_index}"

    def _validate_node_locations(self, nodes: Dict[str, BlockTreeNode]) -> None:
        missing = [
            node_id
            for node_id, node in nodes.items()
            if (
                not node.method_name
                or node.trace_range.get("start", -1) == -1
                or node.trace_range.get("end", -1) == -1
            )
        ]
        if missing:
            sample = ", ".join(missing[:5])
            raise ValueError(f"Block tree nodes missing method/code/trace location data: {sample}")


def serialize_tree(nodes: Dict[str, BlockTreeNode], root_id: str) -> Dict[str, Any]:
    return {
        "root_id": root_id,
        "nodes": {node_id: node.to_dict() for node_id, node in nodes.items()},
    }


def preorder(nodes: Dict[str, BlockTreeNode], root_id: str) -> List[str]:
    order: List[str] = []

    def visit(node_id: str) -> None:
        order.append(node_id)
        for child_id in nodes[node_id].children:
            visit(child_id)

    visit(root_id)
    return order
