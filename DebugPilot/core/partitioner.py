from __future__ import annotations

from typing import Any, Dict, List

from .models import BlockTreeNode, Specification


class Partitioner:
    PARTITION_CASES = {
        "loop_partition",
        "call_relation_only",
        "sequential_semantic_blocks",
    }
    DEFAULT_CHILD_CALL_DEPTH = 3

    def partition_node(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        node_id: str,
        specification: Specification,
        context: str = "",
    ) -> Dict[str, Any]:
        node = nodes[node_id]
        if node.metadata.get("partitioned"):
            return {
                "decision": {
                    "case": "already_partitioned",
                    "reason": "This node has already been partitioned in a previous round.",
                },
                "context": context,
                "specification_id": specification.id,
                "created_nodes": [],
                "validation": {"valid": True, "reason": "Reused existing child nodes."},
            }

        decision = self._deterministic_decision(node)
        if decision["case"] != "sequential_semantic_blocks":
            return {
                "decision": decision,
                "created_nodes": [],
                "validation": {"valid": True, "reason": "No block tree expansion required."},
            }

        blocks = self._deterministic_blocks(debug_data, node)
        created = self._insert_block_nodes(nodes, node_id, blocks)
        node.metadata["partitioned"] = True
        validation = self._validate_child_trace_ranges(nodes, node_id, created)
        return {
            "decision": decision,
            "context": context,
            "specification_id": specification.id,
            "created_nodes": [nodes[created_id].to_dict() for created_id in created],
            "validation": validation,
        }

    def apply_llm_partition(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        node_id: str,
        parsed: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError(f"Partition LLM returned no valid JSON for {node_id}")

        node = nodes[node_id]
        if node.metadata.get("partitioned"):
            return {
                "decision": {
                    "case": "already_partitioned",
                    "reason": "This node has already been partitioned in a previous round.",
                },
                "created_nodes": [],
                "validation": {"valid": True, "reason": "Reused existing child nodes."},
                "llm_applied": False,
            }

        case = parsed.get("case")
        if case not in self.PARTITION_CASES:
            raise ValueError(f"Invalid partition case for {node_id}: {case!r}")

        blocks = parsed.get("blocks", [])
        if case == "call_relation_only":
            return {
                "decision": {"case": case, "reason": parsed.get("reason", "")},
                "created_nodes": [],
                "validation": {
                    "valid": True,
                    "reason": "No block tree expansion required.",
                    "ignored_blocks": len(blocks) if isinstance(blocks, list) else 0,
                },
                "llm_applied": True,
            }

        if case == "loop_partition":
            normalized_blocks = self._normalize_loop_partition(debug_data, node, blocks)
            created = self._insert_loop_nodes(nodes, node_id, normalized_blocks)
        else:
            normalized_blocks = self._normalize_llm_blocks(debug_data, node, case, blocks)
            created = self._insert_block_nodes(nodes, node_id, normalized_blocks)
        validation = self._validate_child_trace_ranges(nodes, node_id, created)
        if not validation["valid"]:
            for created_id in created:
                nodes.pop(created_id, None)
            nodes[node_id].children = [
                child_id for child_id in nodes[node_id].children if child_id not in set(created)
            ]
            raise ValueError(f"Invalid LLM partition for {node_id}: {validation['reason']}")

        node.metadata["partitioned"] = True
        node.metadata["partition_source"] = "llm"
        return {
            "decision": {"case": case, "reason": parsed.get("reason", "")},
            "created_nodes": [nodes[created_id].to_dict() for created_id in created],
            "validation": validation,
            "llm_applied": True,
        }

    def _normalize_loop_partition(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        blocks: Any,
    ) -> List[Dict[str, Any]]:
        if not isinstance(blocks, list) or len(blocks) != 1:
            raise ValueError(f"loop_partition for {parent.node_id} requires exactly one loop descriptor block")
        block = blocks[0]
        if not isinstance(block, dict):
            raise ValueError(f"loop_partition block for {parent.node_id} must be an object")
        sibling_index = self._required_int(block, "sibling_index")
        if sibling_index != 0:
            raise ValueError("loop_partition descriptor sibling_index must be 0")
        title = self._required_text(block, "title")
        if title != "loop 0":
            raise ValueError('loop_partition descriptor title must be "loop 0"')
        description = self._required_text(block, "description")
        loop_line = self._required_int(block, "start_line")
        end_line = self._required_int(block, "end_line")
        if loop_line != end_line:
            raise ValueError("loop_partition descriptor start_line and end_line must both be the loop line")
        if loop_line < parent.code_range["start_line"] or loop_line > parent.code_range["end_line"]:
            raise ValueError(f"loop line {loop_line} is outside parent code range")
        expected_description = f"loop {parent.method_name}:{loop_line} iteration 0"
        if description != expected_description:
            raise ValueError(f'loop_partition descriptor description must be "{expected_description}"')

        iteration_ranges = self._loop_iteration_trace_ranges(debug_data, parent, loop_line)
        if not iteration_ranges:
            raise ValueError(f"No loop iterations found for {parent.node_id} at line {loop_line}")

        normalized = []
        for index, trace_range in enumerate(iteration_ranges, start=1):
            normalized.append(
                {
                    "type": "loop_block",
                    "code_range": {
                        "start_line": parent.code_range["start_line"],
                        "end_line": parent.code_range["end_line"],
                    },
                    "trace_range": trace_range,
                    "title": f"loop {index}",
                    "description": f"loop {parent.method_name}:{loop_line} iteration {index}",
                    "metadata": {
                        "partition_case": "loop_partition",
                        "partition_source": "llm",
                        "loop_line": loop_line,
                        "iteration_index": index,
                    },
                }
            )
        return normalized

    def _loop_iteration_trace_ranges(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        loop_line: int,
    ) -> List[Dict[str, int]]:
        trace_ids = self._trace_ids_for_node(debug_data, parent)
        headers = [
            trace_id
            for trace_id in trace_ids
            if self._trace_record_matches_parent_line(
                debug_data["original"][trace_id - 1],
                parent,
                {loop_line},
            )
        ]
        if not headers:
            return []
        ranges = []
        parent_end = parent.trace_range["end"]
        for index, start in enumerate(headers):
            next_start = headers[index + 1] if index + 1 < len(headers) else parent_end + 1
            ranges.append({"start": start, "end": next_start - 1})
        return ranges

    def _insert_loop_nodes(
        self,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        blocks: List[Dict[str, Any]],
    ) -> List[str]:
        parent = nodes[parent_id]
        original_children = list(parent.children)
        created: List[str] = []
        parent.children = []
        for index, block in enumerate(blocks, start=1):
            node_id = f"{parent_id}_loop_{index}"
            nodes[node_id] = BlockTreeNode(
                node_id=node_id,
                type=block["type"],
                method_name=parent.method_name,
                call_id=parent.call_id,
                parent=parent_id,
                children=[],
                sibling_index=index - 1,
                title=block["title"],
                description=block["description"],
                code_range=block["code_range"],
                trace_range=block["trace_range"],
                summary=block["description"],
                metadata=block["metadata"],
            )
            parent.children.append(node_id)
            created.append(node_id)

        for child_id in original_children:
            target_loop = self._loop_for_child(nodes, created, child_id)
            if target_loop is None:
                nodes[child_id].parent = parent_id
                parent.children.append(child_id)
                continue
            nodes[child_id].parent = target_loop
            nodes[child_id].sibling_index = len(nodes[target_loop].children)
            nodes[target_loop].children.append(child_id)
        return created

    def _loop_for_child(
        self,
        nodes: Dict[str, BlockTreeNode],
        loop_ids: List[str],
        child_id: str,
    ) -> str | None:
        child = nodes[child_id]
        child_start = child.trace_range.get("start", -1)
        child_end = child.trace_range.get("end", -1)
        for loop_id in loop_ids:
            loop = nodes[loop_id]
            loop_start = loop.trace_range["start"]
            loop_end = loop.trace_range["end"]
            if child_start >= loop_start and child_end <= loop_end:
                return loop_id
        return None

    def _deterministic_decision(self, node: BlockTreeNode) -> Dict[str, Any]:
        if node.type != "method":
            return {
                "case": "call_relation_only",
                "reason": "Deterministic fallback does not further partition semantic block nodes.",
            }
        if node.children:
            return {
                "case": "call_relation_only",
                "reason": "Use existing call relation children; semantic partition requires an LLM result.",
            }
        return {
            "case": "call_relation_only",
            "reason": "No deterministic semantic partition or call-relation child is available for this node.",
        }

    def _deterministic_blocks(self, debug_data: Dict[str, Any], node: BlockTreeNode) -> List[Dict[str, Any]]:
        return []

    def _insert_block_nodes(
        self,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        blocks: List[Dict[str, Any]],
    ) -> List[str]:
        parent = nodes[parent_id]
        original_children = list(parent.children)
        created: List[str] = []
        parent.children = []
        for index, block in enumerate(blocks, start=1):
            node_id = f"{parent_id}_block_{index}"
            nodes[node_id] = BlockTreeNode(
                node_id=node_id,
                type=block["type"],
                method_name=parent.method_name,
                call_id=parent.call_id,
                parent=parent_id,
                children=[],
                sibling_index=index - 1,
                title=block["title"],
                description=block["description"],
                code_range=block["code_range"],
                trace_range=block["trace_range"],
                summary=block["description"],
                metadata=block["metadata"],
            )
            parent.children.append(node_id)
            created.append(node_id)

        self._reparent_original_children_to_blocks(nodes, parent_id, original_children, created)
        return created

    def _reparent_original_children_to_blocks(
        self,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        original_children: List[str],
        block_ids: List[str],
    ) -> None:
        if not block_ids:
            return

        parent = nodes[parent_id]
        parent.metadata["repartitioned_call_children"] = {
            "count": len(original_children),
            "strategy": "trace_range_containment_then_overlap",
        }
        for child_id in original_children:
            if child_id not in nodes or child_id in block_ids:
                continue
            target_block = self._block_for_child(nodes, block_ids, child_id)
            if target_block is None:
                parent.metadata.setdefault("unmapped_call_children", []).append(child_id)
                target_block = self._nearest_block_for_child(nodes, block_ids, child_id)
            nodes[child_id].parent = target_block
            nodes[child_id].sibling_index = len(nodes[target_block].children)
            nodes[child_id].metadata["reparented_from"] = parent_id
            nodes[child_id].metadata["reparented_to"] = target_block
            nodes[target_block].children.append(child_id)

    def _block_for_child(
        self,
        nodes: Dict[str, BlockTreeNode],
        block_ids: List[str],
        child_id: str,
    ) -> str | None:
        child = nodes[child_id]
        child_start = child.trace_range.get("start", -1)
        child_end = child.trace_range.get("end", -1)
        if child_start == -1 or child_end == -1:
            return None
        for block_id in block_ids:
            block = nodes[block_id]
            block_start = block.trace_range.get("start", -1)
            block_end = block.trace_range.get("end", -1)
            if child_start >= block_start and child_end <= block_end:
                return block_id
        return None

    def _nearest_block_for_child(
        self,
        nodes: Dict[str, BlockTreeNode],
        block_ids: List[str],
        child_id: str,
    ) -> str:
        child = nodes[child_id]
        best_block = block_ids[0]
        best_overlap = -1
        child_start = child.trace_range.get("start", -1)
        child_end = child.trace_range.get("end", -1)
        for block_id in block_ids:
            block = nodes[block_id]
            overlap = self._trace_overlap(child_start, child_end, block.trace_range)
            if overlap > best_overlap:
                best_block = block_id
                best_overlap = overlap
        if best_overlap > 0:
            return best_block

        for block_id in block_ids:
            block = nodes[block_id]
            if child_start <= block.trace_range.get("end", -1):
                return block_id
        return block_ids[-1]

    def _trace_overlap(self, start: int, end: int, trace_range: Dict[str, int]) -> int:
        block_start = trace_range.get("start", -1)
        block_end = trace_range.get("end", -1)
        if start == -1 or end == -1 or block_start == -1 or block_end == -1:
            return 0
        overlap_start = max(start, block_start)
        overlap_end = min(end, block_end)
        return max(0, overlap_end - overlap_start + 1)

    def _normalize_llm_blocks(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        case: str,
        blocks: Any,
    ) -> List[Dict[str, Any]]:
        if not isinstance(blocks, list) or not blocks:
            raise ValueError(f"Partition case {case} requires a non-empty blocks list for {parent.node_id}")

        normalized: List[Dict[str, Any]] = []
        seen_indexes = set()
        for expected_index, block in enumerate(blocks):
            if not isinstance(block, dict):
                raise ValueError(f"Partition block {expected_index} for {parent.node_id} is not an object")
            sibling_index = self._required_int(block, "sibling_index")
            if sibling_index in seen_indexes:
                raise ValueError(f"Duplicate sibling_index {sibling_index} for {parent.node_id}")
            seen_indexes.add(sibling_index)
            title = self._required_text(block, "title")
            description = self._required_text(block, "description")
            start_line = self._required_int(block, "start_line")
            end_line = self._required_int(block, "end_line")
            if start_line > end_line:
                raise ValueError(f"Invalid line range {start_line}-{end_line} for {parent.node_id}")
            if start_line < parent.code_range["start_line"] or end_line > parent.code_range["end_line"]:
                raise ValueError(
                    f"Block line range {start_line}-{end_line} is outside parent "
                    f"{parent.code_range['start_line']}-{parent.code_range['end_line']}"
                )
            if case == "sequential_semantic_blocks" and len(title.split()) > 3:
                raise ValueError(f"Sequential block title has more than three words: {title!r}")

            trace_range = self._range_for_block_lines(
                debug_data,
                parent,
                set(range(start_line, end_line + 1)),
            )

            block_type = "semantic_block"
            normalized.append(
                {
                    "type": block_type,
                    "code_range": {"start_line": start_line, "end_line": end_line},
                    "trace_range": trace_range,
                    "title": title,
                    "description": description,
                    "metadata": {
                        "partition_case": case,
                        "partition_source": "llm",
                        "llm_sibling_index": sibling_index,
                    },
                }
            )

        normalized.sort(key=lambda item: item["metadata"]["llm_sibling_index"])
        for index, block in enumerate(normalized):
            block["metadata"]["llm_sibling_index"] = index
        if case == "sequential_semantic_blocks":
            self._validate_complete_code_coverage(parent, normalized)
        return normalized

    def _validate_complete_code_coverage(
        self,
        parent: BlockTreeNode,
        blocks: List[Dict[str, Any]],
    ) -> None:
        expected_start = parent.code_range["start_line"]
        parent_end = parent.code_range["end_line"]
        for block in blocks:
            code_range = block["code_range"]
            start_line = code_range["start_line"]
            end_line = code_range["end_line"]
            if start_line != expected_start:
                raise ValueError(
                    f"Sequential blocks for {parent.node_id} must cover every source line exactly once; "
                    f"expected next block to start at {expected_start}, got {start_line}."
                )
            if end_line < start_line:
                raise ValueError(f"Invalid sequential block range {start_line}-{end_line} for {parent.node_id}")
            expected_start = end_line + 1
        if expected_start != parent_end + 1:
            raise ValueError(
                f"Sequential blocks for {parent.node_id} must cover through line {parent_end}; "
                f"coverage stopped at {expected_start - 1}."
            )

    def _executed_code_range_for_trace(
        self,
        debug_data: Dict[str, Any],
        trace_range: Dict[str, int],
        parent: BlockTreeNode,
    ) -> Dict[str, int] | None:
        start = trace_range.get("start", -1)
        end = trace_range.get("end", -1)
        if start == -1 or end == -1:
            return None
        lines = []
        original = debug_data.get("original", [])
        if not isinstance(original, list):
            return None
        for trace_id in range(start, end + 1):
            index = trace_id - 1
            if index < 0 or index >= len(original):
                continue
            trace = original[index]
            if not isinstance(trace, dict) or trace.get("method") != parent.method_name:
                continue
            line = trace.get("line")
            if isinstance(line, bool):
                continue
            try:
                line_no = int(line)
            except (TypeError, ValueError):
                continue
            if parent.code_range["start_line"] <= line_no <= parent.code_range["end_line"]:
                lines.append(line_no)
        if not lines:
            return None
        return {"start_line": min(lines), "end_line": max(lines)}

    def _required_int(self, data: Dict[str, Any], key: str) -> int:
        value = data.get(key)
        if isinstance(value, bool):
            raise ValueError(f"{key} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc

    def _as_int(self, value: Any, default: int = -1) -> int:
        if isinstance(value, bool):
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _required_text(self, data: Dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    def _trace_ids_for_node(self, debug_data: Dict[str, Any], node: BlockTreeNode) -> List[int]:
        start = node.trace_range.get("start", -1)
        end = node.trace_range.get("end", -1)
        if start == -1 or end == -1:
            return []
        return list(range(start, end + 1))

    def _single_trace_range(
        self,
        trace_ids: List[int],
        line: int,
        debug_data: Dict[str, Any],
    ) -> Dict[str, int]:
        return self._range_for_lines(trace_ids, {line}, debug_data)

    def _range_for_block_lines(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        lines: set[int],
    ) -> Dict[str, int]:
        trace_ids = self._trace_ids_for_node(debug_data, parent)
        matched = [
            trace_id
            for trace_id in trace_ids
            if self._trace_record_matches_parent_line(
                debug_data["original"][trace_id - 1],
                parent,
                lines,
            )
        ]
        matched.extend(
            self._child_call_trace_ids_for_lines(
                debug_data,
                parent,
                lines,
                max_depth=self.DEFAULT_CHILD_CALL_DEPTH,
            )
        )
        if not matched:
            return {"start": -1, "end": -1}
        return {"start": min(matched), "end": max(matched)}

    def _child_call_trace_ids_for_lines(
        self,
        debug_data: Dict[str, Any],
        parent: BlockTreeNode,
        lines: set[int],
        max_depth: int,
    ) -> List[int]:
        call_info = debug_data.get("call_info", [])
        if parent.call_id < 0 or parent.call_id >= len(call_info):
            return []
        trace_ids: List[int] = []
        parent_call = call_info[parent.call_id]
        for child_call_id in parent_call.get("call_list", []):
            if child_call_id < 0 or child_call_id >= len(call_info):
                continue
            child_call = call_info[child_call_id]
            if child_call.get("line") not in lines:
                continue
            trace_ids.extend(self._call_trace_ids(call_info, child_call_id, max_depth))
        return trace_ids

    def _call_trace_ids(
        self,
        call_info: List[Dict[str, Any]],
        call_id: int,
        remaining_depth: int,
    ) -> List[int]:
        if remaining_depth <= 0 or call_id < 0 or call_id >= len(call_info):
            return []
        call = call_info[call_id]
        start = self._as_int(call.get("start", -1))
        end = self._as_int(call.get("end", -1))
        trace_ids = list(range(start, end + 1)) if start != -1 and end != -1 and start <= end else []
        for child_call_id in call.get("call_list", []):
            trace_ids.extend(self._call_trace_ids(call_info, child_call_id, remaining_depth - 1))
        return trace_ids

    def _range_for_lines(
        self,
        trace_ids: List[int],
        lines: set[int],
        debug_data: Dict[str, Any],
    ) -> Dict[str, int]:
        matched = [
            trace_id
            for trace_id in trace_ids
            if debug_data["original"][trace_id - 1].get("line") in lines
        ]
        if not matched:
            return {"start": -1, "end": -1}
        return {"start": min(matched), "end": max(matched)}

    def _trace_record_matches_parent_line(
        self,
        record: Dict[str, Any],
        parent: BlockTreeNode,
        lines: set[int],
    ) -> bool:
        return record.get("method") == parent.method_name and record.get("line") in lines

    def _validate_child_trace_ranges(
        self,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        child_ids: List[str],
    ) -> Dict[str, Any]:
        parent = nodes[parent_id]
        previous_end = None
        for child_id in child_ids:
            child = nodes[child_id]
            start = child.trace_range.get("start", -1)
            end = child.trace_range.get("end", -1)
            if start == -1 or end == -1:
                if start == -1 and end == -1:
                    continue
                return {"valid": False, "reason": f"{child_id} has a partial empty trace range."}
            if start > end:
                return {"valid": False, "reason": f"{child_id} has an invalid trace range."}
            if start < parent.trace_range.get("start", -1) or end > parent.trace_range.get("end", -1):
                return {"valid": False, "reason": f"{child_id} is outside parent trace range."}
            if previous_end is not None and start < previous_end:
                return {"valid": False, "reason": f"{child_id} overlaps a previous block."}
            previous_end = end
        return {"valid": True, "reason": "Created block nodes have ordered trace ranges within the parent."}
