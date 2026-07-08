from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .models import BlockTreeNode


class NodeIOExtractor:
    def extract_for_node(self, debug_data: Dict[str, Any], node: BlockTreeNode) -> Dict[str, Any]:
        start, end = self._trace_bounds(node)
        if start == -1 or end == -1:
            return self._empty_io("Node has no executable trace range.")

        trace_data = debug_data["original"]
        block_read = self._extract_block_read(trace_data, start, end)
        block_write = self._extract_block_write(trace_data, start, end)
        fix_read, fix_write = self._extract_trace_fix(debug_data.get("trace_fix", []), start, end)
        block_read.extend(fix_read)
        block_write.extend(fix_write)

        input_without_values = self._format_variables(block_read, include_values=False)
        input_with_values = self._format_variables(block_read, include_values=True)
        output_with_values = self._format_variables(block_write, include_values=True)

        return {
            "node_id": node.node_id,
            "execution_range": {"start": start, "end": end},
            "specification_inputs": {
                "variables": self._strip_values(block_read),
                "text": input_without_values,
                "format": "type-name",
            },
            "oracle_inputs": {
                "variables": block_read,
                "text": input_with_values,
                "format": "type-name-value",
            },
            "consistency_outputs": {
                "variables": block_write,
                "text": output_with_values,
                "format": "type-name-value",
            },
            "prompt_io": self._prompt_io(start, end, block_read, block_write),
        }

    def _trace_bounds(self, node: BlockTreeNode) -> Tuple[int, int]:
        return node.trace_range.get("start", -1), node.trace_range.get("end", -1)

    def _extract_block_read(
        self,
        trace_data: List[Dict[str, Any]],
        start: int,
        end: int,
    ) -> List[Dict[str, Any]]:
        variables: List[Dict[str, Any]] = []
        for trace_id in range(start, end + 1):
            trace = self._trace(trace_data, trace_id)
            for index, var in enumerate(trace.get("input", [])):
                if var.get("depth", 0) != 0:
                    continue
                depend = self._as_int(var.get("depend", -1))
                if depend >= start:
                    continue
                variables.append(
                    self._variable_record(
                        trace_id=trace_id,
                        var=var,
                        children=self._children_for(trace.get("input", []), index),
                        dependency=depend,
                    )
                )
        return self._deduplicate(variables)

    def _extract_block_write(
        self,
        trace_data: List[Dict[str, Any]],
        start: int,
        end: int,
    ) -> List[Dict[str, Any]]:
        variables: List[Dict[str, Any]] = []
        for trace_id in range(start, end + 1):
            trace = self._trace(trace_data, trace_id)
            for index, var in enumerate(trace.get("output", [])):
                if var.get("depth", 0) != 0:
                    continue
                reverse = self._as_int(var.get("reverse", -1))
                variables.append(
                    self._variable_record(
                        trace_id=trace_id,
                        var=var,
                        children=self._children_for(trace.get("output", []), index),
                        dependency=reverse,
                    )
                )
        return self._deduplicate(variables)

    def _extract_trace_fix(
        self,
        trace_fix: List[Dict[str, Any]],
        start: int,
        end: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        fix_read: List[Dict[str, Any]] = []
        fix_write: List[Dict[str, Any]] = []
        for item in trace_fix:
            trace_id = self._as_int(item.get("trace_id", -1))
            if trace_id < start or trace_id > end:
                continue
            record = self._variable_record(
                trace_id=trace_id,
                var=item.get("var", {}),
                children=[],
                dependency=-1,
                source="trace_fix",
            )
            if item.get("io") == "input":
                fix_read.append(record)
            elif item.get("io") == "output":
                fix_write.append(record)
        return fix_read, fix_write

    def _trace(self, trace_data: List[Dict[str, Any]], trace_id: int) -> Dict[str, Any]:
        index = trace_id - 1
        if index < 0 or index >= len(trace_data):
            return {}
        return trace_data[index]

    def _children_for(self, variables: List[Dict[str, Any]], root_index: int) -> List[Dict[str, Any]]:
        root_depth = variables[root_index].get("depth", 0)
        children = []
        index = root_index + 1
        while index < len(variables):
            var = variables[index]
            depth = var.get("depth", 0)
            if depth <= root_depth:
                break
            children.append(
                {
                    "type": var.get("type", ""),
                    "name": var.get("name", ""),
                    "value": var.get("value", ""),
                    "depth": depth - root_depth,
                    "id": var.get("id"),
                    "alias_id": var.get("alias_id"),
                }
            )
            index += 1
        return children

    def _variable_record(
        self,
        trace_id: int,
        var: Dict[str, Any],
        children: List[Dict[str, Any]],
        dependency: int,
        source: str = "trace",
    ) -> Dict[str, Any]:
        return {
            "trace_id": trace_id,
            "type": var.get("type", ""),
            "name": var.get("name", ""),
            "value": var.get("value", ""),
            "id": var.get("id"),
            "alias_id": var.get("alias_id"),
            "dependency": dependency,
            "source": source,
            "children": children,
        }

    def _deduplicate(self, variables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        unique = []
        seen = set()
        for var in variables:
            key = var.get("id") or var.get("alias_id") or (var.get("type"), var.get("name"), var.get("trace_id"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(var)
        return unique

    def _strip_values(self, variables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self._strip_value(var) for var in variables]

    def _strip_value(self, var: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "trace_id": var.get("trace_id"),
            "type": var.get("type", ""),
            "name": var.get("name", ""),
            "id": var.get("id"),
            "alias_id": var.get("alias_id"),
            "dependency": var.get("dependency"),
            "source": var.get("source"),
            "children": [self._strip_child_value(child) for child in var.get("children", [])],
        }

    def _strip_child_value(self, var: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "type": var.get("type", ""),
            "name": var.get("name", ""),
            "depth": var.get("depth", 0),
            "id": var.get("id"),
            "alias_id": var.get("alias_id"),
        }

    def _format_variables(self, variables: List[Dict[str, Any]], include_values: bool) -> str:
        lines: List[str] = []
        for var in variables:
            lines.append(self._format_one(var, include_values, indent=0))
            for child in var.get("children", []):
                lines.append(self._format_one(child, include_values, indent=child.get("depth", 1)))
        return "\n".join(lines)

    def _format_one(self, var: Dict[str, Any], include_values: bool, indent: int) -> str:
        prefix = "  " * indent
        if include_values:
            return f'{prefix}- "type": "{var.get("type", "")}", "name": "{var.get("name", "")}", "value": "{var.get("value", "")}"'
        return f'{prefix}- "type": "{var.get("type", "")}", "name": "{var.get("name", "")}"'

    def _prompt_io(
        self,
        start: int,
        end: int,
        block_read: List[Dict[str, Any]],
        block_write: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "execution_range": [start, end],
            "format": {
                "specification_inputs": "[type,name]",
                "oracle_inputs": "[type,name,value]",
                "consistency_outputs": "[type,name,value]",
            },
            "specification_inputs": self._compact_variables(block_read, include_values=False),
            "oracle_inputs": self._compact_variables(block_read, include_values=True),
            "consistency_outputs": self._compact_variables(block_write, include_values=True),
        }

    def _compact_variables(self, variables: List[Dict[str, Any]], include_values: bool) -> List[List[str]]:
        compact: List[List[str]] = []
        for var in variables:
            compact.append(self._compact_one(var, include_values))
            for child in var.get("children", []):
                compact.append(self._compact_one(child, include_values))
        return compact

    def _compact_one(self, var: Dict[str, Any], include_values: bool) -> List[str]:
        values = [
            str(var.get("type", "")),
            str(var.get("name", "")),
        ]
        if include_values:
            values.append(str(var.get("value", "")))
        return values

    def _as_int(self, value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1

    def _empty_io(self, reason: str) -> Dict[str, Any]:
        empty = {"variables": [], "text": "", "format": ""}
        return {
            "execution_range": {"start": -1, "end": -1},
            "specification_inputs": {**empty, "format": "type-name"},
            "oracle_inputs": {**empty, "format": "type-name-value"},
            "consistency_outputs": {**empty, "format": "type-name-value"},
            "prompt_io": {
                "execution_range": [-1, -1],
                "format": {
                    "specification_inputs": "[type,name]",
                    "oracle_inputs": "[type,name,value]",
                    "consistency_outputs": "[type,name,value]",
                },
                "specification_inputs": [],
                "oracle_inputs": [],
                "consistency_outputs": [],
            },
            "reason": reason,
        }
