from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Specification:
    id: str
    scope_node_id: str
    parent_id: Optional[str] = None
    insert_position: Optional[str] = None
    requirements: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    known_inputs: Dict[str, Any] = field(default_factory=dict)
    expected_outputs: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    validated_expectations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Specification":
        return cls(
            id=data.get("id", "S0"),
            scope_node_id=data.get("scope_node_id", ""),
            parent_id=data.get("parent_id"),
            insert_position=data.get("insert_position"),
            requirements=list(data.get("requirements", [])),
            constraints=list(data.get("constraints", [])),
            known_inputs=dict(data.get("known_inputs", {})),
            expected_outputs=dict(data.get("expected_outputs", {})),
            steps=list(data.get("steps", [])),
            validated_expectations=list(data.get("validated_expectations", [])),
        )


@dataclass
class BlockTreeNode:
    node_id: str
    type: str
    method_name: str
    call_id: int
    parent: Optional[str]
    children: List[str] = field(default_factory=list)
    sibling_index: int = 0
    title: str = ""
    description: str = ""
    code_range: Dict[str, int] = field(default_factory=dict)
    trace_range: Dict[str, int] = field(default_factory=dict)
    summary: str = ""
    io: Dict[str, Any] = field(default_factory=dict)
    flag: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.code_range = self._normalize_range(
            self.code_range,
            start_key="start_line",
            end_key="end_line",
        )
        self.trace_range = self._normalize_range(
            self.trace_range,
            start_key="start",
            end_key="end",
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["method"] = self.method_name
        data["code_start_line"] = self.code_range["start_line"]
        data["code_end_line"] = self.code_range["end_line"]
        data["trace_start"] = self.trace_range["start"]
        data["trace_end"] = self.trace_range["end"]
        return data

    def has_location(self) -> bool:
        return (
            bool(self.method_name)
            and self.code_range["start_line"] != -1
            and self.code_range["end_line"] != -1
            and self.trace_range["start"] != -1
            and self.trace_range["end"] != -1
        )

    def location_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method_name,
            "code_start_line": self.code_range["start_line"],
            "code_end_line": self.code_range["end_line"],
            "trace_start": self.trace_range["start"],
            "trace_end": self.trace_range["end"],
        }

    def _normalize_range(self, value: Dict[str, int], start_key: str, end_key: str) -> Dict[str, int]:
        start = value.get(start_key, -1) if isinstance(value, dict) else -1
        end = value.get(end_key, -1) if isinstance(value, dict) else -1
        return {start_key: int(start), end_key: int(end)}


@dataclass
class Oracle:
    target: str
    expected: Any
    analysis: str = ""
    source_spec_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConsistencyResult:
    target: str
    observed: Any
    expected: Any
    status: str
    method: str
    reason: str = ""
    consistent_targets: List[str] = field(default_factory=list)
    inconsistent_targets: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DebuggingPlanStep:
    node_id: str
    method_name: str
    code_range: Dict[str, int]
    trace_range: Dict[str, int]
    spec_id: str
    oracle: Optional[Dict[str, Any]] = None
    consistency: Optional[Dict[str, Any]] = None
    navigation_decision: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
