from __future__ import annotations

from typing import Any, Dict, List

from .llm_runtime import LLMRuntime
from .models import BlockTreeNode, Specification
from .prompt_builder import PromptBuilder


class Finalizer:
    def finalize(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        specification: Specification,
        expanded_specification: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        rounds: List[Dict[str, Any]],
        stop_reason: str,
        llm_runtime: LLMRuntime | None = None,
        prompt_builder: PromptBuilder | None = None,
        enable_llm: bool = True,
    ) -> Dict[str, Any]:
        if not enable_llm or llm_runtime is None:
            raise RuntimeError("Final Localization currently requires the LLM flow; non-LLM fallback is disabled.")
        candidate_node_ids = self._candidate_node_ids(nodes, root_id, rounds, debugging_context)
        leaf_id = self._deterministic_final_node_id(nodes, candidate_node_ids, rounds, debugging_context)
        leaf = nodes[leaf_id]
        evidence_round = self._round_for_node(rounds, leaf_id)
        consistency = evidence_round.get("consistency_result", {}).get("result", {}) if evidence_round else {}
        oracle = evidence_round.get("oracle_result", {}).get("oracle", {}) if evidence_round else {}
        explanation = self._explanation(leaf, oracle, consistency, stop_reason)

        llm_hook = self._llm_hook(
            llm_runtime,
            leaf,
            candidate_node_ids,
            prompt_builder,
            expanded_specification,
            debugging_context,
            stop_reason,
            debug_data,
            enable_llm=True,
        )
        llm_result = self._deterministic_llm_result(
            leaf=leaf,
            llm_hook=llm_hook,
            explanation=explanation,
            status="deterministic_fallback",
            source="last_fault_related_leaf",
        )
        try:
            hook, applied = llm_runtime.strict_json_apply(
                phase="Final Localization",
                prompt_name="final_localization.txt",
                messages=llm_hook.get("messages", []),
                metadata=llm_hook.get("metadata", {}),
                max_attempts=3,
                apply_fn=lambda parsed: self._validate_llm_result(parsed, nodes, candidate_node_ids),
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            llm_result["status"] = "deterministic_fallback_after_final_localization_failure"
            llm_result["source"] = "final_localization_failure_fallback"
            llm_result["fallback_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            llm_result["explanation"] = (
                f"{llm_result['explanation']} Final Localization LLM failed with "
                f"{type(exc).__name__}: {exc}; returning the deterministic candidate instead."
            )
        else:
            leaf = nodes[applied["fault_node_id"]]
            llm_result = {
                "status": "llm_applied",
                "prompt": "prompt/final_localization.txt",
                "llm_hook": hook,
                "fault_node_id": applied["fault_node_id"],
                "fault_method": applied["fault_method"],
                "fault_line": applied["fault_line"],
                "fault_node_title": leaf.title,
                "confidence": applied["confidence"],
                "evidence_node_ids": applied["evidence_node_ids"],
                "explanation": applied["explanation"],
                "source": "llm_final_localization",
            }
        # DISABLED_NON_LLM: old conditional LLM overlay retained for recovery.
        # if enable_llm:
        #     if llm_runtime is None:
        #         raise RuntimeError("Final Localization requires LLMRuntime when enable_llm=True")
        #     hook, applied = llm_runtime.strict_json_apply(
        #         phase="Final Localization",
        #         prompt_name="final_localization.txt",
        #         messages=llm_hook.get("messages", []),
        #         metadata=llm_hook.get("metadata", {}),
        #         max_attempts=3,
        #         apply_fn=lambda parsed: self._validate_llm_result(parsed, nodes, candidate_node_ids),
        #     )
        #     leaf = nodes[applied["fault_node_id"]]
        #     llm_result.update(
        #         {
        #             "status": "llm_applied",
        #             "llm_hook": hook,
        #             "fault_node_id": applied["fault_node_id"],
        #             "fault_method": applied["fault_method"],
        #             "fault_line": applied["fault_line"],
        #             "fault_node_title": leaf.title,
        #             "confidence": applied["confidence"],
        #             "evidence_node_ids": applied["evidence_node_ids"],
        #             "explanation": applied["explanation"],
        #             "source": "llm_final_localization",
        #         }
        #     )
        #     leaf = nodes[llm_result["fault_node_id"]]
        #     evidence_round = self._round_for_node(rounds, leaf.node_id)
        #     consistency = evidence_round.get("consistency_result", {}).get("result", {}) if evidence_round else {}
        #     oracle = evidence_round.get("oracle_result", {}).get("oracle", {}) if evidence_round else {}
        evidence_round = self._round_for_node(rounds, leaf.node_id)
        consistency = evidence_round.get("consistency_result", {}).get("result", {}) if evidence_round else {}
        oracle = evidence_round.get("oracle_result", {}).get("oracle", {}) if evidence_round else {}

        return {
            "project_id": debug_data["project_id"],
            "bug_id": debug_data["bug_id"],
            "bug_key": debug_data["bug_key"],
            "stop_reason": stop_reason,
            "llm_result": llm_result,
            "final_fault": {
                "method_name": llm_result["fault_method"],
                "line": llm_result["fault_line"],
                "node_id": leaf.node_id,
                "title": leaf.title,
                "description": leaf.description,
                "code_range": leaf.code_range,
                "trace_range": leaf.trace_range,
                "oracle": oracle,
                "consistency": consistency,
                "confidence": llm_result["confidence"],
                "evidence_node_ids": llm_result["evidence_node_ids"],
            },
            "selected_path": [entry["current_node"] for entry in debugging_context],
            "debugging_context": debugging_context,
            "specification": expanded_specification,
        }

    def _deterministic_final_node_id(
        self,
        nodes: Dict[str, BlockTreeNode],
        candidate_node_ids: List[str],
        rounds: List[Dict[str, Any]],
        debugging_context: List[Dict[str, Any]],
    ) -> str:
        fault_leaf = [
            node_id
            for node_id in candidate_node_ids
            if nodes[node_id].flag == 1 and not nodes[node_id].children
        ]
        if fault_leaf:
            return fault_leaf[-1]
        fault_related = [node_id for node_id in candidate_node_ids if nodes[node_id].flag == 1]
        if fault_related:
            return fault_related[-1]
        for round_item in reversed(rounds):
            update = round_item.get("update_result", {})
            if update.get("selected_node_flag") == 1:
                return update.get("selected_node_id", round_item.get("selected_node_id", ""))
        if debugging_context:
            return debugging_context[-1]["current_node"]
        return rounds[-1]["selected_node_id"] if rounds else ""

    def _deterministic_llm_result(
        self,
        leaf: BlockTreeNode,
        llm_hook: Dict[str, Any],
        explanation: str,
        status: str,
        source: str,
    ) -> Dict[str, Any]:
        return {
            "status": status,
            "prompt": "prompt/final_localization.txt",
            "llm_hook": llm_hook,
            "fault_method": leaf.method_name,
            "fault_line": self._fault_line(leaf),
            "fault_node_id": leaf.node_id,
            "fault_node_title": leaf.title,
            "confidence": "medium",
            "evidence_node_ids": [leaf.node_id],
            "explanation": explanation,
            "source": source,
        }

    def _candidate_node_ids(
        self,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        rounds: List[Dict[str, Any]],
        debugging_context: List[Dict[str, Any]],
    ) -> List[str]:
        candidate_ids = set()
        for round_item in rounds:
            update = round_item.get("update_result", {})
            update_id = update.get("selected_node_id")
            if update_id in nodes and update.get("selected_node_flag") in (1, 3):
                candidate_ids.add(update_id)
        for entry in debugging_context:
            node_id = entry.get("current_node")
            if node_id in nodes:
                candidate_ids.add(node_id)

        if not candidate_ids and root_id in nodes:
            candidate_ids.add(root_id)

        ordered = sorted(
            candidate_ids,
            key=lambda node_id: (
                nodes[node_id].flag != 1,
                nodes[node_id].trace_range.get("start", 10**9),
                nodes[node_id].sibling_index,
                node_id,
            ),
        )
        return ordered

    def _round_for_node(self, rounds: List[Dict[str, Any]], node_id: str) -> Dict[str, Any]:
        for round_item in reversed(rounds):
            if round_item.get("selected_node_id") == node_id:
                return round_item
        return {}

    def _fault_line(self, node: BlockTreeNode) -> int | None:
        start = node.code_range.get("start_line")
        if start is None:
            return None
        return start

    def _explanation(
        self,
        node: BlockTreeNode,
        oracle: Dict[str, Any],
        consistency: Dict[str, Any],
        stop_reason: str,
    ) -> str:
        target = oracle.get("target", "unknown")
        expected = oracle.get("expected", "unknown")
        observed = consistency.get("observed", "unknown")
        status = consistency.get("status", "unknown")
        return (
            f"Final fallback localization selected {node.node_id} ({node.title}) because "
            f"debugging stopped with {stop_reason}. The node-level oracle for {target} "
            f"expected {expected}, while the observed value was {observed}; consistency status is {status}."
        )

    def _llm_hook(
        self,
        llm_runtime: LLMRuntime | None,
        node: BlockTreeNode,
        candidate_node_ids: List[str],
        prompt_builder: PromptBuilder | None,
        specification_dict: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        stop_reason: str,
        debug_data: Dict[str, Any] | None = None,
        enable_llm: bool = False,
        max_attempts: int = 5,
    ) -> Dict[str, Any]:
        messages = prompt_builder.build(
            "final_localization.txt",
            prompt_builder.final_payload(
                specification_dict,
                node,
                debugging_context,
                stop_reason,
                debug_data=debug_data,
            ),
        ) if prompt_builder else [
            {"role": "system", "content": "DebugPilot final localization."},
            {"role": "user", "content": f"final_node_id={node.node_id}; prompt=final_localization.txt"},
        ]
        metadata = {
            "node_id": node.node_id,
            "candidate_node_ids": candidate_node_ids,
            "strict": enable_llm,
        }
        if llm_runtime is None:
            return {
                "phase": "Final Localization",
                "prompt_name": "final_localization.txt",
                "messages": messages,
                "metadata": metadata,
                "status": "runtime_not_configured",
            }
        return llm_runtime.hook(
            phase="Final Localization",
            prompt_name="final_localization.txt",
            messages=messages,
            metadata=metadata,
        )

    def _validate_llm_result(
        self,
        parsed: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        candidate_node_ids: List[str],
    ) -> Dict[str, Any]:
        fault_node_id = self._required_text(parsed, "fault_node_id")
        if fault_node_id not in nodes:
            raise ValueError(f"Final Localization selected unknown node: {fault_node_id}")
        if candidate_node_ids and fault_node_id not in candidate_node_ids:
            raise ValueError(
                f"Final Localization selected {fault_node_id}, which is not present in debugging_context candidates"
            )
        node = nodes[fault_node_id]

        fault_method = self._required_text(parsed, "fault_method")
        if fault_method == node.method_name:
            normalized_fault_method = fault_method
        elif self._base_method_name(fault_method) == self._base_method_name(node.method_name):
            normalized_fault_method = node.method_name
        else:
            raise ValueError(
                f"Final Localization fault_method {fault_method!r} does not match node {fault_node_id}: "
                f"{node.method_name!r}"
            )

        fault_line = self._required_int(parsed, "fault_line")
        start = node.code_range.get("start_line", -1)
        end = node.code_range.get("end_line", -1)
        if start != -1 and end != -1 and not (start <= fault_line <= end):
            raise ValueError(
                f"Final Localization fault_line {fault_line} is outside node range {start}-{end}"
            )

        confidence = self._required_text(parsed, "confidence")
        if confidence not in {"high", "medium", "low"}:
            raise ValueError("Final Localization confidence must be high, medium, or low")

        evidence_node_ids = parsed.get("evidence_node_ids")
        if not isinstance(evidence_node_ids, list) or not evidence_node_ids:
            raise ValueError("Final Localization evidence_node_ids must be a non-empty list")
        clean_evidence = []
        for value in evidence_node_ids:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Final Localization evidence_node_ids must contain non-empty strings")
            evidence_id = value.strip()
            if evidence_id not in nodes:
                raise ValueError(f"Final Localization evidence node does not exist: {evidence_id}")
            if candidate_node_ids and evidence_id not in candidate_node_ids:
                raise ValueError(
                    f"Final Localization evidence node {evidence_id} is not present in debugging_context candidates"
                )
            clean_evidence.append(evidence_id)

        explanation = self._required_text(parsed, "explanation")
        return {
            "fault_node_id": fault_node_id,
            "fault_method": normalized_fault_method,
            "fault_line": fault_line,
            "confidence": confidence,
            "evidence_node_ids": clean_evidence,
            "explanation": explanation,
        }

    def _base_method_name(self, method_name: str) -> str:
        return method_name.split("#", 1)[0]

    def _required_text(self, data: Dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Final Localization {key} must be a non-empty string")
        return value.strip()

    def _required_int(self, data: Dict[str, Any], key: str) -> int:
        value = data.get(key)
        if isinstance(value, bool):
            raise ValueError(f"Final Localization {key} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Final Localization {key} must be an integer") from exc
