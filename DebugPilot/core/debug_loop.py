from __future__ import annotations

from typing import Any, Dict, List

from .block_tree import preorder, serialize_tree
from .consistency import ConsistencyChecker
from .finalizer import Finalizer
from .io_extractor import NodeIOExtractor
from .llm_runtime import LLMRuntime
from .models import BlockTreeNode, ConsistencyResult, Oracle, Specification
from .oracle_inferer import OracleInferer
from .partitioner import Partitioner
from .prompt_builder import PromptBuilder
from .selector import Selector
from .spec_expander import SpecificationExpander


class DebugLoop:
    def __init__(self, root: Any = None) -> None:
        self.consistency_checker = ConsistencyChecker()
        self.finalizer = Finalizer()
        self.io_extractor = NodeIOExtractor()
        self.oracle_inferer = OracleInferer()
        self.partitioner = Partitioner()
        self.prompt_builder = PromptBuilder(root) if root is not None else None
        self.selector = Selector()
        self.spec_expander = SpecificationExpander()
        self.max_method_nodes = 10
        self.max_sequential_partitions_per_method = 1
        self.max_loop_partitions_per_method = 1

    def run_framework(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        specification: Specification,
        llm_runtime: LLMRuntime | None = None,
        enable_llm: bool = True,
    ) -> Dict[str, Any]:
        if not enable_llm or llm_runtime is None:
            raise RuntimeError("DebugLoop currently requires the LLM flow; non-LLM fallback is disabled.")
        debugging_context: List[Dict[str, Any]] = []
        current_id = root_id
        current_specification = specification
        rounds = []
        all_patches = []
        expanded_specification = current_specification.to_dict()
        stop_reason = "not_stopped"
        limit_state: Dict[str, Any] = {
            "viewed_method_nodes": [],
            "method_partition_counts": {},
        }
        start_with_selection = False

        round_index = 0
        while True:
            round_index += 1
            try:
                round_result = self._run_round(
                    round_index=round_index,
                    debug_data=debug_data,
                    nodes=nodes,
                    root_id=root_id,
                    current_id=current_id,
                    specification=current_specification,
                    debugging_context=debugging_context,
                    limit_state=limit_state,
                    llm_runtime=llm_runtime,
                    enable_llm=enable_llm,
                    start_with_selection=start_with_selection,
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                round_result = self._exception_round(
                    round_index=round_index,
                    nodes=nodes,
                    root_id=root_id,
                    current_id=current_id,
                    specification=current_specification,
                    debugging_context=debugging_context,
                    exc=exc,
                )
            rounds.append(round_result)
            all_patches.extend(round_result["specification_patches"])
            expanded_specification = round_result["expanded_specification"]
            current_specification = Specification.from_dict(expanded_specification)

            update_result = round_result["update_result"]
            if update_result["stop"]:
                stop_reason = update_result["stop_reason"]
                break
            current_id = update_result["next_current_node_id"]
            start_with_selection = self._should_return_directly_to_selection(update_result)

        final_result = self.finalizer.finalize(
            debug_data=debug_data,
            nodes=nodes,
            root_id=root_id,
            specification=specification,
            expanded_specification=expanded_specification,
            debugging_context=debugging_context,
            rounds=rounds,
            stop_reason=stop_reason,
            llm_runtime=llm_runtime,
            prompt_builder=self.prompt_builder,
            enable_llm=enable_llm,
        )
        return {
            "round_count": len(rounds),
            "stop_reason": stop_reason,
            "rounds": rounds,
            "updated_block_tree": serialize_tree(nodes, root_id),
            "expanded_specification": expanded_specification,
            "specification_patches": all_patches,
            "selection_result": rounds[-1]["selection_result"] if rounds else {},
            "oracle_result": rounds[-1]["oracle_result"] if rounds else {},
            "consistency_result": rounds[-1]["consistency_result"] if rounds else {},
            "debugging_context": debugging_context,
            "final_result": final_result,
        }

    def _exception_round(
        self,
        round_index: int,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
        exc: Exception,
    ) -> Dict[str, Any]:
        current = nodes[current_id]
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        reason = (
            f"Non-manual debugging exception occurred in {current_id} "
            f"({current.method_name}): {error['type']}: {error['message']}"
        )
        nodes[current_id].flag = 3
        debugging_context.append(
            {
                "current_method": current.method_name,
                "current_node": current_id,
                "consistent": None,
                "exception_fallback": True,
                "current_debugging_summary": reason,
            }
        )
        update_result = {
            "selected_node_id": current_id,
            "selected_node_flag": nodes[current_id].flag,
            "consistency_status": "exception_fallback",
            "navigation": "finalize_after_exception",
            "next_current_node_id": current_id,
            "stop": True,
            "stop_reason": "exception_fallback",
            "exception": error,
        }
        return {
            "round_index": round_index,
            "current_node_id": current_id,
            "current_node": current.to_dict(),
            "root_node_id": root_id,
            "selected_node_id": current_id,
            "steps": [
                self._step(
                    phase="Exception Fallback",
                    node_id=current_id,
                    detail="Stop iterative debugging and enter Final Localization after a non-manual exception.",
                    output={"exception": error, "tree_order": preorder(nodes, root_id)},
                ),
                self._step(
                    phase="Update",
                    node_id=current_id,
                    detail="Finalize from the current partial debugging state.",
                    output=update_result,
                ),
            ],
            "expanded_specification": specification.to_dict(),
            "specification_patches": [],
            "selection_result": {},
            "oracle_result": {
                "oracle": {
                    "target": "exception_fallback",
                    "expected": "finalize from current partial debugging state",
                    "analysis": reason,
                    "source_spec_id": specification.id,
                },
                "llm_applied": False,
            },
            "consistency_result": {
                "result": {
                    "target": "exception_fallback",
                    "observed": error["message"],
                    "expected": "recoverable non-manual exception should still produce final localization",
                    "status": "unknown",
                    "method": "exception_fallback",
                    "reason": reason,
                },
                "current_debugging_summary": reason,
                "llm_applied": False,
            },
            "debugging_context": [dict(entry) for entry in debugging_context],
            "update_result": update_result,
        }

    def _run_round(
        self,
        round_index: int,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
        limit_state: Dict[str, Any],
        llm_runtime: LLMRuntime | None = None,
        enable_llm: bool = True,
        start_with_selection: bool = False,
    ) -> Dict[str, Any]:
        current = nodes[current_id]
        limit_result = self._record_method_view(nodes, current_id, limit_state)
        if limit_result is not None:
            return self._limit_round(
                round_index=round_index,
                nodes=nodes,
                root_id=root_id,
                current_id=current_id,
                specification=specification,
                debugging_context=debugging_context,
                limit_result=limit_result,
            )
        if start_with_selection and current.children:
            pre_partition_result = self._skipped_partition_result(
                current_id,
                reason="Previous update returned to the same parent for another Selection; reuse existing children.",
            )
            partition_step_detail = "Skip Partition and return directly to Selection on existing children."
        else:
            pre_partition_result = self._partition_with_llm_apply(
                debug_data=debug_data,
                nodes=nodes,
                node_id=current_id,
                specification=specification,
                debugging_context=debugging_context,
                root_id=root_id,
                limit_state=limit_state,
                llm_runtime=llm_runtime,
                enable_llm=enable_llm,
            )
            partition_step_detail = "Partition the current node before selecting the next suspicious child."
        self._prepare_children_io(debug_data, nodes, current_id)
        no_candidate_result = self._round_if_no_unvisited_children(
            round_index=round_index,
            nodes=nodes,
            root_id=root_id,
            current_id=current_id,
            specification=specification,
            debugging_context=debugging_context,
            partition_result=pre_partition_result,
            partition_step_detail=partition_step_detail,
        )
        if no_candidate_result is not None:
            return no_candidate_result
        selection_result = self.selector.select_child(
            debug_data=debug_data,
            nodes=nodes,
            parent_id=current_id,
            specification=specification,
            debugging_context=debugging_context,
        )
        selection_messages = self.prompt_builder.build(
            "selection.txt",
            self.prompt_builder.selection_payload(
                specification,
                current,
                selection_result,
                debugging_context,
                debug_data=debug_data,
                nodes=nodes,
            ),
        ) if self.prompt_builder else None
        if llm_runtime is None:
            raise RuntimeError("Selection requires LLMRuntime")
        hook, selection_result = llm_runtime.strict_json_apply(
            phase="Selection",
            prompt_name="selection.txt",
            messages=selection_messages or [],
            metadata={"node_id": current_id, "strict": True},
            max_attempts=3,
            apply_fn=lambda parsed: self.selector.apply_llm_selection(
                selection_result,
                nodes,
                current_id,
                parsed,
            ),
        )
        selection_result["llm_hook"] = hook
        # DISABLED_NON_LLM: retained for recovery.
        # selection_result["llm_hook"] = self._llm_hook(
        #     llm_runtime=llm_runtime,
        #     phase="Selection",
        #     prompt_name="selection.txt",
        #     node_id=current_id,
        #     payload=selection_result,
        #     messages=selection_messages,
        #     enable_llm=False,
        # )
        # selection_result["llm_applied"] = False
        if selection_result.get("selection_type") == "root_cause":
            return self._selection_root_cause_round(
                round_index=round_index,
                nodes=nodes,
                root_id=root_id,
                current_id=current_id,
                specification=specification,
                partition_result=pre_partition_result,
                partition_step_detail=partition_step_detail,
                selection_result=selection_result,
                debugging_context=debugging_context,
            )
        selected_id = selection_result["selected_node_id"]
        selected = nodes[selected_id]
        self._prepare_node_io(debug_data, selected)
        expansion_result = self._expand_selected_child_with_llm_apply(
            specification=specification,
            nodes=nodes,
            parent_id=current_id,
            child_id=selected_id,
            debug_data=debug_data,
            debugging_context=debugging_context,
            root_id=root_id,
            llm_runtime=llm_runtime,
            enable_llm=enable_llm,
        )
        specification = Specification.from_dict(expansion_result["expanded_specification"])
        oracle_result = self.oracle_inferer.infer(selected, specification, debugging_context)
        oracle_result = self._oracle_with_llm_apply(
            oracle_result=oracle_result,
            specification=specification,
            selected=selected,
            selected_id=selected_id,
            debugging_context=debugging_context,
            debug_data=debug_data,
            nodes=nodes,
            llm_runtime=llm_runtime,
            enable_llm=enable_llm,
        )
        oracle = Oracle(**oracle_result["oracle"])
        observed = self._observed_state(debug_data, selected)
        consistency_result = self.consistency_checker.check_with_report(
            observed_state=observed,
            oracle=oracle,
            specification=specification,
            node=selected,
            debugging_context=debugging_context,
        )
        consistency_messages = self.prompt_builder.build(
            "consistency_checking.txt",
            self.prompt_builder.consistency_payload(
                specification,
                selected,
                consistency_result,
                debugging_context,
                debug_data=debug_data,
                nodes=nodes,
            ),
        ) if self.prompt_builder else None
        if llm_runtime is None:
            raise RuntimeError("Consistency Checking requires LLMRuntime")
        hook, consistency_result = llm_runtime.strict_json_apply(
            phase="Consistency Checking",
            prompt_name="consistency_checking.txt",
            messages=consistency_messages or [],
            metadata={"node_id": selected_id, "strict": True},
            max_attempts=3,
            apply_fn=lambda parsed: self.consistency_checker.apply_llm_consistency(
                consistency_result,
                parsed,
            ),
        )
        consistency_result["llm_hook"] = hook
        # DISABLED_NON_LLM: retained for recovery.
        # consistency_result["llm_hook"] = self._llm_hook(
        #     llm_runtime=llm_runtime,
        #     phase="Consistency Checking",
        #     prompt_name="consistency_checking.txt",
        #     node_id=selected_id,
        #     payload=consistency_result,
        #     messages=consistency_messages,
        #     enable_llm=False,
        # )
        # consistency_result["llm_applied"] = False
        consistency = ConsistencyResult(**consistency_result["result"])
        self._update_flags(nodes, root_id, selected_id, consistency)
        debugging_context.append(
            {
                "current_method": selected.method_name,
                "current_node": selected.node_id,
                "consistent": consistency.status == "consistent",
                "current_debugging_summary": consistency_result["current_debugging_summary"],
            }
        )
        update_result = self._update_result(
            nodes,
            root_id,
            selected_id,
            consistency,
        )

        steps = [
            self._step(
                phase="Partition",
                node_id=current_id,
                detail=partition_step_detail,
                output={
                    "candidate_children": list(nodes[current_id].children),
                    "partition": pre_partition_result,
                    "tree_order": preorder(nodes, root_id),
                },
            ),
            self._step(
                phase="Selection",
                node_id=selected_id,
                detail="Select the most suspicious eligible child before expanding the Specification.",
                output=selection_result,
            ),
            self._step(
                phase="Selected Child Specification Expansion",
                node_id=selected_id,
                detail="Expand the Specification for the selected child before Oracle and Consistency.",
                output={
                    "spec_id": specification.id,
                    "insert_position": selected_id,
                    "requirements": specification.requirements,
                    "patches": expansion_result["patches"],
                },
            ),
            self._step(
                phase="Oracle Inference",
                node_id=selected_id,
                detail="Infer a deterministic bootstrap oracle without calling an LLM.",
                output=oracle_result,
            ),
            self._step(
                phase="Consistency Checking",
                node_id=selected_id,
                detail="Apply LLM consistency checking to the selected node.",
                output=consistency_result,
            ),
            self._step(
                phase="Update",
                node_id=selected_id,
                detail="Mark the selected node and decide the next navigation action.",
                output=update_result,
            ),
        ]

        return {
            "round_index": round_index,
            "current_node_id": current_id,
            "current_node": current.to_dict(),
            "root_node_id": root_id,
            "selected_node_id": selected_id,
            "steps": steps,
            "expanded_specification": expansion_result["expanded_specification"],
            "specification_patches": expansion_result["patches"],
            "selection_result": selection_result,
            "oracle_result": oracle_result,
            "consistency_result": consistency_result,
            "debugging_context": [dict(entry) for entry in debugging_context],
            "update_result": update_result,
        }

    def _should_return_directly_to_selection(self, update_result: Dict[str, Any]) -> bool:
        return update_result.get("navigation") == "return_to_selection"

    def _skipped_partition_result(self, node_id: str, reason: str) -> Dict[str, Any]:
        return {
            "phase": "Partition",
            "node_id": node_id,
            "llm_applied": False,
            "skipped": True,
            "reason": reason,
            "decision": {
                "case": "reuse_existing_children",
                "reason": reason,
                "blocks": [],
            },
        }

    def _round_if_no_unvisited_children(
        self,
        round_index: int,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
        partition_result: Dict[str, Any],
        partition_step_detail: str,
    ) -> Dict[str, Any] | None:
        if self._eligible_children(nodes, current_id):
            return None
        if self._has_method_call_children(nodes, current_id) or not nodes[current_id].children:
            selection_result = {
                "phase": "Selection",
                "parent_node_id": current_id,
                "selected_node_id": current_id,
                "selection_type": "root_cause",
                "reason": (
                    "No unvisited child remains; select Root Cause at the current node."
                ),
                "llm_applied": False,
                "forced_by_policy": True,
            }
            return self._selection_root_cause_round(
                round_index=round_index,
                nodes=nodes,
                root_id=root_id,
                current_id=current_id,
                specification=specification,
                partition_result=partition_result,
                partition_step_detail=partition_step_detail,
                selection_result=selection_result,
                debugging_context=debugging_context,
            )
        return self._current_consistent_round(
            round_index=round_index,
            nodes=nodes,
            root_id=root_id,
            current_id=current_id,
            specification=specification,
            partition_result=partition_result,
            partition_step_detail=partition_step_detail,
            debugging_context=debugging_context,
        )

    def _selection_root_cause_round(
        self,
        round_index: int,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        partition_result: Dict[str, Any],
        partition_step_detail: str,
        selection_result: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        nodes[current_id].flag = 1
        summary = selection_result.get(
            "reason",
            "Selection chose Root Cause at the current node.",
        )
        debugging_context.append(
            {
                "current_method": nodes[current_id].method_name,
                "current_node": current_id,
                "consistent": False,
                "current_debugging_summary": summary,
            }
        )
        update_result = {
            "selected_node_id": current_id,
            "selected_node_flag": 1,
            "consistency_status": "root_cause_selected",
            "navigation": "finalize",
            "next_current_node_id": current_id,
            "stop": True,
            "stop_reason": "root_cause_selected",
        }
        steps = [
            self._step(
                phase="Partition",
                node_id=current_id,
                detail=partition_step_detail,
                output={
                    "candidate_children": list(nodes[current_id].children),
                    "partition": partition_result,
                    "tree_order": preorder(nodes, root_id),
                },
            ),
            self._step(
                phase="Selection",
                node_id=current_id,
                detail="Selection stopped at the current node via the Root Cause option.",
                output=selection_result,
            ),
            self._step(
                phase="Update",
                node_id=current_id,
                detail="Stop at the current node because Selection chose Root Cause.",
                output=update_result,
            ),
        ]
        return {
            "round_index": round_index,
            "current_node_id": current_id,
            "current_node": nodes[current_id].to_dict(),
            "root_node_id": root_id,
            "selected_node_id": current_id,
            "steps": steps,
            "expanded_specification": specification.to_dict(),
            "specification_patches": [],
            "selection_result": selection_result,
            "oracle_result": {
                "phase": "Oracle Inference",
                "node_id": current_id,
                "oracle": {
                    "target": "root_cause",
                    "expected": "fault localized at current node",
                    "analysis": summary,
                    "source_spec_id": specification.id,
                },
                "llm_applied": False,
            },
            "consistency_result": {
                "result": {
                    "target": "root_cause",
                    "observed": "root_cause_selected",
                    "expected": "fault localized at current node",
                    "status": "inconsistent",
                    "method": "selection_decision",
                    "reason": summary,
                },
                "current_debugging_summary": summary,
                "llm_applied": False,
            },
            "debugging_context": [dict(entry) for entry in debugging_context],
            "update_result": update_result,
        }

    def _current_consistent_round(
        self,
        round_index: int,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        partition_result: Dict[str, Any],
        partition_step_detail: str,
        debugging_context: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        nodes[current_id].flag = 2
        reason = (
            "All child candidates have already been checked without selecting Root Cause; "
            "mark the current non-call-relation node as consistent and return to its parent."
        )
        debugging_context.append(
            {
                "current_method": nodes[current_id].method_name,
                "current_node": current_id,
                "consistent": True,
                "current_debugging_summary": reason,
            }
        )
        restart = self._restart_selection_target(
            nodes,
            root_id,
            current_id,
            deferred_node_id=None,
        )
        update_result = {
            "selected_node_id": current_id,
            "selected_node_flag": 2,
            "consistency_status": "consistent",
            "navigation": restart["navigation"],
            "next_current_node_id": restart["next_current_node_id"],
            "stop": restart["stop"],
            "stop_reason": restart["stop_reason"],
            "selected_node_type": nodes[current_id].type,
            "selected_node_children": list(nodes[current_id].children),
            "parent_node_id": nodes[current_id].parent,
            "eligible_children_at_next": self._eligible_children(nodes, restart["next_current_node_id"]),
            "deferred_node_id": None,
        }
        selection_result = {
            "phase": "Selection",
            "parent_node_id": current_id,
            "selected_node_id": current_id,
            "selection_type": "current_consistent",
            "reason": reason,
            "llm_applied": False,
            "forced_by_policy": True,
        }
        steps = [
            self._step(
                phase="Partition",
                node_id=current_id,
                detail=partition_step_detail,
                output={
                    "candidate_children": list(nodes[current_id].children),
                    "partition": partition_result,
                    "tree_order": preorder(nodes, root_id),
                },
            ),
            self._step(
                phase="Selection",
                node_id=current_id,
                detail="No unvisited non-call child remains; mark the current node consistent.",
                output=selection_result,
            ),
            self._step(
                phase="Update",
                node_id=current_id,
                detail="Return to the nearest ancestor with an unvisited candidate.",
                output=update_result,
            ),
        ]
        return {
            "round_index": round_index,
            "current_node_id": current_id,
            "current_node": nodes[current_id].to_dict(),
            "root_node_id": root_id,
            "selected_node_id": current_id,
            "steps": steps,
            "expanded_specification": specification.to_dict(),
            "specification_patches": [],
            "selection_result": selection_result,
            "oracle_result": {
                "phase": "Oracle Inference",
                "node_id": current_id,
                "oracle": {
                    "target": "current_node",
                    "expected": "no remaining unvisited inconsistent child",
                    "analysis": reason,
                    "source_spec_id": specification.id,
                },
                "llm_applied": False,
            },
            "consistency_result": {
                "result": {
                    "target": "current_node",
                    "observed": "all_children_exhausted",
                    "expected": "return to parent after non-call child exhaustion",
                    "status": "consistent",
                    "method": "selection_exhaustion",
                    "reason": reason,
                },
                "current_debugging_summary": reason,
                "llm_applied": False,
            },
            "debugging_context": [dict(entry) for entry in debugging_context],
            "update_result": update_result,
        }

    def _has_method_call_children(self, nodes: Dict[str, BlockTreeNode], node_id: str) -> bool:
        return any(
            child_id in nodes and nodes[child_id].type == "method"
            for child_id in nodes[node_id].children
        )

    def _limit_round(
        self,
        round_index: int,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        current_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
        limit_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        nodes[current_id].flag = 1
        reason = limit_result.get("reason", "Debugging stopped because a scale limit was reached.")
        debugging_context.append(
            {
                "current_method": nodes[current_id].method_name,
                "current_node": current_id,
                "consistent": False,
                "current_debugging_summary": reason,
            }
        )
        update_result = {
            "selected_node_id": current_id,
            "selected_node_flag": nodes[current_id].flag,
            "consistency_status": "scale_limit_reached",
            "navigation": "finalize_scale_limit",
            "next_current_node_id": current_id,
            "stop": True,
            "stop_reason": limit_result.get("stop_reason", "scale_limit_reached"),
            "scale_limit": limit_result,
        }
        steps = [
            self._step(
                phase="Scale Limit",
                node_id=current_id,
                detail=reason,
                output=limit_result,
            ),
            self._step(
                phase="Update",
                node_id=current_id,
                detail="Stop debugging and finalize because the configured scale limit was reached.",
                output=update_result,
            ),
        ]
        return {
            "round_index": round_index,
            "current_node_id": current_id,
            "current_node": nodes[current_id].to_dict(),
            "root_node_id": root_id,
            "selected_node_id": current_id,
            "steps": steps,
            "expanded_specification": specification.to_dict(),
            "specification_patches": [],
            "selection_result": {
                "phase": "Selection",
                "parent_node_id": current_id,
                "selected_node_id": current_id,
                "reason": "Skipped because a scale limit was reached.",
                "llm_applied": False,
            },
            "oracle_result": {
                "phase": "Oracle Inference",
                "node_id": current_id,
                "oracle": {
                    "target": "scale_limit",
                    "expected": "finalize at current node",
                    "analysis": reason,
                    "source_spec_id": specification.id,
                },
                "llm_applied": False,
            },
            "consistency_result": {
                "result": {
                    "target": "scale_limit",
                    "observed": "scale_limit_reached",
                    "expected": "finalize at current node",
                    "status": "inconsistent",
                    "method": "scale_limit",
                    "reason": reason,
                },
                "current_debugging_summary": reason,
                "llm_applied": False,
            },
            "debugging_context": [dict(entry) for entry in debugging_context],
            "update_result": update_result,
        }

    def _llm_hook(
        self,
        llm_runtime: LLMRuntime | None,
        phase: str,
        prompt_name: str,
        node_id: str,
        payload: Dict[str, Any],
        messages: List[Dict[str, str]] | None = None,
        enable_llm: bool = False,
    ) -> Dict[str, Any]:
        hook_messages = messages or [
            {"role": "system", "content": f"DebugPilot phase: {phase}."},
            {"role": "user", "content": f"node_id={node_id}; prompt={prompt_name}; deterministic_payload_available=true"},
        ]
        metadata = {
            "node_id": node_id,
            "deterministic_result_keys": sorted(payload.keys()),
        }
        if llm_runtime is None:
            return {
                "phase": phase,
                "prompt_name": prompt_name,
                "messages": hook_messages,
                "metadata": metadata,
                "status": "runtime_not_configured",
            }
        if enable_llm:
            raise RuntimeError(f"{phase} requires a strict LLM apply path when enable_llm=True")
        return llm_runtime.hook(
            phase=phase,
            prompt_name=prompt_name,
            messages=hook_messages,
            metadata=metadata,
        )

    def _partition_with_llm_apply(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        node_id: str,
        specification: Specification,
        debugging_context: List[Dict[str, Any]],
        root_id: str,
        limit_state: Dict[str, Any] | None = None,
        llm_runtime: LLMRuntime | None = None,
        enable_llm: bool = True,
    ) -> Dict[str, Any]:
        partition_result = self.partitioner.partition_node(
            debug_data=debug_data,
            nodes=nodes,
            node_id=node_id,
            specification=specification,
            context=self._debugging_context(debug_data, debugging_context, root_id, node_id),
        )
        node = nodes[node_id]
        partition_result["scale_limits"] = self._partition_limit_snapshot(node, limit_state)
        messages = self.prompt_builder.build(
            "partition_decision.txt",
            self.prompt_builder.partition_payload(
                specification,
                node,
                partition_result,
                debugging_context,
                debug_data=debug_data,
                nodes=nodes,
            ),
        ) if self.prompt_builder else None
        # DISABLED_NON_LLM: retained for recovery.
        # if not enable_llm:
        #     partition_result["llm_hook"] = self._llm_hook(
        #         llm_runtime=llm_runtime,
        #         phase="Partition",
        #         prompt_name="partition_decision.txt",
        #         node_id=node_id,
        #         payload=partition_result,
        #         messages=messages,
        #         enable_llm=False,
        #     )
        #     partition_result["llm_applied"] = False
        #     return partition_result

        if llm_runtime is None:
            raise RuntimeError("Partition requires LLMRuntime")
        hook, applied = llm_runtime.strict_json_apply(
            phase="Partition",
            prompt_name="partition_decision.txt",
            messages=messages or [],
            metadata={"node_id": node_id, "strict": True},
            max_attempts=3,
            retry_with_error_feedback=True,
            apply_fn=lambda parsed: self._apply_partition_with_limits(
                debug_data=debug_data,
                nodes=nodes,
                node_id=node_id,
                parsed=parsed,
                limit_state=limit_state,
            ),
        )
        applied["llm_hook"] = hook
        applied["context"] = partition_result.get("context", "")
        applied["specification_id"] = specification.id
        self._record_partition_decision(nodes[node_id], applied, limit_state)
        return applied

    def _expand_selected_child_with_llm_apply(
        self,
        specification: Specification,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        child_id: str,
        debug_data: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        root_id: str,
        llm_runtime: LLMRuntime | None = None,
        enable_llm: bool = True,
    ) -> Dict[str, Any]:
        if child_id not in nodes[parent_id].children:
            raise ValueError(f"{child_id} is not a child of {parent_id}")
        if llm_runtime is None:
            raise RuntimeError("Specification Expansion requires LLMRuntime")

        parent = nodes[parent_id]
        child = nodes[child_id]
        child_result = self.spec_expander.expand_child(
            specification=specification,
            nodes=nodes,
            parent_id=parent_id,
            child_id=child_id,
            debug_data=debug_data,
            context=self._debugging_context(debug_data, debugging_context, root_id, child_id),
        )
        child_result["siblings"] = [
            nodes[sibling_id].to_dict()
            for sibling_id in parent.children
        ]
        messages = self.prompt_builder.build(
            "specification_expansion.txt",
            self.prompt_builder.specification_child_expansion_payload(
                specification,
                parent,
                child,
                child_result,
                debugging_context,
                debug_data=debug_data,
                nodes=nodes,
            ),
        ) if self.prompt_builder else None

        def apply_selected_patch(parsed: Dict[str, Any] | None) -> Dict[str, Any]:
            if not isinstance(parsed, dict):
                raise ValueError(f"Specification Expansion returned no valid JSON object for {child_id}")
            raw_patches = parsed.get("patches")
            if isinstance(raw_patches, list):
                if len(raw_patches) != 1:
                    raise ValueError(
                        f"Selected child Specification Expansion must return exactly one patch for {child_id}"
                    )
                parsed_patch = raw_patches[0]
            else:
                parsed_patch = parsed
            applied = self.spec_expander.apply_llm_patch(
                specification=specification,
                nodes=nodes,
                parent_id=parent_id,
                parsed=parsed_patch,
            )
            patch = applied["patches"][0]
            if patch["source_node_id"] != child_id:
                raise ValueError(
                    f"Selected child Specification Expansion returned patch for {patch['source_node_id']}, "
                    f"expected {child_id}"
                )
            return applied

        hook, expansion_result = llm_runtime.strict_json_apply(
            phase="Specification Expansion",
            prompt_name="specification_expansion.txt",
            messages=messages or [],
            metadata={"parent_id": parent_id, "child_id": child_id, "strict": True},
            max_attempts=3,
            apply_fn=apply_selected_patch,
        )
        expansion_result["llm_hook"] = hook
        return {
            "expanded_specification": expansion_result["expanded_specification"],
            "patches": expansion_result["patches"],
            "llm_applied": True,
        }

    def _oracle_with_llm_apply(
        self,
        oracle_result: Dict[str, Any],
        specification: Specification,
        selected: BlockTreeNode,
        selected_id: str,
        debugging_context: List[Dict[str, Any]],
        debug_data: Dict[str, Any] | None = None,
        nodes: Dict[str, BlockTreeNode] | None = None,
        llm_runtime: LLMRuntime | None = None,
        enable_llm: bool = True,
    ) -> Dict[str, Any]:
        messages = self.prompt_builder.build(
            "oracle_inference.txt",
            self.prompt_builder.oracle_payload(
                specification,
                selected,
                oracle_result,
                debugging_context,
                debug_data=debug_data,
                nodes=nodes,
            ),
        ) if self.prompt_builder else None
        # DISABLED_NON_LLM: retained for recovery.
        # if not enable_llm:
        #     oracle_result["llm_hook"] = self._llm_hook(
        #         llm_runtime=llm_runtime,
        #         phase="Oracle Inference",
        #         prompt_name="oracle_inference.txt",
        #         node_id=selected_id,
        #         payload=oracle_result,
        #         messages=messages,
        #         enable_llm=False,
        #     )
        #     oracle_result["llm_applied"] = False
        #     return oracle_result

        if llm_runtime is None:
            raise RuntimeError("Oracle Inference requires LLMRuntime")
        hook, applied = llm_runtime.strict_json_apply(
            phase="Oracle Inference",
            prompt_name="oracle_inference.txt",
            messages=messages or [],
            metadata={"node_id": selected_id, "strict": True},
            max_attempts=3,
            apply_fn=lambda parsed: self.oracle_inferer.apply_llm_oracle(
                oracle_result,
                parsed,
                specification,
            ),
        )
        applied["llm_hook"] = hook
        return applied

    def _debugging_context(
        self,
        debug_data: Dict[str, Any],
        debugging_context: List[Dict[str, Any]],
        root_id: str,
        selected_id: str,
    ) -> str:
        return (
            f"root={root_id}; selected={selected_id}; "
            f"history_entries={len(debugging_context)}; "
            f"failure={debug_data['start_info'].get('test_failure', '')}"
        )

    def _record_method_view(
        self,
        nodes: Dict[str, BlockTreeNode],
        node_id: str,
        limit_state: Dict[str, Any],
    ) -> Dict[str, Any] | None:
        node = nodes[node_id]
        if node.type != "method":
            return None
        viewed = limit_state.setdefault("viewed_method_nodes", [])
        if node_id in viewed:
            return None
        if len(viewed) >= self.max_method_nodes:
            return {
                "scale_limit_stop": True,
                "limit_type": "method_node_view",
                "stop_reason": "method_node_limit_reached",
                "node_id": node_id,
                "method_name": node.method_name,
                "max_method_nodes": self.max_method_nodes,
                "viewed_method_nodes": list(viewed),
                "attempted_method_node": node.to_dict(),
                "reason": (
                    f"Stop before viewing the 11th method node: {node_id} "
                    f"({node.method_name})."
                ),
            }
        viewed.append(node_id)
        return None

    def _record_partition_decision(
        self,
        node: BlockTreeNode,
        partition_result: Dict[str, Any],
        limit_state: Dict[str, Any] | None,
    ) -> None:
        if limit_state is None or node.type != "method":
            return
        decision = partition_result.get("decision", {})
        case = decision.get("case") if isinstance(decision, dict) else ""
        if case == "sequential_semantic_blocks":
            counter_key = "sequential"
        elif case == "loop_partition":
            counter_key = "loop"
        else:
            return

        counts_by_method = limit_state.setdefault("method_partition_counts", {})
        method_counts = counts_by_method.setdefault(
            node.method_name,
            {"sequential": 0, "loop": 0},
        )
        method_counts[counter_key] += 1
        partition_result["scale_limits"] = {
            "method_name": node.method_name,
            "counts_after_partition": dict(method_counts),
            "limits": {
                "sequential": self.max_sequential_partitions_per_method,
                "loop": self.max_loop_partitions_per_method,
            },
        }
        return None

    def _apply_partition_with_limits(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        node_id: str,
        parsed: Dict[str, Any],
        limit_state: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        node = nodes[node_id]
        case = parsed.get("case") if isinstance(parsed, dict) else None
        if case == "root_cause_found":
            reason = (
                "Partition no longer performs root-cause checking. Treat the old "
                "root_cause_found answer as call_relation_only and let Selection decide "
                "whether to stop at the current node."
            )
            applied = self.partitioner.apply_llm_partition(
                debug_data=debug_data,
                nodes=nodes,
                node_id=node_id,
                parsed={
                    "case": "call_relation_only",
                    "reason": reason,
                    "blocks": [],
                },
            )
            applied["root_cause_case_override"] = {
                "original_case": case,
                "forced_case": "call_relation_only",
                "reason": reason,
            }
            return applied
        if case in {"sequential_semantic_blocks", "loop_partition"}:
            counter_key = "sequential" if case == "sequential_semantic_blocks" else "loop"
            max_allowed = (
                self.max_sequential_partitions_per_method
                if counter_key == "sequential"
                else self.max_loop_partitions_per_method
            )
            counts = self._method_partition_counts(node, limit_state)
            if counts[counter_key] >= max_allowed:
                reason = (
                    f"LLM suggested {case}, but method {node.method_name} already reached "
                    f"the {counter_key} partition limit ({counts[counter_key]}/{max_allowed}); "
                    "force call_relation_only and continue selection."
                )
                applied = self.partitioner.apply_llm_partition(
                    debug_data=debug_data,
                    nodes=nodes,
                    node_id=node_id,
                    parsed={
                        "case": "call_relation_only",
                        "reason": reason,
                        "blocks": [],
                    },
                )
                applied["limit_override"] = {
                    "original_case": case,
                    "forced_case": "call_relation_only",
                    "counter_key": counter_key,
                    "max_allowed": max_allowed,
                    "counts": dict(counts),
                    "reason": reason,
                }
                return applied
        return self.partitioner.apply_llm_partition(
            debug_data=debug_data,
            nodes=nodes,
            node_id=node_id,
            parsed=parsed,
        )

    def _should_force_test_call_relation(
        self,
        debug_data: Dict[str, Any],
        node: BlockTreeNode,
    ) -> bool:
        if not node.children:
            return False
        test_unit = debug_data.get("start_info", {}).get("test_unit", "")
        return bool(test_unit) and node.method_name == test_unit

    def _partition_limit_snapshot(
        self,
        node: BlockTreeNode,
        limit_state: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        counts = self._method_partition_counts(node, limit_state)
        return {
            "method_name": node.method_name,
            "counts_before_partition": counts,
            "limits": {
                "sequential": self.max_sequential_partitions_per_method,
                "loop": self.max_loop_partitions_per_method,
            },
            "method_node_limit": {
                "viewed": list((limit_state or {}).get("viewed_method_nodes", [])),
                "max": self.max_method_nodes,
            },
        }

    def _method_partition_counts(
        self,
        node: BlockTreeNode,
        limit_state: Dict[str, Any] | None,
    ) -> Dict[str, int]:
        if limit_state is None or node.type != "method":
            return {"sequential": 0, "loop": 0}
        counts_by_method = limit_state.setdefault("method_partition_counts", {})
        method_counts = counts_by_method.setdefault(
            node.method_name,
            {"sequential": 0, "loop": 0},
        )
        return {
            "sequential": int(method_counts.get("sequential", 0)),
            "loop": int(method_counts.get("loop", 0)),
        }

    def _observed_state(self, debug_data: Dict[str, Any], node: BlockTreeNode) -> Dict[str, Any]:
        return {
            "top_level": debug_data["start_info"].get("test_failure", ""),
            "method_name": node.method_name,
            "trace_range": node.trace_range,
            "outputs": node.io.get("consistency_outputs", {}),
        }

    def _prepare_node_io(self, debug_data: Dict[str, Any], node: BlockTreeNode) -> None:
        if node.io:
            return
        node.io = self.io_extractor.extract_for_node(debug_data, node)

    def _prepare_children_io(
        self,
        debug_data: Dict[str, Any],
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
    ) -> None:
        for child_id in nodes[parent_id].children:
            self._prepare_node_io(debug_data, nodes[child_id])

    def _update_flags(
        self,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        selected_id: str,
        consistency: ConsistencyResult,
    ) -> None:
        nodes[root_id].flag = 1
        if consistency.status == "inconsistent":
            nodes[selected_id].flag = 1
        elif consistency.status == "consistent":
            nodes[selected_id].flag = 2
        else:
            nodes[selected_id].flag = 3

    def _update_result(
        self,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        selected_id: str,
        consistency: ConsistencyResult,
    ) -> Dict[str, Any]:
        selected = nodes[selected_id]
        selected_flag = nodes[selected_id].flag

        if selected_flag == 1:
            if not selected.children:
                navigation = "finalize_fault_related_leaf"
                next_current_node_id = selected_id
                stop = True
                stop_reason = (
                    "loop_fault_related_leaf"
                    if selected.type == "loop_block"
                    else "fault_related_leaf"
                )
            else:
                navigation = self._descend_navigation(selected)
                next_current_node_id = selected_id
                stop = False
                stop_reason = "descend"
        elif selected_flag == 2:
            restart = self._restart_selection_target(nodes, root_id, selected_id, deferred_node_id=None)
            navigation = restart["navigation"]
            next_current_node_id = restart["next_current_node_id"]
            stop = restart["stop"]
            stop_reason = restart["stop_reason"]
        else:
            restart = self._restart_selection_target(nodes, root_id, selected_id, deferred_node_id=selected_id)
            navigation = restart["navigation"]
            next_current_node_id = restart["next_current_node_id"]
            stop = restart["stop"]
            stop_reason = restart["stop_reason"]

        eligible_parent = nodes.get(next_current_node_id)
        return {
            "selected_node_id": selected_id,
            "selected_node_flag": selected_flag,
            "consistency_status": consistency.status,
            "navigation": navigation,
            "next_current_node_id": next_current_node_id,
            "stop": stop,
            "stop_reason": stop_reason,
            "selected_node_type": selected.type,
            "selected_node_children": list(selected.children),
            "parent_node_id": selected.parent,
            "eligible_children_at_next": self._eligible_children(nodes, next_current_node_id)
            if eligible_parent is not None
            else [],
            "deferred_node_id": selected_id if selected_flag == 3 else None,
        }

    def _descend_navigation(self, selected: BlockTreeNode) -> str:
        if selected.type == "loop_block":
            return "descend_loop_iteration"
        return "move_to_child"

    def _restart_selection_target(
        self,
        nodes: Dict[str, BlockTreeNode],
        root_id: str,
        selected_id: str,
        deferred_node_id: str | None,
    ) -> Dict[str, Any]:
        selected = nodes[selected_id]
        parent_id = selected.parent or root_id
        nearest = self._nearest_ancestor_with_eligible(
            nodes,
            start_node_id=parent_id,
            root_id=root_id,
            deferred_node_id=deferred_node_id,
            allow_deferred=False,
        )
        deferred_only = False
        if nearest is None and deferred_node_id is not None:
            nearest = self._nearest_ancestor_with_eligible(
                nodes,
                start_node_id=parent_id,
                root_id=root_id,
                deferred_node_id=deferred_node_id,
                allow_deferred=True,
            )
            deferred_only = nearest is not None

        if nearest is None:
            return {
                "navigation": "finalize_no_eligible_candidate",
                "next_current_node_id": selected_id,
                "stop": True,
                "stop_reason": "no_eligible_ancestor",
            }

        if deferred_node_id is not None:
            navigation = "defer_unknown_and_return_to_selection"
            stop_reason = "continue_selection"
        else:
            navigation = "return_to_selection" if nearest == parent_id else "ascend_to_selection"
            stop_reason = "continue_selection" if nearest == parent_id else "ascend_after_sibling_exhaustion"

        return {
            "navigation": navigation,
            "next_current_node_id": nearest,
            "stop": False,
            "stop_reason": stop_reason,
        }

    def _nearest_ancestor_with_eligible(
        self,
        nodes: Dict[str, BlockTreeNode],
        start_node_id: str,
        root_id: str,
        deferred_node_id: str | None,
        allow_deferred: bool,
    ) -> str | None:
        current_id: str | None = start_node_id if start_node_id in nodes else root_id
        visited = set()
        while current_id and current_id in nodes and current_id not in visited:
            visited.add(current_id)
            eligible = self._eligible_children(
                nodes,
                current_id,
                deferred_node_id=deferred_node_id,
                allow_deferred=allow_deferred,
            )
            if eligible:
                return current_id
            if current_id == root_id:
                break
            current_id = nodes[current_id].parent
        return None

    def _eligible_children(
        self,
        nodes: Dict[str, BlockTreeNode],
        parent_id: str,
        deferred_node_id: str | None = None,
        allow_deferred: bool = True,
    ) -> List[str]:
        parent = nodes.get(parent_id)
        if parent is None:
            return []
        eligible = []
        for child_id in parent.children:
            if child_id == deferred_node_id and not allow_deferred:
                continue
            if nodes[child_id].flag == 0:
                eligible.append(child_id)
        eligible.sort(key=lambda child_id: nodes[child_id].sibling_index)
        return eligible

    def _step(self, phase: str, node_id: str, detail: str, output: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "phase": phase,
            "node_id": node_id,
            "detail": detail,
            "output": output,
        }
