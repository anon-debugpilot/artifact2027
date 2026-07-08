from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict

from .block_tree import BlockTreeBuilder
from .data_loader import load_debug_data, write_json
from .debug_loop import DebugLoop
from .engine import DebugPilotV2
from .llm_runtime import LLMRuntime
from .models import Specification
from .prompt_builder_v3 import PromptBuilderV3
from .query_budget import QueryBudget
from .spec_builder import SpecificationBuilder


class DebugPilotV3(DebugPilotV2):
    def __init__(
        self,
        root: Path,
        max_queries: int | None = None,
        model: str = "gpt-5.4",
        enable_llm: bool = True,
        top_records: int = 5,
    ) -> None:
        if not enable_llm:
            raise RuntimeError("DebugPilot_new v3 currently requires the LLM flow.")
        self.root = root
        self.enable_llm = True
        self.budget = QueryBudget(max_queries=max_queries)
        self.llm_runtime = LLMRuntime(root=root, budget=self.budget)
        self.llm_runtime.client.config.model = model
        self.prompt_builder = PromptBuilderV3(root, top_records=top_records)
        self.block_tree_builder = BlockTreeBuilder()
        self.spec_builder = SpecificationBuilder()
        self.debug_loop = DebugLoop(root=root)
        self.debug_loop.prompt_builder = self.prompt_builder

    def bootstrap(self, project_id: str, bug_id: str) -> Dict[str, Any]:
        started = time.time()
        output_dir = self.root / "result_v3" / f"{project_id}_{bug_id}"
        self._reset_v3_bug_output_dir(output_dir)
        input_manifest_path = output_dir / "input_manifest.json"
        spec_backup_path = output_dir / "specification_s0.json"
        debug_plan_path = output_dir / "debugging_framework_plan.json"
        query_log_path = output_dir / "query_log.json"
        run_summary_path = output_dir / "run_summary.json"
        artifact_paths = {
            "input_manifest": str(input_manifest_path),
            "specification_s0": str(spec_backup_path),
            "debugging_framework_plan": str(debug_plan_path),
            "query_log": str(query_log_path),
            "run_summary": str(run_summary_path),
        }
        try:
            debug_data = load_debug_data(self.root, project_id, bug_id)
            write_json(input_manifest_path, debug_data["input_manifest"])
            nodes, root_id = self.block_tree_builder.build_method_tree(debug_data)
            initial_spec = self.spec_builder.build_initial(debug_data, root_id)
            spec_builder_hook = self._spec_builder_hook(debug_data, root_id, initial_spec)
            initial_spec = Specification.from_dict(spec_builder_hook.get("applied_specification", {}))
            spec_builder_hook["llm_applied"] = True
            debug_framework_plan = self.debug_loop.run_framework(
                debug_data,
                nodes,
                root_id,
                initial_spec,
                llm_runtime=self.llm_runtime,
                enable_llm=self.enable_llm,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            self.llm_runtime.write_log(query_log_path)
            elapsed_seconds = round(time.time() - started, 6)
            usage = self.llm_runtime.usage_summary()
            run_summary = {
                "project_id": project_id,
                "bug_id": bug_id,
                "version": "v3-reliable-api-success",
                "model": self.llm_runtime.config.model,
                "status": "failed_before_framework_finalization",
                "elapsed_seconds": elapsed_seconds,
                "query_budget": self.budget.to_dict(),
                "usage": usage,
                "artifact_paths": artifact_paths,
                "final_fault": {},
                "stop_reason": "failed_before_framework_finalization",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
            write_json(run_summary_path, run_summary)
            return {
                "status": "failed",
                "artifact": str(run_summary_path),
                "run_summary_path": str(run_summary_path),
                "run_summary": run_summary,
            }
        write_json(
            spec_backup_path,
            {
                "specification": initial_spec.to_dict(),
                "specification_builder_hook": spec_builder_hook,
            },
        )
        self.llm_runtime.write_log(query_log_path)
        write_json(debug_plan_path, debug_framework_plan)
        elapsed_seconds = round(time.time() - started, 6)
        usage = self.llm_runtime.usage_summary()
        run_summary = {
            "project_id": project_id,
            "bug_id": bug_id,
            "version": "v3-reliable-api-success",
            "model": self.llm_runtime.config.model,
            "elapsed_seconds": elapsed_seconds,
            "query_budget": self.budget.to_dict(),
            "usage": usage,
            "artifact_paths": artifact_paths,
            "final_fault": debug_framework_plan["final_result"]["final_fault"],
            "stop_reason": debug_framework_plan["final_result"].get("stop_reason", ""),
        }
        write_json(run_summary_path, run_summary)
        return {
            "status": "ok",
            "artifact": str(run_summary_path),
            "run_summary_path": str(run_summary_path),
            "run_summary": run_summary,
        }

    def _reset_v3_bug_output_dir(self, output_dir: Path) -> None:
        result_root = (self.root / "result_v3").resolve()
        resolved = output_dir.resolve()
        if resolved.parent != result_root:
            raise ValueError(f"Refuse to clear output outside result_v3: {resolved}")
        if resolved.name == "_batch" or "_" not in resolved.name:
            raise ValueError(f"Refuse to clear non-bug output directory: {resolved}")
        if resolved.exists():
            shutil.rmtree(resolved)
        resolved.mkdir(parents=True, exist_ok=True)
