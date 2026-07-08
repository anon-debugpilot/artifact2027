from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from core.data_loader import REQUIRED_BENCHMARK_FILES, write_json
from core.engine_v3 import DebugPilotV3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DebugPilot v3 batch runner")
    parser.add_argument(
        "scope",
        nargs="?",
        default="all",
        help="Batch scope: all, project name such as Chart, or exact bug key such as Chart_1.",
    )
    parser.add_argument("--bug-list", default=None)
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--top-records", type=int, default=5)
    parser.add_argument("--output-name", default="batch_summary")
    parser.add_argument(
        "--cleanup-reliable-api-traces",
        action="store_true",
        help="Remove benchmark/<bug>/reliable_api_traces after each bug finishes. relevant_api_success.json is kept.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    bugs = select_bugs(root=root, scope=args.scope, bug_list=args.bug_list)
    started = time.time()
    results = []
    for index, (project_id, bug_id) in enumerate(bugs, start=1):
        if not args.no_progress:
            print_progress(index=index, total=len(bugs), bug_key=f"{project_id}_{bug_id}", status="running")
        result = run_one(
            root=root,
            project_id=project_id,
            bug_id=bug_id,
            model=args.model,
            max_queries=args.max_queries if args.max_queries > 0 else None,
            top_records=args.top_records,
        )
        if args.cleanup_reliable_api_traces:
            result["reliable_api_trace_cleanup"] = cleanup_reliable_api_traces(root, project_id, bug_id)
        results.append(result)
        if not args.no_progress:
            print_progress(index=index, total=len(bugs), bug_key=f"{project_id}_{bug_id}", status=result["status"])
    if results and not args.no_progress:
        print()

    summary = {
        "version": "v3-reliable-api-success-batch",
        "scope": args.scope,
        "bug_list": args.bug_list or "",
        "model": args.model,
        "top_records": args.top_records,
        "max_queries": args.max_queries if args.max_queries > 0 else None,
        "cleanup_reliable_api_traces": args.cleanup_reliable_api_traces,
        "total": len(results),
        "success": sum(1 for item in results if item["status"] == "ok"),
        "failed": sum(1 for item in results if item["status"] != "ok"),
        "elapsed_seconds": round(time.time() - started, 6),
        "usage": aggregate_usage(results),
        "results": results,
    }
    output_dir = root / "result_v3" / "_batch"
    write_json(output_dir / f"{args.output_name}.json", summary)
    write_csv(output_dir / f"{args.output_name}.csv", results)
    print("batch_status: ok")
    print(f"total: {summary['total']}")
    print(f"success: {summary['success']}")
    print(f"failed: {summary['failed']}")
    print(f"tokens: {summary['usage']['total_tokens']}")
    print(f"cost_usd: {summary['usage']['cost_usd']}")
    print(f"artifact: {output_dir / (args.output_name + '.json')}")


def select_bugs(root: Path, scope: str, bug_list: str | None) -> List[Tuple[str, str]]:
    if bug_list:
        return load_bug_list(root / bug_list)
    return discover_benchmark_bugs(root / "benchmark", scope)


def discover_benchmark_bugs(benchmark_dir: Path, scope: str = "all") -> List[Tuple[str, str]]:
    if not benchmark_dir.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {benchmark_dir}")
    normalized_scope = (scope or "all").strip()
    exact_bug_key = normalized_scope if "_" in normalized_scope and normalized_scope.lower() != "all" else ""
    project_filter = "" if normalized_scope.lower() in {"all", "*"} or exact_bug_key else normalized_scope

    bugs: List[Tuple[str, str]] = []
    for item in sorted(benchmark_dir.iterdir(), key=lambda path: path.name):
        if not item.is_dir() or "_" not in item.name:
            continue
        if exact_bug_key and item.name != exact_bug_key:
            continue
        project_id, bug_id = item.name.rsplit("_", 1)
        if project_filter and project_id != project_filter:
            continue
        if all((item / name).exists() for name in REQUIRED_BENCHMARK_FILES):
            bugs.append((project_id, bug_id))
    if not bugs:
        raise ValueError(f"No benchmark data matched scope: {scope}")
    return bugs


def load_bug_list(path: Path) -> List[Tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Bug list not found: {path}")
    bugs: List[Tuple[str, str]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        normalized = line.replace(",", " ").replace("_", " ")
        parts = [part for part in normalized.split() if part]
        if len(parts) != 2:
            raise ValueError(f"Invalid bug list line {line_no}: {raw_line}")
        bugs.append((parts[0], parts[1]))
    return bugs


def cleanup_reliable_api_traces(root: Path, project_id: str, bug_id: str) -> Dict[str, Any]:
    bug_key = f"{project_id}_{bug_id}"
    benchmark_root = (root / "benchmark").resolve()
    trace_dir = (benchmark_root / bug_key / "reliable_api_traces").resolve()
    if trace_dir.parent != (benchmark_root / bug_key).resolve() or trace_dir.name != "reliable_api_traces":
        raise ValueError(f"Refuse to clean unexpected reliable API trace directory: {trace_dir}")
    if not trace_dir.exists():
        return {"enabled": True, "removed": False, "path": str(trace_dir), "reason": "not_found"}
    shutil.rmtree(trace_dir)
    return {"enabled": True, "removed": True, "path": str(trace_dir), "reason": "removed"}


def run_one(root: Path, project_id: str, bug_id: str, model: str, max_queries: int | None, top_records: int) -> Dict[str, Any]:
    bug_key = f"{project_id}_{bug_id}"
    started = time.time()
    try:
        engine = DebugPilotV3(
            root=root,
            max_queries=max_queries,
            model=model,
            enable_llm=True,
            top_records=top_records,
        )
        result = engine.bootstrap(project_id, bug_id)
        run_summary = result["run_summary"]
        final_fault = run_summary.get("final_fault", {})
        usage = run_summary["usage"]
        status = result.get("status", "ok")
        if status == "ok" and not final_fault.get("method_name"):
            status = "failed"
        error = run_summary.get("error", "")
        return {
            "bug_key": bug_key,
            "project_id": project_id,
            "bug_id": bug_id,
            "status": status,
            "artifact": result["artifact"],
            "run_summary_path": result["run_summary_path"],
            "top1_method": final_fault.get("method_name", ""),
            "top1_line": final_fault.get("line"),
            "top1_node_id": final_fault.get("node_id", ""),
            "stop_reason": run_summary.get("stop_reason", ""),
            "query_budget": run_summary["query_budget"],
            "elapsed_seconds": run_summary["elapsed_seconds"],
            "usage": usage,
            "error": json.dumps(error, ensure_ascii=False) if isinstance(error, dict) else str(error),
            "final_fault": final_fault,
        }
    except Exception as exc:
        return {
            "bug_key": bug_key,
            "project_id": project_id,
            "bug_id": bug_id,
            "status": "failed",
            "artifact": "",
            "run_summary_path": "",
            "top1_method": "",
            "top1_line": "",
            "top1_node_id": "",
            "stop_reason": "",
            "query_budget": {"max_queries": max_queries, "used_queries": None, "remaining": None},
            "elapsed_seconds": round(time.time() - started, 6),
            "usage": {
                "query_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            },
            "error": str(exc),
            "final_fault": {},
        }


def aggregate_usage(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    prompt_tokens = completion_tokens = total_tokens = query_count = 0
    cost_usd = 0.0
    for result in results:
        usage = result.get("usage", {})
        query_count += int(usage.get("query_count") or 0)
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        total_tokens += int(usage.get("total_tokens") or 0)
        cost_usd += float(usage.get("cost_usd") or 0.0)
    return {
        "query_count": query_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost_usd": round(cost_usd, 8),
    }


def write_csv(path: Path, results: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "bug_key",
        "project_id",
        "bug_id",
        "status",
        "top1_method",
        "top1_line",
        "top1_node_id",
        "stop_reason",
        "used_queries",
        "max_queries",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "elapsed_seconds",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in results:
            budget = result.get("query_budget", {})
            usage = result.get("usage", {})
            row = {
                **{field: result.get(field, "") for field in fields},
                "used_queries": budget.get("used_queries"),
                "max_queries": budget.get("max_queries"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "cost_usd": usage.get("cost_usd"),
            }
            writer.writerow(row)


def print_progress(index: int, total: int, bug_key: str, status: str) -> None:
    width = 24
    filled = int(width * index / total) if total else width
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {index}/{total} {bug_key} {status}", end="", flush=True)


if __name__ == "__main__":
    main()
