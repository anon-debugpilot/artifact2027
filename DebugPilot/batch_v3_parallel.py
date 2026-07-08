from __future__ import annotations

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from core.data_loader import write_json

from batch_v3 import aggregate_usage, run_one, select_bugs, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DebugPilot v3 parallel batch runner")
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
    parser.add_argument("--output-name", default="batch_v3_summary_parallel")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--cleanup-reliable-api-traces",
        action="store_true",
        help="Remove benchmark/<bug>/reliable_api_traces after each bug finishes. relevant_api_success.json is kept.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    root = Path(__file__).resolve().parent
    bugs = select_bugs(root=root, scope=args.scope, bug_list=args.bug_list)
    validate_unique_bugs(bugs)

    started = time.time()
    results = run_parallel(
        root=root,
        bugs=bugs,
        model=args.model,
        max_queries=args.max_queries if args.max_queries > 0 else None,
        top_records=args.top_records,
        workers=args.workers,
        cleanup_reliable_api_traces_enabled=args.cleanup_reliable_api_traces,
        show_progress=not args.no_progress,
    )
    results.sort(key=lambda item: item["bug_key"])

    summary = {
        "version": "v3-reliable-api-success-batch-parallel",
        "scope": args.scope,
        "bug_list": args.bug_list or "",
        "workers": args.workers,
        "discovery": {
            "mode": "bug_list" if args.bug_list else "benchmark",
            "benchmark_dir": str(root / "benchmark"),
            "selected_bug_keys": [f"{project_id}_{bug_id}" for project_id, bug_id in bugs],
        },
        "model": args.model,
        "top_records": args.top_records,
        "max_queries": args.max_queries if args.max_queries > 0 else None,
        "cleanup_reliable_api_traces": args.cleanup_reliable_api_traces,
        "total": len(results),
        "success": sum(1 for item in results if item["status"] == "ok"),
        "failed": sum(1 for item in results if item["status"] != "ok"),
        "elapsed_seconds": round(time.time() - started, 6),
        "usage": aggregate_usage(results),
        "averages": aggregate_averages(results),
        "results": results,
    }

    output_dir = root / "result_v3" / "_batch"
    write_json(output_dir / f"{args.output_name}.json", summary)
    write_csv(output_dir / f"{args.output_name}.csv", results)
    print("batch_status: ok")
    print(f"workers: {args.workers}")
    print(f"total: {summary['total']}")
    print(f"success: {summary['success']}")
    print(f"failed: {summary['failed']}")
    print(f"tokens: {summary['usage']['total_tokens']}")
    print(f"cost_usd: {summary['usage']['cost_usd']}")
    print(f"avg_elapsed_seconds: {summary['averages']['elapsed_seconds']}")
    print(f"avg_tokens: {summary['averages']['total_tokens']}")
    print(f"avg_cost_usd: {summary['averages']['cost_usd']}")
    print(f"artifact: {output_dir / (args.output_name + '.json')}")


def run_parallel(
    root: Path,
    bugs: List[Tuple[str, str]],
    model: str,
    max_queries: int | None,
    top_records: int,
    workers: int,
    cleanup_reliable_api_traces_enabled: bool,
    show_progress: bool,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    total = len(bugs)
    max_workers = min(workers, total) if total else 1
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_bug = {
            executor.submit(
                run_one_with_optional_cleanup,
                root=root,
                project_id=project_id,
                bug_id=bug_id,
                model=model,
                max_queries=max_queries,
                top_records=top_records,
                cleanup_reliable_api_traces_enabled=cleanup_reliable_api_traces_enabled,
            ): (index, project_id, bug_id)
            for index, (project_id, bug_id) in enumerate(bugs, start=1)
        }

        for completed, future in enumerate(as_completed(future_to_bug), start=1):
            index, project_id, bug_id = future_to_bug[future]
            bug_key = f"{project_id}_{bug_id}"
            try:
                result = future.result()
            except Exception as exc:
                result = unexpected_failure_result(
                    project_id=project_id,
                    bug_id=bug_id,
                    max_queries=max_queries,
                    exc=exc,
                )
            results.append(result)
            if show_progress:
                print(
                    f"[{completed}/{total}] index={index} bug={bug_key} status={result['status']}",
                    flush=True,
                )
    return results


def run_one_with_optional_cleanup(
    root: Path,
    project_id: str,
    bug_id: str,
    model: str,
    max_queries: int | None,
    top_records: int,
    cleanup_reliable_api_traces_enabled: bool,
) -> Dict[str, Any]:
    try:
        result = run_one(
            root=root,
            project_id=project_id,
            bug_id=bug_id,
            model=model,
            max_queries=max_queries,
            top_records=top_records,
        )
    except Exception:
        if cleanup_reliable_api_traces_enabled:
            cleanup_reliable_api_traces(root, project_id, bug_id)
        raise
    else:
        cleanup_result = (
            cleanup_reliable_api_traces(root, project_id, bug_id)
            if cleanup_reliable_api_traces_enabled
            else {"enabled": False}
        )
        result["reliable_api_trace_cleanup"] = cleanup_result
        return result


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


def validate_unique_bugs(bugs: List[Tuple[str, str]]) -> None:
    seen = set()
    duplicates = []
    for project_id, bug_id in bugs:
        bug_key = f"{project_id}_{bug_id}"
        if bug_key in seen:
            duplicates.append(bug_key)
        seen.add(bug_key)
    if duplicates:
        sample = ", ".join(sorted(set(duplicates))[:10])
        raise ValueError(f"Parallel batch refuses duplicate bug keys: {sample}")


def unexpected_failure_result(
    project_id: str,
    bug_id: str,
    max_queries: int | None,
    exc: Exception,
) -> Dict[str, Any]:
    return {
        "bug_key": f"{project_id}_{bug_id}",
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
        "elapsed_seconds": 0.0,
        "usage": {
            "query_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        },
        "error": f"{type(exc).__name__}: {exc}",
        "final_fault": {},
    }


def aggregate_averages(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    count = len(results)
    if count == 0:
        return {"elapsed_seconds": 0.0, "query_count": 0.0, "total_tokens": 0.0, "cost_usd": 0.0}
    elapsed = sum(float(item.get("elapsed_seconds") or 0.0) for item in results)
    query_count = sum(int(item.get("usage", {}).get("query_count") or 0) for item in results)
    total_tokens = sum(int(item.get("usage", {}).get("total_tokens") or 0) for item in results)
    cost_usd = sum(float(item.get("usage", {}).get("cost_usd") or 0.0) for item in results)
    return {
        "elapsed_seconds": round(elapsed / count, 6),
        "query_count": round(query_count / count, 6),
        "total_tokens": round(total_tokens / count, 6),
        "cost_usd": round(cost_usd / count, 8),
    }


if __name__ == "__main__":
    main()
