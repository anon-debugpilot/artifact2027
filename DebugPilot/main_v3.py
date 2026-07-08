from __future__ import annotations

import argparse
import time
from pathlib import Path

from core.data_loader import write_json
from core.engine_v3 import DebugPilotV3
from core.llm_runtime import LLMOutputFailure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DebugPilot v3 runner with reliable API success records")
    parser.add_argument("project_id")
    parser.add_argument("bug_id")
    parser.add_argument("--max-queries", type=int, default=0, help="Optional LLM query cap. 0 means unlimited.")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--top-records", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    engine = DebugPilotV3(
        root=root,
        max_queries=args.max_queries if args.max_queries > 0 else None,
        model=args.model,
        enable_llm=True,
        top_records=args.top_records,
    )
    started = time.time()
    bug_key = f"{args.project_id}_{args.bug_id}"
    output_dir = root / "result_v3" / bug_key
    try:
        result = engine.bootstrap(args.project_id, args.bug_id)
    except Exception as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        query_log_path = output_dir / "query_log.json"
        run_summary_path = output_dir / "run_summary.json"
        engine.llm_runtime.write_log(query_log_path)
        run_summary = {
            "failure_category": "llm_output_failed" if isinstance(exc, LLMOutputFailure) else "runtime_error",
            "project_id": args.project_id,
            "bug_id": args.bug_id,
            "version": "v3-reliable-api-success",
            "model": engine.llm_runtime.config.model,
            "elapsed_seconds": round(time.time() - started, 6),
            "query_budget": engine.budget.to_dict(),
            "usage": engine.llm_runtime.usage_summary(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "artifact_paths": {
                "query_log": str(query_log_path),
                "run_summary": str(run_summary_path),
            },
        }
        write_json(run_summary_path, run_summary)
        print("status: failed")
        print(f"run_summary: {run_summary_path}")
        print(f"query_log: {query_log_path}")
        print(f"error: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc
    print(f"status: {result['status']}")
    print(f"artifact: {result['artifact']}")
    print(f"run_summary: {result['run_summary_path']}")
    summary = result["run_summary"]
    final_fault = summary.get("final_fault", {})
    if final_fault.get("method_name"):
        print(f"fault_method: {final_fault['method_name']}")
    else:
        print("fault_method: unavailable")
        error = summary.get("error")
        if error:
            if isinstance(error, dict):
                print(f"error: {error.get('type', 'Error')}: {error.get('message', '')}")
            else:
                print(f"error: {error}")
    budget = summary["query_budget"]
    max_queries = budget["max_queries"] if budget["max_queries"] is not None else "unlimited"
    print(f"queries: {budget['used_queries']}/{max_queries}")
    usage = summary["usage"]
    print(f"elapsed_seconds: {summary['elapsed_seconds']}")
    print(f"tokens: {usage['total_tokens']}")
    print(f"cost_usd: {usage['cost_usd']}")


if __name__ == "__main__":
    main()
