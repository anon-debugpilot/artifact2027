from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


REQUIRED_BENCHMARK_FILES = (
    "code_info.json",
    "original.json",
    "call_info.json",
    "start_info.json",
    "trace_fix.json",
)

OPTIONAL_BENCHMARK_FILES = (
    "test_context.md",
    "relevant_api_success.json",
)

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def load_debug_data(root: Path, project_id: str, bug_id: str) -> Dict[str, Any]:
    bug_key = f"{project_id}_{bug_id}"
    benchmark_dir = root / "benchmark" / bug_key
    missing = [name for name in REQUIRED_BENCHMARK_FILES if not (benchmark_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing benchmark files for {bug_key}: {', '.join(missing)}")

    data = {
        "project_id": project_id,
        "bug_id": bug_id,
        "bug_key": bug_key,
        "benchmark_dir": str(benchmark_dir),
        "input_manifest": build_input_manifest(root, bug_key),
    }
    for name in REQUIRED_BENCHMARK_FILES:
        key = name.removesuffix(".json")
        data[key] = load_json(benchmark_dir / name)

    context_path = benchmark_dir / "test_context.md"
    if context_path.exists():
        data["start_info"]["test_context"] = context_path.read_text(encoding="utf-8")
    else:
        data["start_info"].setdefault("test_context", "")

    api_success_path = benchmark_dir / "relevant_api_success.json"
    data["relevant_api_success"] = load_json(api_success_path) if api_success_path.exists() else []
    return data


def build_input_manifest(root: Path, bug_key: str) -> Dict[str, Any]:
    benchmark_dir = root / "benchmark" / bug_key
    benchmark_files = [
        _input_file_entry(
            benchmark_dir / name,
            role="required_benchmark",
            required=True,
            source="reused_from_old_debugpilot",
            expected_format="json",
        )
        for name in REQUIRED_BENCHMARK_FILES
    ]
    benchmark_files.extend(
        _input_file_entry(
            benchmark_dir / name,
            role="optional_benchmark",
            required=False,
            source="new_or_optional_v2_input",
            expected_format="json",
        )
        for name in OPTIONAL_BENCHMARK_FILES
    )
    missing_required = [
        item["name"]
        for item in benchmark_files
        if item["required"] and not item["exists"]
    ]
    return {
        "bug_key": bug_key,
        "benchmark_dir": str(benchmark_dir),
        "status": "ok" if not missing_required else "missing_required",
        "missing_required": missing_required,
        "files": benchmark_files,
    }


def _input_file_entry(
    path: Path,
    role: str,
    required: bool,
    source: str,
    expected_format: str,
) -> Dict[str, Any]:
    entry = {
        "name": path.name,
        "path": str(path),
        "role": role,
        "required": required,
        "source": source,
        "expected_format": expected_format,
        "exists": path.exists(),
        "format_status": "missing",
    }
    if not path.exists():
        return entry
    try:
        if expected_format == "json":
            value = load_json(path)
            entry["format_status"] = "ok"
            entry["top_level_type"] = type(value).__name__
            if isinstance(value, dict):
                entry["top_level_keys"] = sorted(str(key) for key in value.keys())[:20]
            elif isinstance(value, list):
                entry["item_count"] = len(value)
        else:
            text = path.read_text(encoding="utf-8")
            entry["format_status"] = "ok"
            entry["line_count"] = len(text.splitlines())
    except Exception as exc:
        entry["format_status"] = "invalid"
        entry["format_error"] = str(exc)
    return entry

