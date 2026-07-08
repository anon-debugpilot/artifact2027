# DebugPilot

DebugPilot v3 runner and batch evaluation scripts.

## Install

```bash
pip install -r requirements.txt
```

## Configuration

Set an API key before running with a real LLM:

```bash
set DEBUGPILOT_API_KEY=<your-api-key>
```

Optional environment variables:

- `DEBUGPILOT_BASE_URL`: custom OpenAI-compatible endpoint.
- `DEBUGPILOT_MODEL`: default model when `--model` is not provided.
- `DEBUGPILOT_API_KEY_ENV`: alternate API key environment variable name. Defaults to `OPENAI_API_KEY`.

## Run One Bug

```bash
python -B main_v3.py Chart 24 --model gpt-5.4
```

Optional arguments:

- `--max-queries`: cap LLM calls. `0` means unlimited.
- `--top-records`: number of reliable API success records to use.

## Run Batch

Sequential:

```bash
python -B batch_v3.py all --model gpt-5.4
python -B batch_v3.py Chart --model gpt-5.4
python -B batch_v3.py Chart_24 --model gpt-5.4
```

Parallel:

```bash
python -B batch_v3_parallel.py all --workers 2 --model gpt-5.4
```

Batch results are written under `result_v3/_batch/`.

## Required Benchmark Layout

Each bug should live under `benchmark/<project>_<bug_id>/` and include:

- `code_info.json`
- `original.json`
- `call_info.json`
- `start_info.json`
- `trace_fix.json`

Optional files:

- `test_context.md`
- `relevant_api_success.json`
