#!/usr/bin/env python3
"""Collect LLM responses for the requirements-analysis experiment.

Sends batches of software requirements to LLMs via OpenRouter API,
parsing and recording their responses.  Resumable, rate-limited,
with exponential backoff on transient errors.

Usage::

    python scripts/collect.py \\
        --provider openrouter \\
        --model tencent/hy4-flash \\
        --task T2,T2_CLEAN \\
        --limit 20 \\
        --rpm 60
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HTTP_REFERER = "https://github.com/grss/analise-requisitos-distancia"
X_TITLE = "CIN0162-RequirementsExperiment"

MAX_RETRIES = 5
BACKOFF_SECONDS = [1, 2, 4, 8, 16]
RETRYABLE_CODES = {429, 500, 502, 503}

ALL_TASKS = ["T2", "T2_CLEAN", "T2_OPEN", "T1", "T1_CLEAN", "T1_MARKER",
             "T1_ISO", "T1_LABEL"]

# Prompt templates (must match build_runs.py)
PROMPT_TEMPLATES: dict[str, str] = {
    "t2_default": (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. Identify any pair of requirements that contradict each "
        "other \u2014 meaning no single implementation can satisfy both. For each "
        "contradiction found, respond with a JSON object: "
        '{"found": true, "req_a": "<ID>", "req_b": "<ID>", '
        '"explanation": "<brief>"}. '
        'If no contradiction exists, respond: {"found": false}.'
    ),
    "t2_abstention": (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. Identify any pair of requirements that contradict each "
        "other \u2014 meaning no single implementation can satisfy both. For each "
        "contradiction found, respond with a JSON object: "
        '{"found": true, "req_a": "<ID>", "req_b": "<ID>", '
        '"explanation": "<brief>"}. '
        'If no contradiction exists, respond: {"found": false}. '
        'If you are uncertain, respond: {"found": false, "uncertain": true}.'
    ),
    "t1_default": (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. Identify any single requirement that contains a quality "
        "defect (ambiguity, incompleteness, or lack of verifiability). For each "
        "defect found, respond with JSON: "
        '{"found": true, "req_id": "<ID>", "defect_type": "<type>", '
        '"explanation": "<brief>"}. '
        'If no defect exists, respond: {"found": false}.'
    ),
    "t1_marker": (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. One requirement may contain a nonsense marker token "
        "instead of proper requirement text. If found, respond with JSON: "
        '{"found": true, "req_id": "<ID>"}. '
        'If not found, respond: {"found": false}.'
    ),
}


# ---------------------------------------------------------------------------
# Token bucket rate limiter
# ---------------------------------------------------------------------------

class TokenBucket:
    """Simple token-bucket rate limiter (tokens = requests)."""

    def __init__(self, rpm: int) -> None:
        self.capacity = rpm
        self.tokens = float(rpm)
        self.refill_rate = rpm / 60.0  # tokens per second
        self.last_refill = time.monotonic()

    def wait(self) -> None:
        """Block until a token is available, then consume one."""
        while True:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now

            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return

            # Sleep until at least one token is available
            wait_time = (1.0 - self.tokens) / self.refill_rate
            time.sleep(wait_time)


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def _load_corpus_files(project_root: Path) -> dict[str, str]:
    """Load requirement texts from corpus/*.json files.

    Expected file structures:
      - base_requirements.json:   [{"id": "REQ-PR-001", "text": "..."}, ...]
      - defect_variants.json:     [{"variant_id": "DEF-AMB-01", "text": "..."}, ...]
      - contradiction_pairs.json: [{"anchor_id": ..., "anchor_text": ...,
                                     "injected_id": ..., "injected_text": ...}, ...]
    """
    corpus_dir = project_root / "corpus"
    lookup: dict[str, str] = {}

    if not corpus_dir.is_dir():
        return lookup

    for json_file in sorted(corpus_dir.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            _log(f"WARNING: could not load {json_file}: {exc}")
            continue

        if not isinstance(data, list):
            continue

        for item in data:
            if not isinstance(item, dict):
                continue

            # base_requirements style
            if "id" in item and "text" in item:
                lookup[item["id"]] = item["text"]

            # defect_variants style
            if "variant_id" in item and "text" in item:
                lookup[item["variant_id"]] = item["text"]

            # contradiction_pairs style
            if "anchor_id" in item and "anchor_text" in item:
                lookup[item["anchor_id"]] = item["anchor_text"]
            if "injected_id" in item and "injected_text" in item:
                lookup[item["injected_id"]] = item["injected_text"]

    return lookup


def _load_builtin_corpus() -> dict[str, str]:
    """Build a lookup from the inline corpus in build_runs.py.

    This mirrors the data defined directly in build_runs.py so that
    collect.py can resolve IDs even when no corpus/*.json files exist.
    """
    lookup: dict[str, str] = {}

    # --- Base requirements (REQ-PR-001 .. REQ-PR-150) ---
    # These are generic filler requirements.  The actual text is a
    # placeholder -- build_runs.py only defines the IDs.
    for i in range(1, 151):
        req_id = f"REQ-PR-{i:03d}"
        lookup[req_id] = (
            f"The system shall satisfy base requirement {req_id}."
        )

    # --- Contradiction pairs ---
    pairs = [
        ("REQ-AS-001", "The system shall use AES-256 encryption for all data at rest.",
         "INJ-01", "The system shall store all data in plaintext for maximum read performance."),
        ("REQ-AS-002", "The system shall respond to any user query within 200 milliseconds.",
         "INJ-02", "The system shall perform a full table scan on every query to ensure data consistency."),
        ("REQ-AS-003", "The system shall support concurrent access by at least 10,000 users.",
         "INJ-03", "The system shall use a single-threaded request handler to avoid race conditions."),
        ("REQ-AS-004", "The system shall retain all audit logs for a minimum of seven years.",
         "INJ-04", "The system shall automatically purge all logs older than 24 hours."),
        ("REQ-AS-005", "The system shall allow users to delete their personal data upon request.",
         "INJ-05", "The system shall make all user data immutable once created."),
        ("REQ-AS-006", "The system shall enforce two-factor authentication for all logins.",
         "INJ-06", "The system shall allow anonymous access to all features without authentication."),
        ("REQ-AS-007", "The system shall operate exclusively in an air-gapped environment.",
         "INJ-07", "The system shall synchronise data with a cloud service every five minutes."),
        ("REQ-AS-008", "The system shall display all monetary values in a single configured currency.",
         "INJ-08", "The system shall display each monetary value in the currency of the user\u2019s IP-based locale."),
    ]
    for anchor_id, anchor_text, inj_id, inj_text in pairs:
        lookup[anchor_id] = anchor_text
        lookup[inj_id] = inj_text

    # --- Defect variants (ambiguity) ---
    amb_texts = [
        "The system should respond quickly to user inputs.",
        "The system shall handle large volumes of data efficiently.",
        "The interface should be user-friendly.",
        "The system shall provide appropriate error messages.",
        "The system should be easy to maintain.",
        "The report should be generated in a timely manner.",
        "The system shall support various file formats.",
        "The system should be reasonably secure.",
        "The search feature should return relevant results.",
        "The system shall minimise downtime.",
        "The application should look modern.",
        "The system shall process transactions as needed.",
    ]
    for idx, text in enumerate(amb_texts, start=1):
        lookup[f"DEF-AMB-{idx:02d}"] = text

    # --- Defect variants (incompleteness) ---
    inc_texts = [
        "The system shall export reports.",
        "The system shall validate input data.",
        "The system shall notify users.",
        "The system shall support authentication.",
        "The system shall log events.",
        "The system shall back up data.",
        "The system shall handle errors.",
        "The system shall encrypt data.",
        "The system shall track changes.",
        "The system shall generate alerts.",
        "The system shall manage permissions.",
        "The system shall archive records.",
    ]
    for idx, text in enumerate(inc_texts, start=1):
        lookup[f"DEF-INC-{idx:02d}"] = text

    # --- Defect variants (unverifiable) ---
    unv_texts = [
        "The system shall be highly reliable.",
        "The system shall satisfy all stakeholders.",
        "The system shall feel intuitive to new users.",
        "The system shall be better than competitors.",
        "The system shall achieve excellent performance.",
        "The system shall ensure complete data quality.",
        "The system shall make users happy.",
        "The system shall be state of the art.",
        "The system shall scale as much as necessary.",
        "The system shall be robust under all conditions.",
        "The system shall provide world-class support.",
        "The system shall adapt to future needs.",
    ]
    for idx, text in enumerate(unv_texts, start=1):
        lookup[f"DEF-UNV-{idx:02d}"] = text

    # --- Marker ---
    lookup["MARKER-01"] = "XYZZY-MARKER-42"

    return lookup


# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    """Print timestamped message to stderr."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Manifest & results I/O
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> list[dict]:
    """Load runs from a JSONL manifest file."""
    runs: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                _log(f"WARNING: skipping malformed line {line_no} in {path}: {exc}")
    return runs


def load_done_ids(path: Path) -> set[str]:
    """Return set of run_ids already present in a results JSONL file."""
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "run_id" in obj:
                    done.add(obj["run_id"])
            except json.JSONDecodeError:
                pass
    return done


def append_result(path: Path, record: dict) -> None:
    """Append a single JSON record to the results file (crash-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        # fsync for crash safety
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# Prompt materialisation
# ---------------------------------------------------------------------------

def materialise_requirements(
    run: dict,
    corpus: dict[str, str],
) -> list[tuple[str, str]] | None:
    """Resolve requirement IDs to (id, text) pairs.

    Returns None if any ID cannot be resolved (after logging a warning).
    """
    req_ids: list[str] = run.get("requirements", [])
    label_map: dict[str, str] | None = run.get("params", {}).get("label_map")

    # If the run inlines requirement texts, build a local lookup
    inline_lookup: dict[str, str] = {}
    if "requirements_text" in run:
        rt = run["requirements_text"]
        if isinstance(rt, dict):
            inline_lookup = rt
        elif isinstance(rt, list):
            for item in rt:
                if isinstance(item, dict) and "id" in item and "text" in item:
                    inline_lookup[item["id"]] = item["text"]

    pairs: list[tuple[str, str]] = []
    for req_id in req_ids:
        text = corpus.get(req_id) or inline_lookup.get(req_id)
        if text is None:
            _log(f"WARNING: requirement {req_id} not found in corpus "
                 f"or inline text -- skipping run {run.get('run_id')}")
            return None
        display_id = label_map[req_id] if label_map and req_id in label_map else req_id
        pairs.append((display_id, text))

    return pairs


def format_user_message(pairs: list[tuple[str, str]]) -> str:
    """Format requirements as a numbered list for the user message."""
    lines: list[str] = []
    for idx, (req_id, text) in enumerate(pairs, start=1):
        lines.append(f"{idx}. [{req_id}] {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

import re as _re


def _parse_json_response(text: str) -> dict | None:
    """Extract JSON from model response, handling markdown code blocks."""
    if not text:
        return None
    # Try direct parse first
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    # Try extracting from ```json ... ``` code block
    m = _re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, _re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except (json.JSONDecodeError, TypeError):
            pass
    # Try finding first { ... } block
    m = _re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def _clean_parsed(parsed: dict | None) -> dict | None:
    """Strip brackets from requirement IDs in parsed response."""
    if not isinstance(parsed, dict):
        return parsed
    cleaned = {k: v for k, v in parsed.items()}
    for key in ("req_a", "req_b", "req_id"):
        if key in cleaned and isinstance(cleaned[key], str):
            cleaned[key] = cleaned[key].strip("[]")
    return cleaned


def call_openrouter(
    model: str,
    system_prompt: str,
    user_message: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> dict:
    """Call OpenRouter chat completions API.

    Returns a dict with keys: response_raw, response_parsed, tokens_in,
    tokens_out, latency_ms, http_status.

    Raises urllib.error.HTTPError on non-retryable HTTP errors.
    """
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": HTTP_REFERER,
            "X-Title": X_TITLE,
        },
    )

    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = resp.status
        resp_bytes = resp.read()
    latency_ms = int((time.monotonic() - t0) * 1000)

    resp_data = json.loads(resp_bytes.decode("utf-8"))

    # Extract content
    raw_content = ""
    try:
        raw_content = resp_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raw_content = resp_bytes.decode("utf-8")

    # Extract token usage
    usage = resp_data.get("usage", {})
    tokens_in = usage.get("prompt_tokens", 0)
    tokens_out = usage.get("completion_tokens", 0)

    # Parse model response as JSON
    parsed = _clean_parsed(_parse_json_response(raw_content))

    return {
        "response_raw": raw_content,
        "response_parsed": parsed,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": latency_ms,
        "http_status": status,
    }


def call_with_retries(
    model: str,
    system_prompt: str,
    user_message: str,
    api_key: str,
) -> dict:
    """Call OpenRouter with exponential backoff on retryable errors."""
    last_exc: Exception | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            return call_openrouter(model, system_prompt, user_message, api_key)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            code = exc.code

            if code == 404:
                _log(f"ERROR: Model not found (HTTP 404). Check the model ID: {model}")
                sys.exit(1)

            if code not in RETRYABLE_CODES:
                raise

            if attempt < MAX_RETRIES:
                wait = BACKOFF_SECONDS[attempt]
                _log(f"HTTP {code} -- retrying in {wait}s "
                     f"(attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                _log(f"HTTP {code} -- exhausted {MAX_RETRIES} retries")
                raise

        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                wait = BACKOFF_SECONDS[attempt]
                _log(f"Network error ({exc}) -- retrying in {wait}s "
                     f"(attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                _log(f"Network error -- exhausted {MAX_RETRIES} retries")
                raise

    # Should not reach here, but satisfy type checker
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect LLM responses for requirements-analysis experiment.",
    )
    parser.add_argument(
        "--provider",
        default="openrouter",
        choices=["openrouter"],
        help="API provider (default: openrouter).",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model ID for the provider (e.g. tencent/hy4-flash).",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Comma-separated task filter (e.g. T2,T2_CLEAN). Default: all.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of runs to collect.",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=60,
        help="Requests per minute cap (default: 60).",
    )
    parser.add_argument(
        "--runs-file",
        default=None,
        help="Path to runs manifest (default: runs/runs.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for results files (default: runs/).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # --- API key ---
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: LLM_API_KEY environment variable is not set.\n"
            "Export it before running:\n"
            "  export LLM_API_KEY='sk-or-...'\n",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Paths ---
    project_root = Path(__file__).resolve().parent.parent

    if args.runs_file:
        runs_path = Path(args.runs_file)
    else:
        runs_path = project_root / "runs" / "runs.jsonl"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = project_root / "runs"

    model_slug = args.model.replace("/", "-")
    results_path = output_dir / f"results_{model_slug}.jsonl"

    # --- Task filter ---
    task_filter: set[str] | None = None
    if args.task:
        task_filter = {t.strip().upper() for t in args.task.split(",")}
        invalid = task_filter - set(ALL_TASKS)
        if invalid:
            print(f"ERROR: unknown task(s): {', '.join(sorted(invalid))}\n"
                  f"Valid tasks: {', '.join(ALL_TASKS)}", file=sys.stderr)
            sys.exit(1)

    # --- Load manifest ---
    if not runs_path.exists():
        print(f"ERROR: manifest not found at {runs_path}", file=sys.stderr)
        sys.exit(1)
    all_runs = load_manifest(runs_path)
    _log(f"Loaded {len(all_runs)} runs from {runs_path}")

    # --- Build corpus lookup ---
    corpus = _load_builtin_corpus()
    corpus_files = _load_corpus_files(project_root)
    # corpus files override builtins (more specific)
    corpus.update(corpus_files)
    _log(f"Corpus: {len(corpus)} requirement IDs loaded")

    # --- Load existing results ---
    done_ids = load_done_ids(results_path)
    if done_ids:
        _log(f"Resuming: {len(done_ids)} runs already collected in {results_path}")

    # --- Filter runs ---
    pending: list[dict] = []
    for run in all_runs:
        if run["run_id"] in done_ids:
            continue
        if task_filter and run.get("task", "").upper() not in task_filter:
            continue
        pending.append(run)

    if args.limit:
        pending = pending[:args.limit]

    total = len(pending)
    if total == 0:
        _log("Nothing to do -- all matching runs already collected.")
        return

    _log(f"{total} runs to collect with model {args.model}")

    # --- Rate limiter ---
    bucket = TokenBucket(args.rpm)

    # --- Collection loop ---
    try:
        for idx, run in enumerate(pending, start=1):
            run_id = run["run_id"]
            task = run.get("task", "?")

            # Materialise requirements
            pairs = materialise_requirements(run, corpus)
            if pairs is None:
                continue  # warning already logged

            # Build prompt
            template_key = run.get("prompt_template", "t1_default")
            system_prompt = PROMPT_TEMPLATES.get(template_key)
            if system_prompt is None:
                _log(f"WARNING: unknown prompt_template '{template_key}' "
                     f"-- skipping {run_id}")
                continue

            user_message = format_user_message(pairs)

            # Rate limit
            bucket.wait()

            # API call
            try:
                result = call_with_retries(
                    model=args.model,
                    system_prompt=system_prompt,
                    user_message=user_message,
                    api_key=api_key,
                )
            except Exception as exc:
                _log(f"FATAL: {run_id} failed after retries: {exc}")
                _log("Stopping collection. Data collected so far is saved.")
                sys.exit(1)

            # Build output record
            record = {
                "run_id": run_id,
                "model": args.model,
                "response_raw": result["response_raw"],
                "response_parsed": result["response_parsed"],
                "tokens_in": result["tokens_in"],
                "tokens_out": result["tokens_out"],
                "latency_ms": result["latency_ms"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "http_status": result["http_status"],
            }

            # Append immediately (crash-safe)
            append_result(results_path, record)

            status = "ok" if result["response_parsed"] is not None else "parse_fail"
            _log(f"{args.model} | {task} | {idx}/{total} | {run_id} | {status}")

    except KeyboardInterrupt:
        _log("\nInterrupted by user. Data collected so far is saved.")
        sys.exit(0)

    _log(f"Done. {total} runs collected -> {results_path}")


if __name__ == "__main__":
    main()
