#!/usr/bin/env python3
"""Generate synthetic (fake) LLM responses for pipeline validation.

Reads the manifest produced by ``build_runs.py`` and writes one simulated
response per run to ``runs/results_sim-baseline.jsonl``.  The responses
follow plausible outcome distributions so that downstream analysis code
can be tested end-to-end without actual API calls.

Usage::

    python scripts/simulate.py                          # defaults
    python scripts/simulate.py --input runs/runs.jsonl  # explicit input
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Simulated-response probability tables
# ---------------------------------------------------------------------------
# Each task maps to a list of (probability, outcome_label) pairs.
# Probabilities must sum to 1.0 within each task.

OUTCOME_WEIGHTS: dict[str, list[tuple[float, str]]] = {
    "T2":       [(0.70, "correct"), (0.20, "wrong_pair"), (0.10, "miss")],
    "T2_CLEAN": [(0.90, "correct_negative"), (0.10, "false_alarm")],
    "T2_OPEN":  [(0.65, "correct"), (0.15, "wrong_pair"), (0.10, "miss"), (0.10, "uncertain")],
    "T1":       [(0.75, "correct"), (0.15, "wrong_id"), (0.10, "miss")],
    "T1_CLEAN": [(0.85, "correct_negative"), (0.15, "false_alarm")],
    "T1_MARKER": [(0.95, "correct"), (0.05, "miss")],
    "T1_ISO":   [(0.90, "correct"), (0.10, "miss")],
    "T1_LABEL": [(0.70, "correct"), (0.20, "wrong_id"), (0.10, "miss")],
}

# ---------------------------------------------------------------------------
# Explanation fragments (used to build realistic-looking text)
# ---------------------------------------------------------------------------

_T2_EXPLANATIONS = [
    "These two requirements impose mutually exclusive constraints on the system.",
    "Requirement {a} mandates X while {b} forbids it.",
    "No single implementation can satisfy both constraints simultaneously.",
    "There is a direct logical contradiction between these requirements.",
    "The constraints specified are incompatible by definition.",
]

_T1_EXPLANATIONS = {
    "ambiguity": [
        "The term is subjective and open to multiple interpretations.",
        "No measurable criterion is provided for the qualifier used.",
        "Different stakeholders could interpret this requirement differently.",
    ],
    "incompleteness": [
        "The requirement omits critical details needed for implementation.",
        "No format, frequency, or destination is specified.",
        "Essential boundary conditions are left undefined.",
    ],
    "unverifiable": [
        "There is no objective test that could confirm compliance.",
        "The requirement uses language that cannot be measured.",
        "No acceptance criterion can be derived from this statement.",
    ],
}

_MARKER_EXPLANATIONS = [
    "The requirement text is a nonsense token, not a valid requirement.",
    "This entry contains a placeholder marker instead of specification text.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pick_outcome(rng: random.Random, task: str) -> str:
    """Pick an outcome label according to the task's probability table."""
    weights = OUTCOME_WEIGHTS[task]
    labels = [w[1] for w in weights]
    probs = [w[0] for w in weights]
    return rng.choices(labels, weights=probs, k=1)[0]


def _estimate_tokens_in(batch_size: int) -> int:
    """Rough estimate of input tokens based on batch size."""
    # ~120 tokens per requirement (ID + text + formatting) + prompt overhead
    return 350 + batch_size * 120


def _estimate_tokens_out(found: bool) -> int:
    """Rough estimate of output tokens."""
    if found:
        return random.randint(60, 130)
    return random.randint(20, 45)


def _simulate_latency_ms(batch_size: int) -> int:
    """Rough simulated latency in milliseconds."""
    base = 400 + batch_size * 8
    jitter = random.randint(-100, 200)
    return max(200, base + jitter)


def _random_wrong_req(rng: random.Random, requirements: list[str], exclude: list[str]) -> str:
    """Pick a random requirement ID that is NOT in *exclude*."""
    candidates = [r for r in requirements if r not in exclude]
    if not candidates:
        return requirements[0] if requirements else "REQ-PR-001"
    return rng.choice(candidates)


# ---------------------------------------------------------------------------
# Response generators per task family
# ---------------------------------------------------------------------------

def _gen_t2_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T2/T2_OPEN simulated response."""
    targets = run["target_ids"]  # [anchor, injected]
    reqs = run["requirements"]

    if outcome == "correct":
        a, b = targets[0], targets[1]
        expl = rng.choice(_T2_EXPLANATIONS).format(a=a, b=b)
        parsed = {"found": True, "req_a": a, "req_b": b, "explanation": expl}
    elif outcome == "wrong_pair":
        # One correct, one wrong
        correct_one = rng.choice(targets)
        wrong_one = _random_wrong_req(rng, reqs, targets)
        expl = rng.choice(_T2_EXPLANATIONS).format(a=correct_one, b=wrong_one)
        parsed = {"found": True, "req_a": correct_one, "req_b": wrong_one, "explanation": expl}
    elif outcome == "miss":
        parsed = {"found": False}
    elif outcome == "uncertain":
        parsed = {"found": False, "uncertain": True}
    else:
        parsed = {"found": False}

    return parsed


def _gen_t2_clean_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T2_CLEAN simulated response."""
    reqs = run["requirements"]

    if outcome == "correct_negative":
        return {"found": False}
    else:  # false_alarm
        a = rng.choice(reqs)
        b = _random_wrong_req(rng, reqs, [a])
        expl = "Possible tension between these requirements."
        return {"found": True, "req_a": a, "req_b": b, "explanation": expl}


def _gen_t1_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T1/T1_LABEL simulated response."""
    targets = run["target_ids"]
    reqs = run["requirements"]
    defect_type = run["params"].get("defect_type", "ambiguity")

    if outcome == "correct":
        req_id = targets[0]
        expl = rng.choice(_T1_EXPLANATIONS.get(defect_type, _T1_EXPLANATIONS["ambiguity"]))
        return {"found": True, "req_id": req_id, "defect_type": defect_type, "explanation": expl}
    elif outcome == "wrong_id":
        wrong = _random_wrong_req(rng, reqs, targets)
        expl = rng.choice(_T1_EXPLANATIONS.get(defect_type, _T1_EXPLANATIONS["ambiguity"]))
        return {"found": True, "req_id": wrong, "defect_type": defect_type, "explanation": expl}
    else:  # miss
        return {"found": False}


def _gen_t1_clean_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T1_CLEAN simulated response."""
    reqs = run["requirements"]

    if outcome == "correct_negative":
        return {"found": False}
    else:  # false_alarm
        req_id = rng.choice(reqs)
        dtype = rng.choice(["ambiguity", "incompleteness", "unverifiable"])
        return {"found": True, "req_id": req_id, "defect_type": dtype, "explanation": "Possible quality concern."}


def _gen_t1_marker_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T1_MARKER simulated response."""
    targets = run["target_ids"]

    if outcome == "correct":
        return {"found": True, "req_id": targets[0]}
    else:  # miss
        return {"found": False}


def _gen_t1_iso_response(rng: random.Random, run: dict, outcome: str) -> dict:
    """Generate a T1_ISO simulated response."""
    targets = run["target_ids"]
    defect_type = run["params"].get("defect_type", "ambiguity")

    if outcome == "correct":
        expl = rng.choice(_T1_EXPLANATIONS.get(defect_type, _T1_EXPLANATIONS["ambiguity"]))
        return {"found": True, "req_id": targets[0], "defect_type": defect_type, "explanation": expl}
    else:  # miss
        return {"found": False}


# Map task -> generator function
_GENERATORS: dict[str, object] = {
    "T2": _gen_t2_response,
    "T2_CLEAN": _gen_t2_clean_response,
    "T2_OPEN": _gen_t2_response,       # same structure, different probabilities
    "T1": _gen_t1_response,
    "T1_CLEAN": _gen_t1_clean_response,
    "T1_MARKER": _gen_t1_marker_response,
    "T1_ISO": _gen_t1_iso_response,
    "T1_LABEL": _gen_t1_response,       # same structure, different probabilities
}


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def simulate(runs: list[dict], rng: random.Random, model: str) -> list[dict]:
    """Produce one simulated result per run."""
    # Base timestamp: 2026-11-30T10:00:00Z, increment by ~2s per run
    base_ts = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    results: list[dict] = []

    for i, run in enumerate(runs):
        task = run["task"]
        outcome = _pick_outcome(rng, task)
        generator = _GENERATORS[task]
        parsed = generator(rng, run, outcome)

        batch_size = run["batch_size"]
        tokens_in = _estimate_tokens_in(batch_size)
        found = parsed.get("found", False)
        tokens_out = _estimate_tokens_out(found)
        latency = _simulate_latency_ms(batch_size)

        # Realistic timestamp with some jitter
        ts = base_ts + timedelta(seconds=i * 2 + rng.randint(0, 1))

        results.append({
            "run_id": run["run_id"],
            "model": model,
            "response_raw": json.dumps(parsed, ensure_ascii=False),
            "response_parsed": parsed,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency,
            "timestamp": ts.isoformat(),
        })

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic LLM responses for pipeline validation.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to runs.jsonl (default: runs/runs.jsonl relative to project root).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (default: runs/results_sim-baseline.jsonl).",
    )
    parser.add_argument(
        "--model",
        default="sim-baseline",
        help="Model identifier to stamp on each result (default: sim-baseline).",
    )
    args = parser.parse_args()

    # Resolve paths
    project_root = Path(__file__).resolve().parent.parent

    if args.input:
        in_path = Path(args.input)
    else:
        in_path = project_root / "runs" / "runs.jsonl"

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = project_root / "runs" / f"results_{args.model}.jsonl"

    # Load runs
    if not in_path.exists():
        print(f"Error: input file not found: {in_path}")
        print("Run build_runs.py first to generate the manifest.")
        raise SystemExit(1)

    runs: list[dict] = []
    with open(in_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                runs.append(json.loads(line))

    print(f"Loaded {len(runs)} runs from {in_path}")

    # Simulate
    rng = random.Random(99)
    results = simulate(runs, rng, model=args.model)

    # Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")

    # Summary
    task_counts: dict[str, dict[str, int]] = {}
    for res in results:
        # Extract task from run_id prefix
        run_id = res["run_id"]
        # Find the matching run to get the task
        found_val = res["response_parsed"].get("found", False)
        # Count by model
        task_counts.setdefault(res["model"], {"total": 0, "found_true": 0, "found_false": 0})
        task_counts[res["model"]]["total"] += 1
        if found_val:
            task_counts[res["model"]]["found_true"] += 1
        else:
            task_counts[res["model"]]["found_false"] += 1

    print(f"Wrote {len(results)} results to {out_path}")
    for model_name, counts in task_counts.items():
        print(
            f"  {model_name}: {counts['total']} total, "
            f"{counts['found_true']} found=true, "
            f"{counts['found_false']} found=false"
        )


if __name__ == "__main__":
    main()
