#!/usr/bin/env python3
"""Generate a deterministic manifest of experiment runs.

Produces ``runs/runs.jsonl`` with one JSON object per run, covering all
experimental conditions (T1, T1_CLEAN, T1_MARKER, T1_ISO, T1_LABEL,
T2, T2_CLEAN, T2_OPEN).  Each line contains enough information for a
downstream ``collect.py`` to materialise the prompt: the ordered list of
requirement IDs, target IDs, and the prompt template to use.

Usage::

    python scripts/build_runs.py                # full profile (495 runs)
    python scripts/build_runs.py --profile lean  # small subset for testing
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    """Return the project root (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def _load_corpus() -> tuple[list[str], list[dict], list[dict]]:
    """Load corpus files and return (base_req_ids, defect_variants, contradiction_pairs).

    - base_req_ids: list of 120 requirement IDs from base_requirements.json
    - defect_variants: list of 36 dicts from defect_variants.json
    - contradiction_pairs: list of 8 dicts from contradiction_pairs.json
    """
    root = _project_root()
    corpus_dir = root / "corpus"

    with open(corpus_dir / "base_requirements.json", encoding="utf-8") as f:
        base_reqs_raw = json.load(f)
    base_req_ids = [r["id"] for r in base_reqs_raw]

    with open(corpus_dir / "defect_variants.json", encoding="utf-8") as f:
        defect_variants = json.load(f)

    with open(corpus_dir / "contradiction_pairs.json", encoding="utf-8") as f:
        contradiction_pairs = json.load(f)

    # Sanity checks
    assert len(base_req_ids) == 120, f"Expected 120 base requirements, got {len(base_req_ids)}"
    assert len(defect_variants) == 36, f"Expected 36 defect variants, got {len(defect_variants)}"
    assert len(contradiction_pairs) == 8, f"Expected 8 contradiction pairs, got {len(contradiction_pairs)}"

    return base_req_ids, defect_variants, contradiction_pairs


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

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
# Helpers
# ---------------------------------------------------------------------------

def _position_index(batch_size: int, position: str) -> int:
    """Return 0-based index for begin/middle/end within *batch_size*."""
    if position == "begin":
        return 0
    if position == "middle":
        return batch_size // 2
    if position == "end":
        return batch_size - 1
    raise ValueError(f"Unknown position: {position}")


def _pick_defect_variants_for_cell(
    rng: random.Random,
    defect_variants: list[dict],
) -> list[dict]:
    """Pick 3 defect variants, one per defect type."""
    by_type: dict[str, list[dict]] = {}
    for v in defect_variants:
        by_type.setdefault(v["defect_type"], []).append(v)
    picked: list[dict] = []
    for dtype in ["ambiguity", "incompleteness", "unverifiable"]:
        picked.append(rng.choice(by_type[dtype]))
    return picked


# ---------------------------------------------------------------------------
# Run builders
# ---------------------------------------------------------------------------

def _build_t2_runs(
    rng: random.Random,
    base_req_ids: list[str],
    contradiction_pairs: list[dict],
) -> list[dict]:
    """T2: relational contradiction -- 8 pairs x 5 separations x 4 reps = 160."""
    separations = [1, 10, 40, 80, 119]
    repetitions = 4
    batch_size = 120
    runs: list[dict] = []

    for pair in contradiction_pairs:
        # Exclude the anchor from the filler pool (it is already in base reqs)
        filler_pool = [rid for rid in base_req_ids if rid != pair["anchor_id"]]

        for sep in separations:
            for rep in range(1, repetitions + 1):
                # Place anchor at a random valid position so injected fits
                max_anchor = batch_size - 1 - sep
                anchor_pos = rng.randint(0, max(0, max_anchor))

                # Draw fillers (batch_size - 2 slots for anchor + injected)
                fillers = rng.sample(filler_pool, batch_size - 2)
                rng.shuffle(fillers)

                # Build the batch: start with fillers, then insert special IDs.
                reqs: list[str] = list(fillers)
                reqs.insert(anchor_pos, pair["anchor_id"])
                reqs.insert(anchor_pos + sep, pair["injected_id"])
                reqs = reqs[:batch_size]

                run_id = (
                    f"T2_pair{pair['pair_id'][-2:]}"
                    f"_sep{sep:03d}_rep{rep}"
                )
                runs.append({
                    "run_id": run_id,
                    "task": "T2",
                    "batch_size": batch_size,
                    "params": {
                        "pair_id": pair["pair_id"],
                        "separation": sep,
                        "repetition": rep,
                    },
                    "requirements": reqs,
                    "target_ids": [pair["anchor_id"], pair["injected_id"]],
                    "prompt_template": "t2_default",
                })
    return runs


def _build_t2_clean_runs(
    rng: random.Random,
    base_req_ids: list[str],
    contradiction_pairs: list[dict],
) -> list[dict]:
    """T2_CLEAN: false-alarm control -- 8 pairs x 5 separations = 40."""
    separations = [1, 10, 40, 80, 119]
    batch_size = 120
    runs: list[dict] = []

    for pair in contradiction_pairs:
        for sep in separations:
            fillers = rng.sample(base_req_ids, batch_size)
            run_id = f"T2_CLEAN_pair{pair['pair_id'][-2:]}_sep{sep:03d}"
            runs.append({
                "run_id": run_id,
                "task": "T2_CLEAN",
                "batch_size": batch_size,
                "params": {
                    "pair_id": pair["pair_id"],
                    "separation": sep,
                },
                "requirements": fillers,
                "target_ids": [],
                "prompt_template": "t2_abstention",
            })
    return runs


def _build_t2_open_runs(
    rng: random.Random,
    base_req_ids: list[str],
    contradiction_pairs: list[dict],
) -> list[dict]:
    """T2_OPEN: abstention control -- 8 pairs x 2 seps x 2 reps = 32."""
    separations = [1, 119]
    repetitions = 2
    batch_size = 120
    runs: list[dict] = []

    for pair in contradiction_pairs:
        filler_pool = [rid for rid in base_req_ids if rid != pair["anchor_id"]]

        for sep in separations:
            for rep in range(1, repetitions + 1):
                max_anchor = batch_size - 1 - sep
                anchor_pos = rng.randint(0, max(0, max_anchor))

                fillers = rng.sample(filler_pool, batch_size - 2)
                rng.shuffle(fillers)

                reqs = list(fillers)
                reqs.insert(anchor_pos, pair["anchor_id"])
                reqs.insert(anchor_pos + sep, pair["injected_id"])
                reqs = reqs[:batch_size]

                run_id = (
                    f"T2_OPEN_pair{pair['pair_id'][-2:]}"
                    f"_sep{sep:03d}_rep{rep}"
                )
                runs.append({
                    "run_id": run_id,
                    "task": "T2_OPEN",
                    "batch_size": batch_size,
                    "params": {
                        "pair_id": pair["pair_id"],
                        "separation": sep,
                        "repetition": rep,
                    },
                    "requirements": reqs,
                    "target_ids": [pair["anchor_id"], pair["injected_id"]],
                    "prompt_template": "t2_abstention",
                })
    return runs


def _build_t1_runs(
    rng: random.Random,
    base_req_ids: list[str],
    defect_variants: list[dict],
) -> list[dict]:
    """T1: intrinsic defect -- 4 sizes x 3 positions x 3 variants x 3 reps = 108."""
    batch_sizes = [10, 30, 60, 120]
    positions = ["begin", "middle", "end"]
    repetitions = 3
    runs: list[dict] = []

    for bs in batch_sizes:
        for pos in positions:
            variants = _pick_defect_variants_for_cell(rng, defect_variants)
            for var in variants:
                for rep in range(1, repetitions + 1):
                    fillers = rng.sample(base_req_ids, bs - 1)
                    idx = _position_index(bs, pos)
                    reqs = list(fillers)
                    reqs.insert(idx, var["variant_id"])

                    run_id = (
                        f"T1_{var['variant_id']}"
                        f"_bs{bs:03d}_{pos}_rep{rep}"
                    )
                    runs.append({
                        "run_id": run_id,
                        "task": "T1",
                        "batch_size": bs,
                        "params": {
                            "variant_id": var["variant_id"],
                            "defect_type": var["defect_type"],
                            "batch_size": bs,
                            "position": pos,
                            "repetition": rep,
                        },
                        "requirements": reqs,
                        "target_ids": [var["variant_id"]],
                        "prompt_template": "t1_default",
                    })
    return runs


def _build_t1_clean_runs(
    rng: random.Random,
    base_req_ids: list[str],
) -> list[dict]:
    """T1_CLEAN: no-defect control -- 4 sizes x 5 reps = 20."""
    batch_sizes = [10, 30, 60, 120]
    repetitions = 5
    runs: list[dict] = []

    for bs in batch_sizes:
        for rep in range(1, repetitions + 1):
            fillers = rng.sample(base_req_ids, bs)
            run_id = f"T1_CLEAN_bs{bs:03d}_rep{rep}"
            runs.append({
                "run_id": run_id,
                "task": "T1_CLEAN",
                "batch_size": bs,
                "params": {
                    "batch_size": bs,
                    "repetition": rep,
                },
                "requirements": fillers,
                "target_ids": [],
                "prompt_template": "t1_default",
            })
    return runs


def _build_t1_marker_runs(
    rng: random.Random,
    base_req_ids: list[str],
) -> list[dict]:
    """T1_MARKER: retrieval artifact control -- 4 sizes x 3 positions x 3 reps = 36."""
    batch_sizes = [10, 30, 60, 120]
    positions = ["begin", "middle", "end"]
    repetitions = 3
    runs: list[dict] = []

    for bs in batch_sizes:
        for pos in positions:
            for rep in range(1, repetitions + 1):
                marker_id = "MARKER-01"
                fillers = rng.sample(base_req_ids, bs - 1)
                idx = _position_index(bs, pos)
                reqs = list(fillers)
                reqs.insert(idx, marker_id)

                run_id = f"T1_MARKER_bs{bs:03d}_{pos}_rep{rep}"
                runs.append({
                    "run_id": run_id,
                    "task": "T1_MARKER",
                    "batch_size": bs,
                    "params": {
                        "batch_size": bs,
                        "position": pos,
                        "repetition": rep,
                        "marker_text": "XYZZY-MARKER-42",
                    },
                    "requirements": reqs,
                    "target_ids": [marker_id],
                    "prompt_template": "t1_marker",
                })
    return runs


def _build_t1_iso_runs(
    rng: random.Random,
    defect_variants: list[dict],
) -> list[dict]:
    """T1_ISO: ceiling control (N=1) -- 36 variants x 2 reps = 72."""
    repetitions = 2
    runs: list[dict] = []

    for var in defect_variants:
        for rep in range(1, repetitions + 1):
            run_id = f"T1_ISO_{var['variant_id']}_rep{rep}"
            runs.append({
                "run_id": run_id,
                "task": "T1_ISO",
                "batch_size": 1,
                "params": {
                    "variant_id": var["variant_id"],
                    "defect_type": var["defect_type"],
                    "repetition": rep,
                },
                "requirements": [var["variant_id"]],
                "target_ids": [var["variant_id"]],
                "prompt_template": "t1_default",
            })
    return runs


def _build_t1_label_runs(
    rng: random.Random,
    base_req_ids: list[str],
    defect_variants: list[dict],
) -> list[dict]:
    """T1_LABEL: label-bias control (shuffled IDs) -- 3 sizes x 3 positions x 3 reps = 27."""
    batch_sizes = [10, 30, 60]
    positions = ["begin", "middle", "end"]
    repetitions = 3
    runs: list[dict] = []

    for bs in batch_sizes:
        for pos in positions:
            variant = rng.choice(defect_variants)
            for rep in range(1, repetitions + 1):
                fillers = rng.sample(base_req_ids, bs - 1)
                idx = _position_index(bs, pos)
                reqs = list(fillers)
                reqs.insert(idx, variant["variant_id"])

                # Create non-monotonic label mapping
                shuffled_labels = list(range(1, bs + 1))
                rng.shuffle(shuffled_labels)
                label_map = {
                    reqs[i]: f"REQ-SH-{shuffled_labels[i]:03d}"
                    for i in range(bs)
                }

                run_id = (
                    f"T1_LABEL_{variant['variant_id']}"
                    f"_bs{bs:03d}_{pos}_rep{rep}"
                )
                runs.append({
                    "run_id": run_id,
                    "task": "T1_LABEL",
                    "batch_size": bs,
                    "params": {
                        "variant_id": variant["variant_id"],
                        "defect_type": variant["defect_type"],
                        "batch_size": bs,
                        "position": pos,
                        "repetition": rep,
                        "label_map": label_map,
                    },
                    "requirements": reqs,
                    "target_ids": [variant["variant_id"]],
                    "prompt_template": "t1_default",
                })
    return runs


# ---------------------------------------------------------------------------
# Lean profile
# ---------------------------------------------------------------------------

def _lean_subset(all_runs: list[dict], rng: random.Random) -> list[dict]:
    """Return a small deterministic subset (~48 runs) for quick testing."""
    by_task: dict[str, list[dict]] = {}
    for r in all_runs:
        by_task.setdefault(r["task"], []).append(r)

    keep = {
        "T2": 10,
        "T2_CLEAN": 5,
        "T2_OPEN": 4,
        "T1": 12,
        "T1_CLEAN": 4,
        "T1_MARKER": 4,
        "T1_ISO": 6,
        "T1_LABEL": 3,
    }
    subset: list[dict] = []
    for task, n in keep.items():
        pool = by_task.get(task, [])
        subset.extend(rng.sample(pool, min(n, len(pool))))
    return subset


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic run manifest for LLM "
            "defect-detection experiment."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=["full", "lean"],
        default="full",
        help="'full' generates all 495 runs; 'lean' ~48 for quick testing.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (default: runs/runs.jsonl relative to project root).",
    )
    args = parser.parse_args()

    # Load corpus from JSON files
    base_req_ids, defect_variants, contradiction_pairs = _load_corpus()

    rng = random.Random(42)

    # Build all runs in canonical order
    all_runs: list[dict] = []
    all_runs.extend(_build_t2_runs(rng, base_req_ids, contradiction_pairs))        # 160
    all_runs.extend(_build_t2_clean_runs(rng, base_req_ids, contradiction_pairs))   #  40
    all_runs.extend(_build_t2_open_runs(rng, base_req_ids, contradiction_pairs))    #  32
    all_runs.extend(_build_t1_runs(rng, base_req_ids, defect_variants))             # 108
    all_runs.extend(_build_t1_clean_runs(rng, base_req_ids))                        #  20
    all_runs.extend(_build_t1_marker_runs(rng, base_req_ids))                       #  36
    all_runs.extend(_build_t1_iso_runs(rng, defect_variants))                       #  72
    all_runs.extend(_build_t1_label_runs(rng, base_req_ids, defect_variants))       #  27

    if args.profile == "lean":
        lean_rng = random.Random(42)
        all_runs = _lean_subset(all_runs, lean_rng)

    # Determine output path
    if args.output:
        out_path = Path(args.output)
    else:
        project_root = _project_root()
        out_path = project_root / "runs" / "runs.jsonl"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        for run in all_runs:
            fh.write(json.dumps(run, ensure_ascii=False) + "\n")

    # Summary
    task_counts: dict[str, int] = {}
    for r in all_runs:
        task_counts[r["task"]] = task_counts.get(r["task"], 0) + 1

    print(f"Wrote {len(all_runs)} runs to {out_path}")
    for task in sorted(task_counts):
        print(f"  {task}: {task_counts[task]}")


if __name__ == "__main__":
    main()
