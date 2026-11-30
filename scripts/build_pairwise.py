#!/usr/bin/env python3
"""Generate a pair-wise scanning manifest.

Instead of sending 120 requirements per call, sends only the
contradiction pair (2 requirements) to test whether per-pair
analysis improves detection accuracy.

Usage::

    python scripts/build_pairwise.py
"""

import json
import random
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    corpus_dir = root / "corpus"

    with open(corpus_dir / "contradiction_pairs.json", encoding="utf-8") as f:
        pairs = json.load(f)

    rng = random.Random(42)
    repetitions = 4
    runs = []

    prompt = (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. Identify any pair of requirements that contradict each "
        "other \u2014 meaning no single implementation can satisfy both. For each "
        "contradiction found, respond with a JSON object: "
        '{"found": true, "req_a": "<ID>", "req_b": "<ID>", '
        '"explanation": "<brief>"}. '
        'If no contradiction exists, respond: {"found": false}.'
    )

    for pair in pairs:
        for rep in range(1, repetitions + 1):
            # Randomize order of the pair
            ids = [pair["anchor_id"], pair["injected_id"]]
            if rng.random() > 0.5:
                ids = ids[::-1]

            run_id = f"T2_PAIR_pair{pair['pair_id'][-2:]}_rep{rep}"
            runs.append({
                "run_id": run_id,
                "task": "T2_PAIR",
                "batch_size": 2,
                "params": {
                    "pair_id": pair["pair_id"],
                    "repetition": rep,
                },
                "requirements": ids,
                "target_ids": [pair["anchor_id"], pair["injected_id"]],
                "prompt_template": "t2_default",
            })

    # Also add clean pairs (2 random clean requirements, no contradiction)
    with open(corpus_dir / "base_requirements.json", encoding="utf-8") as f:
        base = json.load(f)
    base_ids = [r["id"] for r in base]

    for i in range(16):  # 16 clean pairs
        pair_ids = rng.sample(base_ids, 2)
        run_id = f"T2_PAIR_CLEAN_{i+1:02d}"
        runs.append({
            "run_id": run_id,
            "task": "T2_CLEAN",
            "batch_size": 2,
            "params": {"pair_index": i + 1},
            "requirements": pair_ids,
            "target_ids": [],
            "prompt_template": "t2_default",
        })

    out_path = root / "runs" / "runs_pairwise.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for run in runs:
            f.write(json.dumps(run, ensure_ascii=False) + "\n")

    print(f"Wrote {len(runs)} pair-wise runs to {out_path}")
    print(f"  T2_PAIR: {sum(1 for r in runs if r['task'] == 'T2_PAIR')}")
    print(f"  T2_CLEAN: {sum(1 for r in runs if r['task'] == 'T2_CLEAN')}")


if __name__ == "__main__":
    main()
