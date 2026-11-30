#!/usr/bin/env python3
"""Generate a pair-wise T1 manifest for intrinsic defect detection.

Sends each defective requirement alone (N=1, like T1_ISO) alongside
a batch version (N=10) to measure the batch degradation effect for
intrinsic defects, mirroring the T2_PAIR experiment.

Usage::

    python scripts/build_pairwise_t1.py
"""

import json
import random
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    corpus_dir = root / "corpus"

    with open(corpus_dir / "base_requirements.json", encoding="utf-8") as f:
        base = json.load(f)
    base_ids = [r["id"] for r in base]

    with open(corpus_dir / "defect_variants.json", encoding="utf-8") as f:
        variants = json.load(f)

    rng = random.Random(42)
    runs = []

    prompt = (
        "You are a requirements analyst. Below is a numbered list of software "
        "requirements. Identify any single requirement that contains a quality "
        "defect (ambiguity, incompleteness, or lack of verifiability). For each "
        "defect found, respond with JSON: "
        '{"found": true, "req_id": "<ID>", "defect_type": "<type>", '
        '"explanation": "<brief>"}. '
        'If no defect exists, respond: {"found": false}.'
    )

    # Pick 12 variants (4 per type) for manageable run count
    by_type = {}
    for v in variants:
        by_type.setdefault(v["defect_type"], []).append(v)

    selected = []
    for dtype in ["ambiguity", "incompleteness", "unverifiable"]:
        selected.extend(rng.sample(by_type[dtype], 4))

    # N=1: just the defective requirement (same as T1_ISO but more variants)
    for var in selected:
        for rep in range(1, 3):
            run_id = f"T1_PAIR_iso_{var['variant_id']}_rep{rep}"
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

    # N=10: defective + 9 clean, defect at random position
    for var in selected:
        for rep in range(1, 3):
            fillers = rng.sample(
                [r for r in base_ids if r != var.get("base_id")], 9
            )
            pos = rng.randint(0, 9)
            reqs = list(fillers)
            reqs.insert(pos, var["variant_id"])

            run_id = f"T1_PAIR_batch10_{var['variant_id']}_rep{rep}"
            runs.append({
                "run_id": run_id,
                "task": "T1",
                "batch_size": 10,
                "params": {
                    "variant_id": var["variant_id"],
                    "defect_type": var["defect_type"],
                    "batch_size": 10,
                    "position": "random",
                    "repetition": rep,
                },
                "requirements": reqs,
                "target_ids": [var["variant_id"]],
                "prompt_template": "t1_default",
            })

    # Clean controls: N=1 and N=10 with no defect
    for i in range(8):
        # N=1 clean
        clean_req = rng.choice(base_ids)
        runs.append({
            "run_id": f"T1_PAIR_clean_iso_{i+1:02d}",
            "task": "T1_CLEAN",
            "batch_size": 1,
            "params": {"repetition": i + 1},
            "requirements": [clean_req],
            "target_ids": [],
            "prompt_template": "t1_default",
        })
        # N=10 clean
        clean_batch = rng.sample(base_ids, 10)
        runs.append({
            "run_id": f"T1_PAIR_clean_batch10_{i+1:02d}",
            "task": "T1_CLEAN",
            "batch_size": 10,
            "params": {"repetition": i + 1},
            "requirements": clean_batch,
            "target_ids": [],
            "prompt_template": "t1_default",
        })

    out_path = root / "runs" / "runs_pairwise_t1.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for run in runs:
            f.write(json.dumps(run, ensure_ascii=False) + "\n")

    by_task = {}
    for r in runs:
        by_task[r["task"]] = by_task.get(r["task"], 0) + 1

    print(f"Wrote {len(runs)} runs to {out_path}")
    for t, c in sorted(by_task.items()):
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
