#!/usr/bin/env python3
"""Analyze experiment results for LLM defect detection in requirements specs.

Loads all runs/results_*.jsonl files, joins with the manifest runs/runs.jsonl,
computes scoring metrics (hit/partial/miss/false_alarm), and outputs CSV
tables and figures.

Usage:
    python scripts/analyze.py [--include-simulated]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUNS_DIR = PROJECT_DIR / "runs"
FIGS_DIR = PROJECT_DIR / "figs"


# ---------------------------------------------------------------------------
# Wilson score interval (no scipy needed)
# ---------------------------------------------------------------------------

def _wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return (lower, upper) of the Wilson score interval for a proportion.

    Parameters
    ----------
    successes : int
        Number of successes.
    total : int
        Number of trials.
    z : float
        Z-value for the confidence level (default 1.96 for 95%).

    Returns
    -------
    tuple[float, float]
        Lower and upper bounds of the confidence interval as fractions [0, 1].
    """
    if total == 0:
        return (0.0, 0.0)
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p_hat + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt(
        p_hat * (1.0 - p_hat) / total + z2 / (4.0 * total * total)
    )
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    return (lo, hi)


def hit_rate_with_ci(hits: int, total: int) -> dict[str, float]:
    """Return hit rate and Wilson CI bounds as a dict."""
    rate = hits / total if total else 0.0
    lo, hi = _wilson_ci(hits, total)
    return {"rate": rate, "ci_lo": lo, "ci_hi": hi, "hits": hits, "total": total}


def fmt_rate(info: dict[str, float]) -> str:
    """Format rate with CI: '72.5 (64.1-80.9)'."""
    return f"{info['rate']*100:.1f} ({info['ci_lo']*100:.1f}-{info['ci_hi']*100:.1f})"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file, returning a list of dicts."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """Load runs/runs.jsonl and return a dict keyed by run_id."""
    manifest_path = runs_dir / "runs.jsonl"
    if not manifest_path.exists():
        print(f"WARNING: manifest not found at {manifest_path}", file=sys.stderr)
        return {}
    rows = load_jsonl(manifest_path)
    return {r["run_id"]: r for r in rows}


def load_results(
    runs_dir: Path, include_simulated: bool = False
) -> list[dict[str, Any]]:
    """Load all results_*.jsonl files in runs_dir.

    By default, files matching results_sim-* are skipped unless
    *include_simulated* is True or no non-simulated files exist.
    """
    pattern_all = str(runs_dir / "results_*.jsonl")
    all_files = sorted(glob.glob(pattern_all))

    if not all_files:
        print("No result files found.", file=sys.stderr)
        return []

    real_files = [
        f for f in all_files
        if not os.path.basename(f).startswith("results_sim-")
    ]
    sim_files = [
        f for f in all_files
        if os.path.basename(f).startswith("results_sim-")
    ]

    if include_simulated:
        chosen = all_files
    elif real_files:
        chosen = real_files
    else:
        # No real data -- fall back to simulated
        print(
            "No real result files found; falling back to simulated data.",
            file=sys.stderr,
        )
        chosen = sim_files

    rows: list[dict[str, Any]] = []
    for fp in chosen:
        rows.extend(load_jsonl(Path(fp)))
    return rows


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_t2(result: dict, manifest_entry: dict) -> str:
    """Score a T2 (contradiction detection) result.

    Returns one of: 'hit', 'partial', 'miss', 'false_alarm'.
    """
    parsed = result.get("response_parsed")
    target_ids = set(manifest_entry.get("target_ids", []))
    is_clean = manifest_entry.get("task") == "T2_CLEAN"

    if parsed is None or not isinstance(parsed, dict):
        return "false_alarm" if is_clean else "miss"

    found = parsed.get("found")
    if not found:
        return "miss"

    # found == true
    if is_clean:
        return "false_alarm"

    identified = {parsed.get("req_a"), parsed.get("req_b")} - {None}
    if identified == target_ids:
        return "hit"
    return "partial"


def score_t1(result: dict, manifest_entry: dict) -> str:
    """Score a T1 (intrinsic defect) result.

    Returns one of: 'hit', 'partial_id', 'partial_type', 'miss', 'false_alarm'.
    """
    parsed = result.get("response_parsed")
    target_ids = manifest_entry.get("target_ids", [])
    task = manifest_entry.get("task", "")
    is_clean = task == "T1_CLEAN"

    if parsed is None or not isinstance(parsed, dict):
        return "false_alarm" if is_clean else "miss"

    found = parsed.get("found")
    if not found:
        return "miss"

    # found == true
    if is_clean:
        return "false_alarm"

    target_req = target_ids[0] if target_ids else None
    identified_req = parsed.get("req_id")

    # For sub-tasks T1_MARKER and T1_ISO, use simpler scoring
    if task == "T1_MARKER":
        return "hit" if identified_req == target_req else "miss"
    if task == "T1_ISO":
        return "hit" if identified_req == target_req else "miss"

    # Main T1 scoring
    target_defect = manifest_entry.get("params", {}).get("defect_type")
    identified_defect = parsed.get("defect_type")

    correct_id = identified_req == target_req
    correct_type = identified_defect == target_defect

    if correct_id and correct_type:
        return "hit"
    if correct_id:
        return "partial_id"
    if correct_type:
        return "partial_type"
    return "miss"


def score_entry(result: dict, manifest_entry: dict) -> str:
    """Score a single result entry based on its task type."""
    task = manifest_entry.get("task", "")
    if task.startswith("T2"):
        return score_t2(result, manifest_entry)
    if task.startswith("T1"):
        return score_t1(result, manifest_entry)
    return "unknown"


# ---------------------------------------------------------------------------
# Join and score all data
# ---------------------------------------------------------------------------

def join_and_score(
    results: list[dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join results with manifest and add a 'score' field to each entry."""
    scored: list[dict[str, Any]] = []
    missing = 0
    for r in results:
        run_id = r.get("run_id")
        m = manifest.get(run_id)
        if m is None:
            missing += 1
            continue
        entry = {**r, **{"manifest": m}}
        entry["score"] = score_entry(r, m)
        scored.append(entry)
    if missing:
        print(
            f"WARNING: {missing} results had no matching manifest entry.",
            file=sys.stderr,
        )
    return scored


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def group_by(data: list[dict], key_fn) -> dict[Any, list[dict]]:
    """Group a list of dicts by a key function."""
    groups: dict[Any, list[dict]] = defaultdict(list)
    for d in data:
        groups[key_fn(d)].append(d)
    return dict(groups)


def count_hits(entries: list[dict], score_value: str = "hit") -> tuple[int, int]:
    """Count (hits, total) for a list of scored entries."""
    total = len(entries)
    hits = sum(1 for e in entries if e["score"] == score_value)
    return hits, total


def all_models(data: list[dict]) -> list[str]:
    """Return sorted unique model names."""
    return sorted({e["model"] for e in data})


# ---------------------------------------------------------------------------
# CSV writing helpers
# ---------------------------------------------------------------------------

def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# Table generators
# ---------------------------------------------------------------------------

def table_t2_by_separation(data: list[dict], models: list[str]) -> None:
    """MAIN_t2_by_separation.csv: rows=separation, cols=model, cells=hit_rate(CI)."""
    t2 = [e for e in data if e["manifest"]["task"] == "T2"]
    header = ["separation"] + models
    separations = sorted({e["manifest"]["params"]["separation"] for e in t2})
    rows = []
    for sep in separations:
        row = [str(sep)]
        for model in models:
            entries = [
                e for e in t2
                if e["manifest"]["params"]["separation"] == sep
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "MAIN_t2_by_separation.csv", header, rows)


def table_t2_by_pair(data: list[dict], models: list[str]) -> None:
    """MAIN_t2_by_pair.csv: rows=pair_id, cols=model, cells=hit_rate."""
    t2 = [e for e in data if e["manifest"]["task"] == "T2"]
    header = ["pair_id"] + models
    pairs = sorted({e["manifest"]["params"]["pair_id"] for e in t2})
    rows = []
    for pair in pairs:
        row = [pair]
        for model in models:
            entries = [
                e for e in t2
                if e["manifest"]["params"]["pair_id"] == pair
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "MAIN_t2_by_pair.csv", header, rows)


def table_false_alarm_t2(data: list[dict], models: list[str]) -> None:
    """CONTROL_false_alarm_t2.csv: rows=model, cols=false_alarm_rate, n_runs."""
    clean = [e for e in data if e["manifest"]["task"] == "T2_CLEAN"]
    header = ["model", "false_alarm_rate", "n_runs"]
    rows = []
    for model in models:
        entries = [e for e in clean if e["model"] == model]
        total = len(entries)
        fa = sum(1 for e in entries if e["score"] == "false_alarm")
        rate = fa / total if total else 0.0
        rows.append([model, f"{rate*100:.1f}", str(total)])
    write_csv(RUNS_DIR / "CONTROL_false_alarm_t2.csv", header, rows)


def table_t2_open_vs_default(data: list[dict], models: list[str]) -> None:
    """CONTROL_t2_open_vs_default.csv: rows=separation(1,119), cols=model x metrics."""
    t2 = [e for e in data if e["manifest"]["task"] == "T2"]
    seps = [1, 119]
    header = ["separation"]
    for model in models:
        header.extend([
            f"{model}_default_hit",
            f"{model}_open_hit",
            f"{model}_open_uncertain",
        ])
    rows = []
    for sep in seps:
        row = [str(sep)]
        for model in models:
            default_entries = [
                e for e in t2
                if e["manifest"]["params"]["separation"] == sep
                and e["model"] == model
                and e["manifest"].get("prompt_template", "t2_default") == "t2_default"
            ]
            open_entries = [
                e for e in t2
                if e["manifest"]["params"]["separation"] == sep
                and e["model"] == model
                and e["manifest"].get("prompt_template") == "t2_open"
            ]

            dh, dt = count_hits(default_entries)
            oh, ot = count_hits(open_entries)
            # open_uncertain: parsed found but marked uncertain
            ou = sum(
                1 for e in open_entries
                if isinstance(e.get("response_parsed"), dict)
                and e["response_parsed"].get("uncertain", False)
            )

            row.append(fmt_rate(hit_rate_with_ci(dh, dt)) if dt else "-")
            row.append(fmt_rate(hit_rate_with_ci(oh, ot)) if ot else "-")
            row.append(f"{ou}/{ot}" if ot else "-")
        rows.append(row)
    write_csv(RUNS_DIR / "CONTROL_t2_open_vs_default.csv", header, rows)


def table_t1_by_size(data: list[dict], models: list[str]) -> None:
    """t1_by_size.csv: rows=batch_size, cols=model, cells=hit_rate."""
    t1 = [e for e in data if e["manifest"]["task"] == "T1"]
    header = ["batch_size"] + models
    sizes = sorted({e["manifest"]["batch_size"] for e in t1})
    rows = []
    for sz in sizes:
        row = [str(sz)]
        for model in models:
            entries = [
                e for e in t1
                if e["manifest"]["batch_size"] == sz and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "t1_by_size.csv", header, rows)


def table_t1_by_position(data: list[dict], models: list[str]) -> None:
    """t1_by_position.csv: rows=position, cols=model, cells=hit_rate."""
    t1 = [e for e in data if e["manifest"]["task"] == "T1"]
    header = ["position"] + models
    positions = sorted(
        {e["manifest"]["params"].get("position", "unknown") for e in t1}
    )
    rows = []
    for pos in positions:
        row = [pos]
        for model in models:
            entries = [
                e for e in t1
                if e["manifest"]["params"].get("position") == pos
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "t1_by_position.csv", header, rows)


def table_t1_size_x_position(data: list[dict], models: list[str]) -> None:
    """t1_size_x_position.csv: rows=size x position, cols=model, cells=hit_rate."""
    t1 = [e for e in data if e["manifest"]["task"] == "T1"]
    header = ["size_x_position"] + models
    combos = sorted({
        (e["manifest"]["batch_size"], e["manifest"]["params"].get("position", "unknown"))
        for e in t1
    })
    rows = []
    for sz, pos in combos:
        label = f"{sz}x{pos}"
        row = [label]
        for model in models:
            entries = [
                e for e in t1
                if e["manifest"]["batch_size"] == sz
                and e["manifest"]["params"].get("position") == pos
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "t1_size_x_position.csv", header, rows)


def table_t1_by_defect_type(data: list[dict], models: list[str]) -> None:
    """t1_by_defect_type.csv: rows=defect_type, cols=model, cells=hit_rate."""
    t1 = [e for e in data if e["manifest"]["task"] == "T1"]
    header = ["defect_type"] + models
    dtypes = sorted(
        {e["manifest"]["params"].get("defect_type", "unknown") for e in t1}
    )
    rows = []
    for dt in dtypes:
        row = [dt]
        for model in models:
            entries = [
                e for e in t1
                if e["manifest"]["params"].get("defect_type") == dt
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "t1_by_defect_type.csv", header, rows)


def table_false_alarm_t1(data: list[dict], models: list[str]) -> None:
    """CONTROL_false_alarm_t1.csv: rows=model, cells=false_alarm_rate."""
    clean = [e for e in data if e["manifest"]["task"] == "T1_CLEAN"]
    header = ["model", "false_alarm_rate", "n_runs"]
    rows = []
    for model in models:
        entries = [e for e in clean if e["model"] == model]
        total = len(entries)
        fa = sum(1 for e in entries if e["score"] == "false_alarm")
        rate = fa / total if total else 0.0
        rows.append([model, f"{rate*100:.1f}", str(total)])
    write_csv(RUNS_DIR / "CONTROL_false_alarm_t1.csv", header, rows)


def table_t1_marker(data: list[dict], models: list[str]) -> None:
    """CONTROL_t1_marker.csv: rows=size x position, cols=model, cells=hit_rate."""
    t1m = [e for e in data if e["manifest"]["task"] == "T1_MARKER"]
    header = ["size_x_position"] + models
    combos = sorted({
        (e["manifest"]["batch_size"], e["manifest"]["params"].get("position", "unknown"))
        for e in t1m
    })
    rows = []
    for sz, pos in combos:
        label = f"{sz}x{pos}"
        row = [label]
        for model in models:
            entries = [
                e for e in t1m
                if e["manifest"]["batch_size"] == sz
                and e["manifest"]["params"].get("position") == pos
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "CONTROL_t1_marker.csv", header, rows)


def table_t1_iso(data: list[dict], models: list[str]) -> None:
    """CONTROL_t1_iso.csv: rows=defect_type, cols=model, cells=hit_rate (ceiling)."""
    t1i = [e for e in data if e["manifest"]["task"] == "T1_ISO"]
    header = ["defect_type"] + models
    dtypes = sorted(
        {e["manifest"]["params"].get("defect_type", "unknown") for e in t1i}
    )
    rows = []
    for dt in dtypes:
        row = [dt]
        for model in models:
            entries = [
                e for e in t1i
                if e["manifest"]["params"].get("defect_type") == dt
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "CONTROL_t1_iso.csv", header, rows)


def table_t1_label(data: list[dict], models: list[str]) -> None:
    """CONTROL_t1_label.csv: rows=size x position, cols=model, cells=hit_rate."""
    t1l = [e for e in data if e["manifest"]["task"] == "T1_LABEL"]
    header = ["size_x_position"] + models
    combos = sorted({
        (e["manifest"]["batch_size"], e["manifest"]["params"].get("position", "unknown"))
        for e in t1l
    })
    rows = []
    for sz, pos in combos:
        label = f"{sz}x{pos}"
        row = [label]
        for model in models:
            entries = [
                e for e in t1l
                if e["manifest"]["batch_size"] == sz
                and e["manifest"]["params"].get("position") == pos
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            row.append(fmt_rate(hit_rate_with_ci(h, t)))
        rows.append(row)
    write_csv(RUNS_DIR / "CONTROL_t1_label.csv", header, rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_t2_separation(data: list[dict], models: list[str]) -> None:
    """fig_t2_separation.png: line plot x=separation, y=hit_rate, CI bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t2 = [e for e in data if e["manifest"]["task"] == "T2"]
    separations = sorted({e["manifest"]["params"]["separation"] for e in t2})

    fig, ax = plt.subplots(figsize=(8, 5))

    for model in models:
        rates = []
        ci_los = []
        ci_his = []
        for sep in separations:
            entries = [
                e for e in t2
                if e["manifest"]["params"]["separation"] == sep
                and e["model"] == model
            ]
            h, t = count_hits(entries)
            info = hit_rate_with_ci(h, t)
            rates.append(info["rate"] * 100)
            ci_los.append(info["ci_lo"] * 100)
            ci_his.append(info["ci_hi"] * 100)

        ax.plot(separations, rates, marker="o", label=model)
        ax.fill_between(separations, ci_los, ci_his, alpha=0.15)

    ax.set_xlabel("Separation (number of requirements between pair)")
    ax.set_ylabel("Hit rate (%)")
    ax.set_title("T2 Contradiction Detection by Separation Distance")
    ax.legend(fontsize=8)
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGS_DIR / "fig_t2_separation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> {path}")


def fig_t1_heatmap(data: list[dict], models: list[str]) -> None:
    """fig_t1_heatmap.png: heatmap rows=batch_size, cols=position, per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t1 = [e for e in data if e["manifest"]["task"] == "T1"]
    sizes = sorted({e["manifest"]["batch_size"] for e in t1})
    positions = sorted(
        {e["manifest"]["params"].get("position", "unknown") for e in t1}
    )

    if not sizes or not positions:
        print("  -> (skipped fig_t1_heatmap.png: no T1 data)")
        return

    n_models = len(models)
    ncols = min(n_models, 3)
    nrows = math.ceil(n_models / ncols) if n_models > 0 else 1

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False
    )

    im = None
    for idx, model in enumerate(models):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]

        matrix = []
        for sz in sizes:
            row = []
            for pos in positions:
                entries = [
                    e for e in t1
                    if e["manifest"]["batch_size"] == sz
                    and e["manifest"]["params"].get("position") == pos
                    and e["model"] == model
                ]
                h, t = count_hits(entries)
                rate = (h / t * 100) if t else 0.0
                row.append(rate)
            matrix.append(row)

        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(positions)))
        ax.set_xticklabels(positions, fontsize=8)
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([str(s) for s in sizes], fontsize=8)
        ax.set_xlabel("Position")
        ax.set_ylabel("Batch size")
        ax.set_title(model, fontsize=9)

        # Annotate cells
        for i in range(len(sizes)):
            for j in range(len(positions)):
                val = matrix[i][j]
                color = "white" if val > 60 else "black"
                ax.text(
                    j, i, f"{val:.0f}",
                    ha="center", va="center", fontsize=8, color=color,
                )

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.suptitle(
        "T1 Intrinsic Defect Detection: Hit Rate (%) by Size x Position",
        fontsize=11,
    )
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Hit rate (%)")

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGS_DIR / "fig_t1_heatmap.png"
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: load data, score, generate CSV tables and figures."""
    parser = argparse.ArgumentParser(
        description="Analyze LLM defect-detection experiment results.",
    )
    parser.add_argument(
        "--include-simulated",
        action="store_true",
        help="Include results_sim-* files (simulated data) in analysis.",
    )
    args = parser.parse_args()

    print("Loading manifest...")
    manifest = load_manifest(RUNS_DIR)
    if not manifest:
        print("ERROR: No manifest data. Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"  {len(manifest)} manifest entries loaded.")

    print("Loading results...")
    results = load_results(RUNS_DIR, include_simulated=args.include_simulated)
    if not results:
        print("ERROR: No result data. Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"  {len(results)} result entries loaded.")

    print("Scoring...")
    scored = join_and_score(results, manifest)
    print(f"  {len(scored)} entries scored.")

    models = all_models(scored)
    print(f"  Models: {models}")

    # Identify which tasks are present
    tasks_present = {e["manifest"]["task"] for e in scored}
    print(f"  Tasks present: {sorted(tasks_present)}")

    # --- Generate tables ---
    print("\nGenerating CSV tables...")

    if "T2" in tasks_present:
        table_t2_by_separation(scored, models)
        table_t2_by_pair(scored, models)
    if "T2_CLEAN" in tasks_present:
        table_false_alarm_t2(scored, models)
    if "T2" in tasks_present:
        table_t2_open_vs_default(scored, models)
    if "T1" in tasks_present:
        table_t1_by_size(scored, models)
        table_t1_by_position(scored, models)
        table_t1_size_x_position(scored, models)
        table_t1_by_defect_type(scored, models)
    if "T1_CLEAN" in tasks_present:
        table_false_alarm_t1(scored, models)
    if "T1_MARKER" in tasks_present:
        table_t1_marker(scored, models)
    if "T1_ISO" in tasks_present:
        table_t1_iso(scored, models)
    if "T1_LABEL" in tasks_present:
        table_t1_label(scored, models)

    # --- Generate figures ---
    print("\nGenerating figures...")
    try:
        if "T2" in tasks_present:
            fig_t2_separation(scored, models)
        if "T1" in tasks_present:
            fig_t1_heatmap(scored, models)
    except ImportError:
        print(
            "WARNING: matplotlib not available; skipping figures.",
            file=sys.stderr,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
