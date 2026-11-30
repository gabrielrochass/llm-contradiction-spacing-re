#!/usr/bin/env python3
"""Extended statistical analyses for the LLM defect detection experiment.

Computes:
  1. Spearman rank correlation (T2 separation distance x hit rate) per model
  2. Parse failure rate per model x task type
  3. Cohen's kappa between model pairs on T2 runs (hit/miss binary)
  4. False alarm qualitative analysis for T2_CLEAN

Usage:
    python scripts/extended_analysis.py
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUNS_DIR = PROJECT_DIR / "runs"


# ---------------------------------------------------------------------------
# Data loading (reused from analyze.py)
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest() -> dict[str, dict[str, Any]]:
    rows = load_jsonl(RUNS_DIR / "runs.jsonl")
    return {r["run_id"]: r for r in rows}


def load_results() -> list[dict[str, Any]]:
    import glob
    rows: list[dict[str, Any]] = []
    for fp in sorted(glob.glob(str(RUNS_DIR / "results_*.jsonl"))):
        if os.path.basename(fp).startswith("results_sim-"):
            continue
        rows.extend(load_jsonl(Path(fp)))
    return rows


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def is_hit_t2(result: dict, manifest_entry: dict) -> bool:
    """Return True if the T2 result is a 'hit' (found the correct pair)."""
    parsed = result.get("response_parsed")
    target_ids = set(manifest_entry.get("target_ids", []))
    if parsed is None or not isinstance(parsed, dict):
        return False
    if not parsed.get("found"):
        return False
    identified = {parsed.get("req_a"), parsed.get("req_b")} - {None}
    return identified == target_ids


def is_found(result: dict) -> bool:
    """Return True if model reported found=true (regardless of correctness)."""
    parsed = result.get("response_parsed")
    if parsed is None or not isinstance(parsed, dict):
        return False
    return bool(parsed.get("found"))


# ---------------------------------------------------------------------------
# 1. Spearman rank correlation (stdlib implementation)
# ---------------------------------------------------------------------------

def _assign_ranks(values: list[float]) -> list[float]:
    """Assign average ranks to values, handling ties."""
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> tuple[float, float]:
    """Compute Spearman rank correlation coefficient and approximate p-value.

    Uses the t-distribution approximation for significance testing:
        t = rho * sqrt((n-2) / (1 - rho^2))
    with n-2 degrees of freedom.

    Returns (rho, p_value).
    """
    n = len(x)
    if n < 3:
        return (0.0, 1.0)

    rx = _assign_ranks(x)
    ry = _assign_ranks(y)

    # Pearson correlation on ranks
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n

    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    den_x = math.sqrt(sum((rx[i] - mean_rx) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ry[i] - mean_ry) ** 2 for i in range(n)))

    if den_x == 0 or den_y == 0:
        return (0.0, 1.0)

    rho = num / (den_x * den_y)

    # t-test approximation for p-value
    if abs(rho) >= 1.0:
        p_value = 0.0
    else:
        t_stat = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
        # Two-tailed p-value using incomplete beta function approximation
        p_value = _t_test_p_value(t_stat, n - 2)

    return (rho, p_value)


def _t_test_p_value(t: float, df: int) -> float:
    """Approximate two-tailed p-value for a t-statistic.

    Uses the regularized incomplete beta function relation:
        p = I_{df/(df+t^2)}(df/2, 1/2)

    Approximated via continued fraction for the incomplete beta function.
    """
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    a = df / 2.0
    b = 0.5
    p = _regularized_incomplete_beta(x, a, b)
    return p


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b).

    Uses the continued fraction representation (Lentz's method).
    """
    if x < 0.0 or x > 1.0:
        return 0.0
    if x == 0.0 or x == 1.0:
        return x

    # Use the symmetry relation if needed for convergence
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)

    # Log of the prefactor: x^a * (1-x)^b / (a * B(a,b))
    ln_prefactor = (
        a * math.log(x)
        + b * math.log(1.0 - x)
        - math.log(a)
        - _log_beta(a, b)
    )

    # Continued fraction (Lentz's modified method)
    cf = _beta_cf(x, a, b)

    return math.exp(ln_prefactor) * cf


def _log_beta(a: float, b: float) -> float:
    """Log of the beta function: ln(B(a,b)) = lgamma(a) + lgamma(b) - lgamma(a+b)."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_cf(x: float, a: float, b: float, max_iter: int = 200, tol: float = 1e-10) -> float:
    """Evaluate the continued fraction for the incomplete beta function."""
    # Lentz's method
    tiny = 1e-30
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d

    for m in range(1, max_iter + 1):
        # Even step: d_{2m}
        m2 = 2 * m
        num = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        f *= c * d

        # Odd step: d_{2m+1}
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        delta = c * d
        f *= delta

        if abs(delta - 1.0) < tol:
            break

    return f


def analysis_spearman(scored: list[dict], manifest: dict[str, dict], models: list[str]) -> None:
    """1. Spearman rank correlation: separation distance vs hit rate per model."""
    print("\n" + "=" * 70)
    print("1. SPEARMAN RANK CORRELATION: Separation Distance x Hit Rate (T2)")
    print("=" * 70)

    t2_manifest = {k: v for k, v in manifest.items() if v["task"] == "T2"}
    separations = sorted({v["params"]["separation"] for v in t2_manifest.values()})

    csv_rows = []

    for model in models:
        # Get results for this model's T2 runs
        model_results = [
            e for e in scored
            if e["model"] == model and e["run_id"] in t2_manifest
        ]

        # Compute hit rate per separation
        sep_rates = {}
        for sep in separations:
            entries = [
                e for e in model_results
                if t2_manifest[e["run_id"]]["params"]["separation"] == sep
            ]
            total = len(entries)
            hits = sum(1 for e in entries if is_hit_t2(e, t2_manifest[e["run_id"]]))
            sep_rates[sep] = hits / total if total > 0 else 0.0

        x = [float(s) for s in separations]
        y = [sep_rates[s] for s in separations]

        rho, p_val = spearman_rho(x, y)

        print(f"\n  Model: {model}")
        print(f"    Separations: {separations}")
        print(f"    Hit rates:   {[f'{r*100:.1f}%' for r in y]}")
        print(f"    Spearman rho = {rho:+.4f}")
        print(f"    p-value      = {p_val:.4f}")
        if p_val > 0.05:
            print(f"    -> NOT significant at alpha=0.05 (supports 'no monotonic spacing effect')")
        else:
            print(f"    -> Significant at alpha=0.05")

        csv_rows.append([model, f"{rho:.4f}", f"{p_val:.4f}"])

    write_csv(
        RUNS_DIR / "STAT_spearman_t2.csv",
        ["model", "rho", "p_value"],
        csv_rows,
    )


# ---------------------------------------------------------------------------
# 2. Parse failure rate per model x task
# ---------------------------------------------------------------------------

def analysis_parse_failures(results: list[dict], manifest: dict[str, dict], models: list[str]) -> None:
    """2. Parse failure rate: count null vs non-null response_parsed per model x task."""
    print("\n" + "=" * 70)
    print("2. PARSE FAILURE RATE PER MODEL x TASK")
    print("=" * 70)

    # Group by (model, task)
    task_set = sorted({v["task"] for v in manifest.values()})
    csv_rows = []

    for model in models:
        for task in task_set:
            task_run_ids = {k for k, v in manifest.items() if v["task"] == task}
            entries = [
                r for r in results
                if r["model"] == model and r["run_id"] in task_run_ids
            ]
            total = len(entries)
            parsed_ok = sum(
                1 for e in entries
                if e.get("response_parsed") is not None
                and isinstance(e.get("response_parsed"), dict)
            )
            parsed_fail = total - parsed_ok
            fail_rate = parsed_fail / total if total > 0 else 0.0

            csv_rows.append([
                model, task, str(total), str(parsed_ok), str(parsed_fail),
                f"{fail_rate*100:.1f}",
            ])

            if parsed_fail > 0:
                print(f"  {model:45s} | {task:10s} | {parsed_fail}/{total} failures ({fail_rate*100:.1f}%)")

    # Also print summary
    print("\n  Summary (models with zero failures across all tasks not shown above)")

    write_csv(
        RUNS_DIR / "STAT_parse_failures.csv",
        ["model", "task", "total", "parsed_ok", "parsed_fail", "fail_rate"],
        csv_rows,
    )


# ---------------------------------------------------------------------------
# 3. Cohen's kappa between model pairs on T2 runs
# ---------------------------------------------------------------------------

def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> tuple[float, float]:
    """Compute Cohen's kappa for two binary raters.

    kappa = (po - pe) / (1 - pe)

    Returns (kappa, agreement_rate).
    """
    n = len(labels_a)
    if n == 0:
        return (0.0, 0.0)

    # Observed agreement
    agree = sum(1 for i in range(n) if labels_a[i] == labels_b[i])
    po = agree / n

    # Expected agreement by chance
    # P(both=1) + P(both=0)
    p_a1 = sum(labels_a) / n
    p_b1 = sum(labels_b) / n
    pe = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)

    if pe == 1.0:
        kappa = 1.0 if po == 1.0 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)

    return (kappa, po)


def analysis_cohen_kappa(scored: list[dict], manifest: dict[str, dict], models: list[str]) -> None:
    """3. Cohen's kappa for T2 runs between each model pair."""
    print("\n" + "=" * 70)
    print("3. COHEN'S KAPPA: Inter-Model Agreement on T2 (Binary Hit/Miss)")
    print("=" * 70)

    t2_run_ids = sorted(k for k, v in manifest.items() if v["task"] == "T2")
    t2_manifest = {k: v for k, v in manifest.items() if v["task"] == "T2"}

    # Build hit/miss vector per model
    model_vectors: dict[str, dict[str, int]] = {}
    for model in models:
        model_results = {
            e["run_id"]: e
            for e in scored
            if e["model"] == model and e["run_id"] in t2_manifest
        }
        vec = {}
        for rid in t2_run_ids:
            if rid in model_results:
                vec[rid] = 1 if is_hit_t2(model_results[rid], t2_manifest[rid]) else 0
            else:
                vec[rid] = 0  # missing = miss
        model_vectors[model] = vec

    csv_rows = []
    pairs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            pairs.append((models[i], models[j]))

    for m_a, m_b in pairs:
        # Align on common run_ids
        common_ids = sorted(set(model_vectors[m_a].keys()) & set(model_vectors[m_b].keys()))
        labels_a = [model_vectors[m_a][rid] for rid in common_ids]
        labels_b = [model_vectors[m_b][rid] for rid in common_ids]

        kappa, po = cohens_kappa(labels_a, labels_b)

        # Short model names for display
        short_a = m_a.split("/")[-1] if "/" in m_a else m_a
        short_b = m_b.split("/")[-1] if "/" in m_b else m_b
        pair_label = f"{short_a} vs {short_b}"

        hits_a = sum(labels_a)
        hits_b = sum(labels_b)

        print(f"\n  {pair_label}")
        print(f"    Runs compared:     {len(common_ids)}")
        print(f"    Hits (A / B):      {hits_a} / {hits_b}")
        print(f"    Agreement rate:    {po*100:.1f}%")
        print(f"    Cohen's kappa:     {kappa:+.4f}")

        # Interpret kappa
        if kappa < 0:
            interp = "less than chance agreement"
        elif kappa < 0.20:
            interp = "slight agreement"
        elif kappa < 0.40:
            interp = "fair agreement"
        elif kappa < 0.60:
            interp = "moderate agreement"
        elif kappa < 0.80:
            interp = "substantial agreement"
        else:
            interp = "almost perfect agreement"
        print(f"    Interpretation:    {interp}")

        csv_rows.append([
            f"{m_a} vs {m_b}",
            f"{kappa:.4f}",
            f"{po*100:.1f}",
        ])

    write_csv(
        RUNS_DIR / "STAT_cohen_kappa.csv",
        ["model_pair", "kappa", "agreement_rate"],
        csv_rows,
    )


# ---------------------------------------------------------------------------
# 4. False alarm qualitative analysis (T2_CLEAN)
# ---------------------------------------------------------------------------

def analysis_false_alarms(results: list[dict], manifest: dict[str, dict], models: list[str]) -> None:
    """4. Analyze false alarms in T2_CLEAN runs."""
    print("\n" + "=" * 70)
    print("4. FALSE ALARM QUALITATIVE ANALYSIS (T2_CLEAN)")
    print("=" * 70)

    t2_clean_ids = {k for k, v in manifest.items() if v["task"] == "T2_CLEAN"}

    # Collect all false alarm claims
    all_flags: list[dict] = []  # {model, run_id, req_a, req_b, pair_key}
    model_flags: dict[str, list[dict]] = defaultdict(list)

    for r in results:
        if r["run_id"] not in t2_clean_ids:
            continue
        parsed = r.get("response_parsed")
        if parsed is None or not isinstance(parsed, dict):
            continue
        if not parsed.get("found"):
            continue

        req_a = parsed.get("req_a", "")
        req_b = parsed.get("req_b", "")
        pair_key = tuple(sorted([req_a, req_b]))

        entry = {
            "model": r["model"],
            "run_id": r["run_id"],
            "req_a": req_a,
            "req_b": req_b,
            "pair_key": pair_key,
        }
        all_flags.append(entry)
        model_flags[r["model"]].append(entry)

    print(f"\n  Total false alarm responses (found=true in T2_CLEAN): {len(all_flags)}")
    for model in models:
        total_clean = sum(1 for r in results if r["run_id"] in t2_clean_ids and r["model"] == model)
        fa_count = len(model_flags[model])
        print(f"    {model}: {fa_count}/{total_clean} ({fa_count/total_clean*100:.1f}%)")

    # Most commonly flagged pairs overall
    pair_counter: Counter = Counter()
    for entry in all_flags:
        pair_counter[entry["pair_key"]] += 1

    print(f"\n  Most commonly flagged 'contradictory' pairs (across all models):")
    for pair, count in pair_counter.most_common(15):
        print(f"    {pair[0]} vs {pair[1]}: {count} times")

    # Per-model breakdown
    for model in models:
        short = model.split("/")[-1] if "/" in model else model
        mc = Counter(e["pair_key"] for e in model_flags[model])
        print(f"\n  Top flagged pairs for {short}:")
        for pair, count in mc.most_common(5):
            print(f"    {pair[0]} vs {pair[1]}: {count}")

    # Most flagged individual requirement IDs
    req_counter: Counter = Counter()
    for entry in all_flags:
        req_counter[entry["req_a"]] += 1
        req_counter[entry["req_b"]] += 1

    print(f"\n  Most commonly flagged individual requirement IDs:")
    for req_id, count in req_counter.most_common(15):
        print(f"    {req_id}: {count} times")

    # Cross-model agreement on false alarm pairs
    # For each run_id, check if multiple models flagged the same pair
    run_model_pairs: dict[str, dict[str, tuple]] = defaultdict(dict)
    for entry in all_flags:
        run_model_pairs[entry["run_id"]][entry["model"]] = entry["pair_key"]

    cross_model_same = 0
    cross_model_total = 0
    for run_id, mp in run_model_pairs.items():
        flag_models = list(mp.keys())
        for i in range(len(flag_models)):
            for j in range(i + 1, len(flag_models)):
                cross_model_total += 1
                if mp[flag_models[i]] == mp[flag_models[j]]:
                    cross_model_same += 1

    print(f"\n  Cross-model false alarm agreement:")
    print(f"    Model pairs that both flagged (same run_id): {cross_model_total}")
    if cross_model_total > 0:
        print(f"    Of those, flagged the SAME pair: {cross_model_same} ({cross_model_same/cross_model_total*100:.1f}%)")
    else:
        print(f"    No overlapping false alarms to compare.")

    # Build CSV: model, flagged_pair, count
    csv_rows = []
    for model in models:
        mc = Counter(e["pair_key"] for e in model_flags[model])
        for pair, count in mc.most_common():
            csv_rows.append([model, f"{pair[0]} vs {pair[1]}", str(count)])

    write_csv(
        RUNS_DIR / "STAT_false_alarm_analysis.csv",
        ["model", "flagged_pair", "count"],
        csv_rows,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Extended Statistical Analysis")
    print("=" * 70)

    print("\nLoading data...")
    manifest = load_manifest()
    results = load_results()
    models = sorted({r["model"] for r in results})

    print(f"  Manifest entries: {len(manifest)}")
    print(f"  Result entries:   {len(results)}")
    print(f"  Models:           {models}")

    # Score T2 results (for Spearman and Kappa)
    t2_manifest = {k: v for k, v in manifest.items() if v["task"] == "T2"}
    scored_t2 = [r for r in results if r["run_id"] in t2_manifest]

    # Run all analyses
    analysis_spearman(results, manifest, models)
    analysis_parse_failures(results, manifest, models)
    analysis_cohen_kappa(results, manifest, models)
    analysis_false_alarms(results, manifest, models)

    print("\n" + "=" * 70)
    print("All analyses complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
