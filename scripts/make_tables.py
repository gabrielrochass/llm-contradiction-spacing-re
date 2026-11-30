#!/usr/bin/env python3
"""Generate LaTeX tables from CSV result files for the paper.

Reads the CSV files produced by analyze.py from runs/ and generates
booktabs-style LaTeX tables in paper/tables/.

Usage:
    python scripts/make_tables.py
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUNS_DIR = PROJECT_DIR / "runs"
TABLES_DIR = PROJECT_DIR / "paper" / "tables"

# ---------------------------------------------------------------------------
# Model name mapping
# ---------------------------------------------------------------------------
MODEL_NAME_MAP: dict[str, str] = {
    "mistralai/mistral-nemo": "Mistral Nemo",
    "meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B",
    "deepseek/deepseek-v4-flash-0731": "DeepSeek V4 Flash",
    "google/gemini-2.5-flash": "Gemini 2.5 Flash",
    "cohere/command-r-08-2024": "Cohere Command R",
    "openai/gpt-5.4-nano": "GPT-5.4 Nano",
}


def clean_model_name(raw: str) -> str:
    """Map a raw model slug to a human-readable name."""
    return MODEL_NAME_MAP.get(raw, raw)


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters in a string."""
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------
# CSV reading
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a CSV file and return (header, rows)."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    return header, rows


# ---------------------------------------------------------------------------
# LaTeX generation helpers
# ---------------------------------------------------------------------------

def write_latex(path: Path, content: str) -> None:
    """Write a LaTeX file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    print(f"  -> {path}")


def format_cell(value: str) -> str:
    """Format a CSV cell for LaTeX display.

    Handles rate-with-CI strings like '72.5 (64.1-80.9)' by converting the
    dash to an en-dash and wrapping CI in parentheses.
    """
    if value == "-":
        return "--"
    # Match patterns like "72.5 (64.1-80.9)"
    m = re.match(r"^([\d.]+)\s*\(([\d.]+)-([\d.]+)\)$", value)
    if m:
        rate, lo, hi = m.group(1), m.group(2), m.group(3)
        return f"{rate} ({lo}--{hi})"
    # Match fraction patterns like "3/10"
    m2 = re.match(r"^(\d+)/(\d+)$", value)
    if m2:
        return value
    return escape_latex(value)


def make_table(
    header: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
    col_format: str | None = None,
    model_columns: bool = True,
) -> str:
    """Build a booktabs LaTeX table string.

    Parameters
    ----------
    header : list[str]
        Column headers from CSV.
    rows : list[list[str]]
        Data rows from CSV.
    caption : str
        Table caption text.
    label : str
        LaTeX label for cross-referencing.
    col_format : str or None
        Column format string (e.g., 'lrrr'). Auto-generated if None.
    model_columns : bool
        If True, columns after the first are treated as model names and cleaned.
    """
    ncols = len(header)

    if col_format is None:
        col_format = "l" + "r" * (ncols - 1)

    # Clean headers
    clean_header = []
    for i, h in enumerate(header):
        if i == 0:
            clean_header.append(escape_latex(h))
        elif model_columns:
            # Try to extract model name from composite column headers
            # e.g., "tencent/hy4-flash_default_hit" -> "Hunyuan 4 Flash (default hit)"
            parts = _split_model_column(h)
            if parts:
                model_part, suffix = parts
                cleaned = clean_model_name(model_part)
                if suffix:
                    suffix_label = suffix.replace("_", " ")
                    clean_header.append(
                        escape_latex(f"{cleaned} ({suffix_label})")
                    )
                else:
                    clean_header.append(escape_latex(cleaned))
            else:
                clean_header.append(escape_latex(clean_model_name(h)))
        else:
            clean_header.append(escape_latex(h))

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(f"  \\caption{{{caption}}}")
    lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_format}}}")
    lines.append(r"    \toprule")
    lines.append("    " + " & ".join(clean_header) + r" \\")
    lines.append(r"    \midrule")

    for row in rows:
        formatted = []
        for i, cell in enumerate(row):
            if i == 0:
                formatted.append(escape_latex(cell))
            else:
                formatted.append(format_cell(cell))
        lines.append("    " + " & ".join(formatted) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    return "\n".join(lines)


def _split_model_column(col_name: str) -> tuple[str, str] | None:
    """Try to split a composite column name into (model_slug, suffix).

    For example:
        'tencent/hy4-flash_default_hit' -> ('tencent/hy4-flash', 'default_hit')
        'tencent/hy4-flash' -> ('tencent/hy4-flash', '')

    Returns None if no known model slug is a prefix.
    """
    for slug in sorted(MODEL_NAME_MAP.keys(), key=len, reverse=True):
        if col_name == slug:
            return (slug, "")
        if col_name.startswith(slug + "_"):
            suffix = col_name[len(slug) + 1:]
            return (slug, suffix)
    # Try as a plain model name (not in map)
    # Check if it contains a suffix pattern after last known separator
    return None


# ---------------------------------------------------------------------------
# Wide-table variant for open_vs_default and similar multi-sub-column tables
# ---------------------------------------------------------------------------

def make_wide_table(
    header: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
) -> str:
    """Build a wide booktabs table with model-grouped sub-columns.

    Detects model groups from composite column headers like
    'model_slug_metric' and creates \\multicolumn headers.
    """
    # Parse columns: first column is the row key, rest are model_metric combos
    if len(header) <= 1:
        return make_table(header, rows, caption, label)

    # Group columns by model
    groups: list[tuple[str, list[tuple[int, str]]]] = []
    current_model: str | None = None
    current_cols: list[tuple[int, str]] = []

    for i, col in enumerate(header[1:], start=1):
        parts = _split_model_column(col)
        if parts:
            model_slug, suffix = parts
            model_name = clean_model_name(model_slug)
            if model_name != current_model:
                if current_model is not None:
                    groups.append((current_model, current_cols))
                current_model = model_name
                current_cols = []
            current_cols.append((i, suffix))
        else:
            if current_model is not None:
                groups.append((current_model, current_cols))
                current_model = None
                current_cols = []
            groups.append((escape_latex(clean_model_name(col)), [(i, "")]))

    if current_model is not None:
        groups.append((current_model, current_cols))

    # Build column format
    ncols = len(header)
    col_format = "l" + "r" * (ncols - 1)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(f"  \\caption{{{caption}}}")
    lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_format}}}")
    lines.append(r"    \toprule")

    # Multi-column header row
    mc_parts = [escape_latex(header[0])]
    for model_name, cols in groups:
        n = len(cols)
        if n > 1:
            mc_parts.append(
                f"\\multicolumn{{{n}}}{{c}}{{{escape_latex(model_name)}}}"
            )
        else:
            mc_parts.append(escape_latex(model_name))
    lines.append("    " + " & ".join(mc_parts) + r" \\")

    # Sub-column header row (cmidrule + metric names)
    cmidrule_parts = []
    col_offset = 2  # starts at column 2 (1-indexed, after the row-key column)
    for model_name, cols in groups:
        n = len(cols)
        if n > 1:
            cmidrule_parts.append(
                f"\\cmidrule(lr){{{col_offset}-{col_offset + n - 1}}}"
            )
        col_offset += n

    if cmidrule_parts:
        lines.append("    " + " ".join(cmidrule_parts))

    sub_header_parts = [""]
    for model_name, cols in groups:
        for _, suffix in cols:
            if suffix:
                sub_header_parts.append(
                    escape_latex(suffix.replace("_", " "))
                )
            else:
                sub_header_parts.append("")
    lines.append("    " + " & ".join(sub_header_parts) + r" \\")
    lines.append(r"    \midrule")

    # Data rows
    for row in rows:
        formatted = []
        for i, cell in enumerate(row):
            if i == 0:
                formatted.append(escape_latex(cell))
            else:
                formatted.append(format_cell(cell))
        lines.append("    " + " & ".join(formatted) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table definitions: (csv_name, tex_name, caption, label, wide)
# ---------------------------------------------------------------------------

TABLE_DEFS: list[dict[str, Any]] = [
    {
        "csv": "MAIN_t2_by_separation.csv",
        "tex": "tab_t2_separation.tex",
        "caption": "T2 contradiction detection hit rate by separation distance (95\\% Wilson CI).",
        "label": "tab:t2-separation",
        "wide": False,
    },
    {
        "csv": "MAIN_t2_by_pair.csv",
        "tex": "tab_t2_pair.tex",
        "caption": "T2 contradiction detection hit rate by contradiction pair (95\\% Wilson CI).",
        "label": "tab:t2-pair",
        "wide": False,
    },
    {
        "csv": "CONTROL_false_alarm_t2.csv",
        "tex": "tab_false_alarm_t2.tex",
        "caption": "T2 false alarm rate on clean batches (no contradiction present).",
        "label": "tab:false-alarm-t2",
        "wide": False,
    },
    {
        "csv": "CONTROL_t2_open_vs_default.csv",
        "tex": "tab_t2_open.tex",
        "caption": "T2 comparison of default vs.\\ open prompt templates at extreme separations.",
        "label": "tab:t2-open",
        "wide": True,
    },
    {
        "csv": "t1_by_size.csv",
        "tex": "tab_t1_size.tex",
        "caption": "T1 intrinsic defect detection hit rate by batch size (95\\% Wilson CI).",
        "label": "tab:t1-size",
        "wide": False,
    },
    {
        "csv": "t1_by_position.csv",
        "tex": "tab_t1_position.tex",
        "caption": "T1 intrinsic defect detection hit rate by position (95\\% Wilson CI).",
        "label": "tab:t1-position",
        "wide": False,
    },
    {
        "csv": "t1_size_x_position.csv",
        "tex": "tab_t1_heatmap.tex",
        "caption": "T1 intrinsic defect detection hit rate by batch size and position (95\\% Wilson CI).",
        "label": "tab:t1-heatmap",
        "wide": False,
    },
    {
        "csv": "t1_by_defect_type.csv",
        "tex": "tab_t1_defect.tex",
        "caption": "T1 intrinsic defect detection hit rate by defect type (95\\% Wilson CI).",
        "label": "tab:t1-defect",
        "wide": False,
    },
    {
        "csv": "CONTROL_false_alarm_t1.csv",
        "tex": "tab_false_alarm_t1.tex",
        "caption": "T1 false alarm rate on clean batches (no defect present).",
        "label": "tab:false-alarm-t1",
        "wide": False,
    },
    {
        "csv": "CONTROL_t1_marker.csv",
        "tex": "tab_t1_marker.tex",
        "caption": "T1 marker control: hit rate by batch size and position (95\\% Wilson CI).",
        "label": "tab:t1-marker",
        "wide": False,
    },
    {
        "csv": "CONTROL_t1_iso.csv",
        "tex": "tab_t1_iso.tex",
        "caption": "T1 isolation control: hit rate by defect type (ceiling, 95\\% Wilson CI).",
        "label": "tab:t1-iso",
        "wide": False,
    },
    {
        "csv": "CONTROL_t1_label.csv",
        "tex": "tab_t1_label.tex",
        "caption": "T1 label control: hit rate by batch size and position (95\\% Wilson CI).",
        "label": "tab:t1-label",
        "wide": False,
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: read CSVs and generate LaTeX tables."""
    parser = argparse.ArgumentParser(
        description="Generate LaTeX tables from experiment result CSVs.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=RUNS_DIR,
        help="Directory containing CSV files (default: runs/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory to write .tex files (default: paper/tables/).",
    )
    args = parser.parse_args()

    runs_dir: Path = args.runs_dir
    output_dir: Path = args.output_dir

    generated = 0
    skipped = 0

    print("Generating LaTeX tables...")

    for td in TABLE_DEFS:
        csv_path = runs_dir / td["csv"]
        tex_path = output_dir / td["tex"]

        if not csv_path.exists():
            print(f"  SKIP {td['csv']} (not found)")
            skipped += 1
            continue

        header, rows = read_csv(csv_path)

        if not rows:
            print(f"  SKIP {td['csv']} (no data rows)")
            skipped += 1
            continue

        if td.get("wide"):
            latex = make_wide_table(header, rows, td["caption"], td["label"])
        else:
            latex = make_table(header, rows, td["caption"], td["label"])

        write_latex(tex_path, latex)
        generated += 1

    print(f"\nDone. Generated: {generated}, Skipped: {skipped}.")


if __name__ == "__main__":
    main()
