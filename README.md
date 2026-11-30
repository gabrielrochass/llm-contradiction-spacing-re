# Requirements Defect Detection: Distance and Position Effects

Final project for CIN0162 — Advanced Requirements Analysis and Specification, CIn/UFPE, 2026.2.

## Research Question

How does the distance between two contradictory requirements, and the number of requirements sent per call, affect an LLM's ability to locate them in a specification?

## Structure

```
corpus/
  base_requirements.json      120 clean requirements
  defect_variants.json        36 defective variants
  contradiction_pairs.json    8 contradiction pairs
runs/
  runs.jsonl                  manifest (495 runs, pre-generated)
  results_*.jsonl             collected responses (one per model)
scripts/
  build_runs.py               generates the manifest
  collect.py                  data collector
  analyze.py                  metrics, tables, figures
  make_tables.py              CSV → LaTeX tables
  simulate.py                 synthetic responses for validation
paper/
  main.tex                    the article
  references.bib              bibliography
  tables/                     generated LaTeX tables
figs/                         generated figures
example_output/               simulated output (FAKE NUMBERS)
PROTOCOLO.md                  detailed experimental protocol
```

## Quick Start

### Prerequisites

- Python 3.10+
- matplotlib (for figures only)
- An OpenRouter API key

### Generate manifest

```bash
python scripts/build_runs.py
```

### Validate pipeline with simulated data

```bash
python scripts/simulate.py
python scripts/analyze.py --include-simulated
python scripts/make_tables.py
```

### Collect real data

```bash
export LLM_API_KEY=sk-or-...

# Pilot (20 calls)
python scripts/collect.py --provider openrouter --model tencent/hy4-flash --limit 20 --rpm 60

# Main experiment first (T2)
python scripts/collect.py --provider openrouter --model tencent/hy4-flash --task T2,T2_CLEAN,T2_OPEN --rpm 60

# Everything else
python scripts/collect.py --provider openrouter --model tencent/hy4-flash --rpm 60
```

Repeat for `meta/muse-ember` and `deepseek/deepseek-v4.1-flash-1017`.

### Analyze

```bash
rm -f runs/results_sim-*.jsonl   # remove simulated data
python scripts/analyze.py
python scripts/make_tables.py
```

## Authors

- Eduardo Alves Pinto Vilar de Oliveira (eapvo@cin.ufpe.br)
- Gabriel Rocha Souza Silva (grss@cin.ufpe.br)

## License

MIT
