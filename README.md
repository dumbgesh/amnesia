# Amnesia

**Research title:** Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions

Amnesia investigates how repeated machine-learning decisions under selective outcome observation affect what future models learn and how reliably they identify high-risk borrowers.

**Status:** Core experiments & QuantFusion-2027 poster complete.

## Research question

How do repeated credit decisions under selective outcome observation affect the representation and detection of high-risk borrowers across successive model-retraining cycles?

## Repository structure

- `abstract.md` — submitted research abstract.
- `research/` — experiment plan (`experiment-plan.md`) and daily logs (`day-01-log.md`–`day-04-log.md`).
- `docs/` — dataset audit, technical findings (`findings.md`), and plain-language summary (`findings-business.md`).
- `learning.md` — step-by-step guide to the math, metrics, and code used in the project.
- `data/` — dataset source, citation, and local data folders (excluded from Git).
- `src/` — scripts for auditing, preprocessing, simulation, subgroup/ECE checks, and poster figures.
- `figures/` — 300-DPI charts generated from the experiment results.
- `poster/` — QuantFusion-2027 A1 poster (`poster.html` and `amnesia_poster_A1.pdf`).
- `notebooks/` — exploratory analysis.
- `tests/` — code tests.

## Getting started

Use Python 3.11 or later.

```bash
git clone https://github.com/dumbgesh/amnesia.git
cd amnesia
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and run the pipeline:

```bash
python -m pip install -r requirements.txt
python -m src.audit_dataset
python -m src.preprocess
python -m src.baseline
python -m src.simulate
python -m src.subgroup_analysis
python -m src.small_init_experiment
python -m src.mitigation_audit
python -m src.paper_experiments
python -m src.make_poster_figures
```

Local raw and processed CSVs are stored under `data/raw/` and `data/processed/` and are excluded from Git.

## Dataset

The project uses the UCI **Default of Credit Card Clients** dataset (Yeh, 2009):

- Source: https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients
- DOI: https://doi.org/10.24432/C55S3H
- Licence: CC BY 4.0

The dataset consists of existing credit-card clients in Taiwan. It is a proxy for a simulated selective-outcome-observation experiment, not a dataset of real rejected loan applicants. See [docs/findings.md](docs/findings.md) and [research/experiment-plan.md](research/experiment-plan.md) for results and limitations.
