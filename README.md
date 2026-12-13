# Amnesia

**Research title:** Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions

Amnesia investigates how repeated machine-learning decisions under selective outcome observation may affect what future models learn and how reliably they identify high-risk borrowers.

**Status:** Research in progress.

## Research question

How do repeated credit decisions under selective outcome observation affect the representation and detection of high-risk borrowers across successive model-retraining cycles?

## Repository structure

- `abstract.md` — submitted research abstract.
- `research/experiment-plan.md` — current draft of the experiment protocol.
- `research/day-01-log.md` — work log.
- `data/README.md` — dataset source, citation and handling.
- `src/` — reusable Python code.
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

Install dependencies and run the first dataset audit:

```bash
python -m pip install -r requirements.txt
python -m src.audit_dataset
```

The audit downloads UCI dataset 350, saves a local CSV under `data/raw/`, and writes a local summary under `data/processed/`. These data files are excluded from Git.

## Dataset

The current candidate is the UCI **Default of Credit Card Clients** dataset (Yeh, 2009).

- Source: https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients
- DOI: https://doi.org/10.24432/C55S3H
- Licence: CC BY 4.0

The dataset consists of existing credit-card clients in Taiwan. It is a proxy for a simulated selective-outcome-observation experiment, not a dataset of real rejected loan applicants. See `research/experiment-plan.md` for the current protocol and limitations.

## Research integrity

No findings should be claimed until experiments have been run, checked and documented. Keep assumptions, limitations, random seeds and changes to the experiment protocol visible in the repository.
