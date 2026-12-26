# Amnesia

**Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions**

Amnesia tests whether retraining credit-risk models only on approved applicants creates blind spots for future predictions.

**Status:** Core experiments & QuantFusion-2027 poster complete.

## Structure

- `abstract.md` — submitted abstract
- `docs/` — dataset audit, technical findings (`findings.md`), and plain-language summary (`findings-business.md`)
- `research/` — experiment plan and daily logs (`day-01-log.md`–`day-04-log.md`)
- `src/` — audit, preprocessing, simulation, and figure scripts
- `figures/` & `poster/` — QuantFusion-2027 A1 poster and charts
- `learning.md` — step-by-step guide to the math and code

## Quick run

Requires Python 3.11+:

```bash
pip install -r requirements.txt
python -m src.audit_dataset
python -m src.preprocess
python -m src.paper_experiments
```

See [docs/findings.md](docs/findings.md) for the full script list and results. Local CSVs under `data/` are excluded from Git.

## Dataset

Uses the UCI **Default of Credit Card Clients** dataset (Yeh, 2009 — [DOI: 10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0) as a proxy for selective outcome observation, not real rejected loan applications.
