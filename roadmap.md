# Amnesia — Research Roadmap

**Target completion:** December 20, 2026, 5:00 PM

## Dec 16 (Today)
- Check features (`X1`–`X23`) for target leakage and availability at the simulated decision point.
- Build a simple preprocessing script applying our `X3`/`X4` and `X6`–`X11` rules.

## Dec 17
- Train a baseline credit-risk model on the clean data.
- Set up the selective-feedback simulation (approve/reject rule + retraining only on approved outcomes across cycles).

## Dec 18
- Run the multi-cycle retraining experiments.
- Track how high-risk borrower detection and model blind spots change over cycles.

## Dec 19
- Analyze the experiment results and check limitations/assumptions.
- Document actual findings in `research/` and `docs/`.

## Dec 20 (by 5:00 PM)
- Finalize the summary, clean up code/notes, and wrap up the research.
