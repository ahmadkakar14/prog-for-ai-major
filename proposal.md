# PowerplayIQ: Project Proposal

*Programming for Artificial Intelligence, Fall 2026. CUSIT, Faculty of Computing and Numerical Sciences. Course Coordinator: Syed Muhammad Mohuddin.*

**Team:** [Name 1, ID], [Name 2, ID], [Name 3, ID], [Name 4, ID]
**Domain:** Gaming and sports analytics (proposed for approval)
**Repository:** [GitHub link]  **Date:** [date]

## 1. Problem and Stakeholder

In T20 cricket, the first six overs (the powerplay) are played under fielding restrictions and often shape the whole innings. Coaches and analysts must judge within minutes whether a powerplay start is strong enough, and that judgement is usually based on experience rather than data.

**Stakeholder:** a T20 team analyst or coach (for example a franchise or domestic-team analyst in Pakistan) who needs a quick, data-backed second opinion at the end of the powerplay.

**Gap:** much published work on cricket score prediction relies on information from later in the match or on complex models. This project builds a simple, explainable model that uses only what is known after six overs. (Confirm this against your five sources before submitting.)

## 2. Intended Use and Limits

- **Intended use:** decision support and learning, helping an analyst structure a post-powerplay discussion.
- **Must not be used for:** betting, player selection or contracts, or any high-stakes decision. It is a classroom model and is not ready for deployment.

## 3. Prediction Task

- **Type:** supervised binary classification.
- **Target:** `high_score` = 1 if the first-innings total reaches a threshold, else 0. The threshold is the median first-innings total of the training data, fixed after the audit and justified in the report.
- **Optional extension:** regression on the final total, evaluated with MAE, RMSE and R².

## 4. Input Features (all known by the end of over 6)

Powerplay runs, wickets lost, boundaries (fours and sixes) and dot-ball percentage. Optional extras to test: venue, toss decision, competition. **The final total and any later-over data are never used as inputs.**

## 5. Measurable Success Criteria

1. The improved model reaches a macro F1-score of at least [0.70] on a held-out test set of complete matches not seen in training.
2. The improved model beats the majority-class baseline in accuracy by at least [5] percentage points, and recall for the `high_score` class is at least [0.70].

Confirm the bracketed targets after the Milestone 2 audit shows the real class balance.

## 6. Data Plan

Compare at least two datasets before choosing one:

- **Candidate A:** Cricsheet T20 internationals (cricsheet.org/downloads). Check and cite its licence and access date.
- **Candidate B:** [IPL or PSL from Cricsheet, or another dataset].

The audit covers source, licence, rows, columns, data dictionary, missing values, duplicates, class balance, bias and privacy. Only public match-level data is used. No player-level profiling. No fabricated data.

## 7. Method Overview

1. Clean data and aggregate overs 1 to 6 into one row per first innings (pandas, NumPy).
2. Explore with at least four Matplotlib visualisations.
3. Split **by match**, with all preprocessing inside a scikit-learn Pipeline.
4. Baseline: Logistic Regression. Improved: Random Forest.
5. Run at least three documented experiments; compare with a confusion matrix, accuracy, precision, recall and F1-score.
6. Test on unseen data and at least three edge cases.
7. Package a small web demo deployed on Netlify.

## 8. Roles

| Member | Role | Main responsibility |
|---|---|---|
| [ ] | Project Lead and Domain Analyst | Research, proposal, coordination, meeting log, integration |
| [ ] | Data Engineer / Analyst | Dataset audit, cleaning, features, EDA |
| [ ] | ML Developer | Models, experiments, metrics, interpretation |
| [ ] | Git / QA / Documentation Lead | Repository, testing, README, report, slides, demo |

## 9. Timeline

| Weeks | Milestone |
|---|---|
| 1–2 | Proposal |
| 3–4 | Dataset search and audit |
| 5–6 | Repository and Python foundation |
| 7–8 | Cleaning and EDA |
| 9–10 | Baseline model |
| 11–12 | Improvement and comparison |
| 13–14 | Integration, testing, documentation |
| 15–18 | Report, presentation, demo, viva |

## 10. Risks and Ethics

- **Data leakage:** mitigated by match-level splitting and powerplay-only features.
- **Threshold sensitivity and imbalance:** report several metrics and test alternative thresholds.
- **Dataset bias:** audit and report which leagues, venues and years dominate.
- **Misuse:** the limits in Section 2 are stated in the report, demo and presentation.
- **Academic integrity:** all results come from our own code; AI assistance is disclosed as the course requires.

## 11. Background Sources (minimum 5, team to complete)

| # | Citation | Link | Access date |
|---|---|---|---|
| 1 | [ ] | [ ] | [ ] |
| 2 | [ ] | [ ] | [ ] |
| 3 | [ ] | [ ] | [ ] |
| 4 | [ ] | [ ] | [ ] |
| 5 | [ ] | [ ] | [ ] |
