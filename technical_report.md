# PowerplayIQ: Predicting T20 Innings Outcomes from the First Six Overs

**Technical Report**

*Programming for Artificial Intelligence, Fall 2026. CUSIT, Faculty of Computing and Numerical Sciences.*

**Team:** [Name 1, ID], [Name 2, ID], [Name 3, ID], [Name 4, ID]
**Course Coordinator:** Syed Muhammad Mohuddin
**Repository:** [GitHub link]  **Demo:** [Netlify link]  **Date:** [date]

> **Note for the team.** Sections describing design and method are written for you to adapt. Replace every [bracket] with values, figures and findings from your own run (`run_all.py` prints and saves them). Do not invent numbers or charts. Disclose AI assistance as your course requires.

## 1. Executive Summary and Project Overview

PowerplayIQ is a supervised machine learning project that estimates whether a T20 cricket team will reach a high first-innings total, using only information available at the end of the first six overs. It is a decision-support prototype for a team analyst or coach. We audited [dataset name] containing [N] matches, engineered powerplay features with pandas and NumPy, and trained a Logistic Regression baseline and a Random Forest improved model with scikit-learn. On a held-out set of unseen matches the final model achieved [accuracy], [precision], [recall] and [F1]. The model is a classroom prototype and must not be used for betting, selection decisions or any high-stakes use.

## 2. Real-World Problem, Stakeholder and Objectives

**Problem.** The powerplay is played with fielding restrictions and strongly influences the final total. Judging whether a start is good enough usually relies on experience; a simple, transparent model can offer a consistent reference point.

**Stakeholder.** A T20 team analyst or coach (franchise or domestic), who is not a machine learning specialist and needs a clear prediction with a plain explanation of what drove it.

**Objectives.**
1. Build a reproducible Python workflow from raw ball-by-ball data to a prediction.
2. Compare a baseline and an improved model using appropriate metrics.
3. Test reliability on unseen data and edge cases.
4. Deliver a small web demo and clear documentation.

**Success criteria.**
1. Macro F1-score of at least [0.70] on unseen test matches. Result: [achieved / not achieved, value].
2. Accuracy at least [5] percentage points above the majority-class baseline, with recall of at least [0.70] for `high_score`. Result: [ ].

## 3. Related Work and Background

Summarise at least five credible sources, grouped by theme; for each say what it did and how it relates to this project.

- Score and outcome prediction in limited-overs cricket: [Source 1], [Source 2].
- Run-chase and resource methods such as Duckworth-Lewis-Stern: [Source 3].
- Machine learning in sports analytics and evaluation pitfalls such as leakage and imbalance: [Source 4], [Source 5].

**Gap addressed:** [State, based on your sources, how this project differs, for example a simple, explainable, powerplay-only model for a non-technical analyst.]

## 4. Dataset

### 4.1 Source and access
Source: Cricsheet ball-by-ball JSON, [dataset, URL]. Licence and access conditions: [quote and cite from cricsheet.org]. Access date: [date]. A second candidate ([name]) was compared and [rejected/used] because [reason].

### 4.2 Data dictionary
| Column | Type | Description | Used as |
|---|---|---|---|
| `match_id` | string | Cricsheet match identifier (file name) | Grouping key for splits |
| `date` | date | Match date | Time-based split |
| `venue` | string | Ground | Audit only |
| `runs_pp` | int | Total runs in overs 1 to 6 (including extras) | Feature |
| `wickets_pp` | int | Wickets lost in overs 1 to 6 | Feature |
| `boundaries_pp` | int | Fours and sixes hit by batters in overs 1 to 6 | Feature |
| `dot_ball_pct_pp` | float | Percentage of legal balls in overs 1 to 6 with no run | Feature |
| `final_total` | int | Final first-innings total | Target source only, never a feature |
| `high_score` | binary | 1 if `final_total` reaches the threshold | Target |

### 4.3 Audit findings (copy from the `run_all.py` output)
| Check | Finding |
|---|---|
| Files / kept / skipped / unreadable | [ ] |
| Rows after each cleaning step | [ ] |
| Missing values | [ ] |
| Duplicates removed | [ ] |
| Class balance of `high_score` | [ ] |
| Date range and venues | [ ] |

### 4.4 Privacy and limitations
Only public, match-level data is used and no personal information is stored. Boundaries count batter-scored 4s and 6s, so overthrow boundaries are approximated. Other limitations: [rule changes over time, uneven venue coverage, anything found in the audit].

## 5. Methodology

### 5.1 Cleaning and preprocessing
Only first innings of 20-over T20 matches are used (the target is known in the second innings, which changes the problem). Matches were excluded if the innings ended inside the powerplay or was shortened (for example by rain), if the file was a super over or another format, or if values were impossible (for example more boundaries than the runs allow). We removed [n] duplicates and [n] unusable matches. Numeric features were standardised inside the model pipeline so that scaling is learned from training data only.

### 5.2 Exploratory data analysis
| Figure | What it shows | What we learned | Effect on modelling |
|---|---|---|---|
| Fig. 1 Histogram of final totals | Distribution and chosen threshold | [ ] | [ ] |
| Fig. 2 Powerplay runs vs final total | Relationship and spread | [ ] | [ ] |
| Fig. 3 Box plot by powerplay wickets | Impact of early wickets | [ ] | [ ] |
| Fig. 4 Class balance | Share of high and low totals | [ ] | [ ] |

(Figures are saved in `reports/figures/`; EDA uses training data only.)

### 5.3 Features and target
**Target:** `high_score` = 1 if the final total is at least the training-set median of [threshold]. **Features (known after over 6):** powerplay runs, wickets, boundaries, dot-ball percentage.

### 5.4 Train/test strategy and leakage control
Data was split **by match** with `GroupShuffleSplit` (80/20, seed 42), so no match appears in both sets. The threshold comes from the training set only. Features exclude the final total and anything after over 6. Models are scikit-learn Pipelines, and the code asserts that train and test `match_id` sets do not overlap. Model selection used 5-fold grouped cross-validation on the training set; the test set was used once for reporting.

### 5.5 Model selection
Logistic Regression is the interpretable baseline. Random Forest is the alternative because it can capture non-linear effects and gives feature importances. A majority-class dummy gives a no-skill reference.

## 6. System and Workflow Design

Workflow: load raw JSON, validate, clean, aggregate powerplay features, split by match, fit pipelines, evaluate, export logistic parameters, serve predictions through a static web page.

- **Libraries:** pandas, NumPy, Matplotlib, scikit-learn, pytest. Python version: [ ].
- **Code organisation:** reusable functions in `powerplayiq.py`, workflow in `run_all.py` and the Colab notebook, tests in `tests/`.
- **Git workflow:** feature branches, pull requests with peer review, issues for tasks. Total commits: [n]; commits per member: [ ].
- **Demo:** a static HTML page on Netlify. The logistic model's means, standard deviations, coefficients and intercept are exported to `model_config.json` and evaluated in the browser, so no server is needed.

## 7. Experiments

| Run | Change | CV macro F1 | Accuracy | Precision | Recall | F1 | Conclusion |
|---|---|---|---|---|---|---|---|
| E0 | Majority class (no skill) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| E1 | Logistic, runs and wickets only | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| E2 | Logistic, add boundaries and dot-ball % | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| E3 | Random Forest, same features as E2 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| E4 | Logistic, time-based split (older train, newer test) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

Values are in `reports/experiment_results.csv`. For each run, include the confusion matrix, state what changed and why, and explain what the result means. Final model and justification: [ ].

## 8. Results and Discussion

**8.1 Final performance.** Confusion matrix, accuracy, precision, recall and F1 on unseen test matches: [ ].

**8.2 Which metric matters most.** For this stakeholder, is it worse to miss a high-scoring innings (false negative) or to flag one wrongly (false positive)? State which of recall, precision or F1 you prioritise and why: [ ].

**8.3 Interpretation.** Logistic coefficients (per standard deviation) and Random Forest importances, and whether they make cricketing sense: [ ].

**8.4 Error analysis.** What the misclassified matches (`reports/misclassified_test_matches.csv`) have in common: [ ].

**8.5 Testing and reliability.**
| Edge case | Problem found | Fix |
|---|---|---|
| Fewer than six overs bowled | [ ] | [ ] |
| Rain-shortened innings | [ ] | [ ] |
| Corrupt or missing file, missing columns | [ ] | [ ] |
| Same match in train and test | [ ] | [ ] |
| Impossible values | [ ] | [ ] |

(See `tests/test_powerplayiq.py`.)

**8.6 Stakeholder value, bias and risks.** The model gives a quick reference to structure analyst discussion. Performance across [leagues/venues]: [ ]. Risks include over-reliance on a simple model and misuse for betting, addressed by explicit warnings in the demo and documentation.

## 9. Limitations

- Only powerplay information is used; pitch, weather, player form and remaining batting quality are ignored.
- Rule changes and differences between leagues may reduce generalisation.
- Results depend on the threshold choice.
- The dataset may over-represent some leagues or venues.
- The model has not been validated with real analysts or on future seasons.

## 10. Conclusion and Future Work

**Achieved:** [summarise against the success criteria]. **Unresolved:** [ ]. **Next steps:** validate on new seasons and other leagues, add pitch and weather context, check probability calibration, gather analyst feedback, show confidence in the demo. Before any real use the model would need expert review, fairness checks and monitoring.

## 11. Responsible Use Statement

This is a classroom model. It must not be used for gambling, player selection or contract decisions, or any high-stakes purpose. It has not been validated for deployment.

## 12. References

[All sources in one consistent style, including the dataset, scikit-learn, pandas and Matplotlib documentation, with access dates.]

## Appendices

**A. Contribution matrix**
| Member | Role | Tasks | Files / commits | Evidence |
|---|---|---|---|---|
| [ ] | [ ] | [ ] | [ ] | [ ] |
| [ ] | [ ] | [ ] | [ ] | [ ] |
| [ ] | [ ] | [ ] | [ ] | [ ] |

**B. Project log / meeting record:** [attach or link]
**C. Additional figures and tables:** [ ]
**D. AI-assistance disclosure:** [what tools were used and for what, as the course allows]
