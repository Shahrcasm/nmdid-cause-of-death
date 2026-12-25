# TRIPOD+AI checklist: where each item lives in this repository

TRIPOD+AI (Collins et al., BMJ 2024) lists what a report on a prediction model should contain. The manuscript carries the full checklist in its supplement; this page points to the matching code and tables. The models are a research tool for studying incomplete records, not a clinical or forensic decision aid.

| # | Item | Code and tables |
|---|------|-----------------|
| 1, 2 | Title, abstract | Manuscript |
| 3a, 3b | Background, purpose | Manuscript; README, "Research statement" |
| 3c | Inequalities between groups | `accuracy_subgroups.csv` (sex, age, race, ethnicity) |
| 4 | Objectives | README, "Research statement" |
| 5a, 5b | Data source and dates | README, "Data source"; cases examined from 2010 to 2017 |
| 6a, 6b | Setting, eligibility | One medical investigator office; `cohort_flow.csv`, `src/01_build_dataset.py` |
| 6c | Treatments | Not applicable |
| 7 | Data preparation | `src/01_build_dataset.py`; `bmi_flag_audit.csv` for the body mass index rules |
| 8a | Outcome | `src/config.py`; `intent_parsing_audit.csv` for the intent text |
| 8b, 8c | Assessors, blinding | Causes come from the original investigation; outcome and inputs were not assessed blind to each other, see `explanation_regimes.csv` and `explanation_gain_shares.csv` |
| 9a to 9c | Predictors | Eight record sections in `src/model_utils.py`; blocked columns in `src/config.py` |
| 10 | Study size | Every eligible adult; intervals with every estimate |
| 11 | Missing data | `coverage_by_section.csv`, `missing_withheld_scenarios.csv`, `missing_loss_decomposition.csv`, `missing_lattice.csv`, `missing_indicator_ablation.csv`, `missing_cause_dependent.csv`, `missing_other_learners.csv`, `missing_worked_example.csv`, `missing_seeds_summary.csv`, `missing_single_repetitions.csv` |
| 12a | Use of the data | Stratified 5-fold cross-validation, repeated five times |
| 12b, 12c | Predictor handling, model building | `model_utils.make_model`, `model_utils.Sections`, `model_utils.fit_on_copies`; settings fixed, with a nested search in `accuracy_ceiling.csv` only; alternative designs of the withholding-trained model in `controls_withholding_design.csv` |
| 12d | Differences between clusters | `validation_regional.csv`; `validation_recording_change.csv`; `cart_invariance_check.csv`; within-cart row of `controls_robustness.csv` |
| 12e | Performance measures | `accuracy_metrics.csv`, `reliability_calibration.csv`, `reliability_conformal.csv` |
| 12f, 24 | Model updating | Temperature scaling of the withholding-trained model, examined but not used, `missing_recalibration.csv` |
| 12g | Computing predictions | `src/model_utils.py` |
| 13 | Class imbalance | Random forest and logistic regression use balanced class weights; weighted boosting in `controls_robustness.csv` |
| 14 | Fairness | `accuracy_subgroups.csv`; race and ethnicity are never model inputs |
| 15 | Output | Probability of each cause; shortlists in `reliability_conformal.csv` and `reliability_unavailable_sections.csv` |
| 16 | Development and evaluation data | `validation_temporal.csv`, `validation_regional.csv` |
| 17 | Ethics | Manuscript; NMDID data-use agreement |
| 18a, 18b | Funding, interests | Manuscript |
| 18c, 18d | Protocol, registration | Neither exists. Two things changed after the first results: more sensitivity checks, and people-level instead of row-level early stopping for the model trained with hidden sections (`controls_withholding_design.csv`) |
| 18e | Data | Restricted by the NMDID data-use agreement; aggregate tables in `results/tables` |
| 18f | Code | This repository |
| 19 | Public involvement | None |
| 20a, 20b | Participants | `cohort_flow.csv`, `cohort_characteristics.csv`, `cohort_specific_causes.csv` |
| 20c | Comparison with development data | `cohort_characteristics.csv` (deaths up to 2014 and from 2015 on); `completeness_by_year.csv`; sizes in `validation_temporal.csv` and `validation_regional.csv` |
| 21 | Numbers per analysis | `n` columns of the tables |
| 22 | Model specification | `src/model_utils.py`; package versions in the README; fitted models are not shared because they derive from restricted data |
| 23a | Performance | `paper_table2_accuracy.csv`, `paper_table3_missing_information.csv`, `paper_table3b_hidden_sections.csv`, `paper_table3d_loss_decomposition.csv` |
| 23b | Differences between groups | `accuracy_subgroups.csv`, `validation_regional.csv`; by number of blank sections in `missing_natural.csv` |
| 25, 26 | Interpretation, limitations | Manuscript; README, "Limitations" |
| 27a | Poor-quality or unavailable inputs | Withholding-trained model; thresholds set with the same sections withheld, `reliability_unavailable_sections.csv` |
| 27b | Users | The demo app is labelled a research demonstration |
| 27c | Next steps | Manuscript |
