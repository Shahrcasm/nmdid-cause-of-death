# Estimating the Cause of Death from Incomplete Medicolegal Records

**Lifestyle and cause of death in medicolegal deaths, using metadata from the New Mexico Decedent Image Database (NMDID)**

CSE 499A Capstone Project, North South University · **Status:** analysis complete; manuscript in preparation

Death investigators record lifestyle and medical history unevenly, and much of a record is often blank. This project asks how well the broad cause of death can be estimated from such records, and what happens to that estimate when parts of the record are missing. It compares five ways of handling missing information, gives shortlists of causes with a stated coverage, and checks every result on people the models never saw, on later years and on other regions. Individual-level data are never shared; only aggregate results are in this repository.

## Contents
- [Research statement](#research-statement)
- [Data and outcomes](#data-and-outcomes)
- [Main findings](#main-findings)
- [Key figures](#key-figures)
- [Methods in brief](#methods-in-brief)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Reproducing the results](#reproducing-the-results)
- [Demo app and deployment](#demo-app-and-deployment)
- [Output tables](#output-tables)
- [Data source](#data-source)

## Research statement
From a person's recorded lifestyle and medical history, how well can we estimate the broad cause of death, and how much does the estimate suffer when parts of the record are missing?

1. **Accuracy.** How often does a model name the correct broad cause, and what is the most these records can support?
2. **Missing information.** How much accuracy is lost when sections of the record are missing? How much of that loss is the missing information itself, and how much comes from reading an unavailable section as one the investigator left blank? Does a model trained with randomly withheld sections cope better, across every combination of missing sections?
3. **Reliability.** When can a single estimate be trusted? Calibration, answering only when confident, and shortlists that contain the true cause 90%, 95% or 99% of the time, also when sections are unavailable.
4. **Explanation.** Why does the estimate survive missing information? How much comes from what the record says, and how much from which sections investigators filled in?

## Data and outcomes
Structured metadata of 1,450 adult decedents, de-duplicated from 1,500 records in three NMDID data carts, with eight linked tables per person. Each record has eight sections: drinking, tobacco, drug use, marital status, body size, education and work, diagnoses, and past injuries and surgery.

| Outcome | People | Classes |
|---|---|---|
| Primary: broad cause of death | 1,380 | natural cardiac (373), drug or alcohol (500), injury (507) |
| Secondary: intent within injury deaths | 487 | accident (215), homicide (157), suicide (115) |
| Negative control: weapon in homicides | 137 | stab (107), gunshot (30) |

The negative control should show no gain from lifestyle records, because they say little about the weapon an attacker used.

## Main findings
Held-out people, 5 x 5 repeated cross-validation, 95% intervals.

| Question | Result |
|---|---|
| Accuracy | All inputs: 58.6% correct (55.8 to 61.2), macro AUC 0.776. Age and sex alone: 51.3%. Always naming the largest group: 36.7%. The true cause is among the top two for 87.7%. The best honest configuration reached 62.0% (59.4 to 64.5). Intent within injury deaths stays hard: 46.0%, against 44.1% for always naming the most common intent. |
| Validation | Trained on deaths up to 2014 and tested on 2015 onwards: 57.8% (53.5 to 62.1), macro AUC 0.764, although records of the later deaths are much less complete (diagnoses recorded for 28.4% against 47.0%). Recording changed with the deaths of 2014 (seven or eight sections blank in 14 to 21% of the records per year before, 45 to 55% from then on): trained on deaths up to 2013 and tested on all later ones the model reaches 56.2% (52.9 to 59.9), against 56.5% on average for random splits of the same size. Trained on four county groups and tested on the fifth: 56.8% (54.1 to 59.5), macro AUC 0.768. The 90% shortlist covers 92.7% of later-year deaths. On complete records the withholding-trained and the standard model have almost the same macro AUC; the withholding-trained model is less accurate in later years (54.0% versus 57.8%) but not in held-out counties (58.0% versus 56.8%), so the standard model is the safer choice when a record is complete. |
| Missing information | Hiding any one section costs the withholding-trained model at most 4.1 points of its own accuracy. With every section hidden, a model that reads the gaps as investigator blanks falls to 42.9%, multiple imputation from similar people keeps 49.4%, and the withholding-trained model keeps 52.6% (9.7 points, 6.2 to 13.0, above the naive model; 3.2 points, 1.2 to 5.1, above multiple imputation). On complete records both models perform about the same (59.4% versus 58.6%). |
| Where the loss comes from | With every section hidden, the naive model loses 15.7 points (12.5 to 19.0) against the complete record, while a dedicated age-and-sex model loses 7.2 (4.1 to 10.2). The other 8.4 points (5.2 to 11.7), 54% of the loss (36 to 70%), come from reading unavailable sections as investigator blanks. This misreading loss shrinks as more of the record is available: 4.6 points on average with at most two sections available, 0.5 with six or seven. Recomputed with ten random seeds, the naive model loses 16.1 points on average (SD 0.8), 8.0 of them (SD 0.9) from misreading. |
| All 256 combinations | Across the 255 combinations with at least one section unavailable, the withholding-trained model is more accurate than the naive model in 252 (clearly in 120, clearly worse in none), and the naive model falls below age and sex alone in 102 (clearly in 35). Against dedicated models refitted for 34 combinations, the withholding-trained model is 1.0 points more accurate on average (range -2.3 to +3.2). By Shapley value, drinking (3.1 points), diagnoses (2.5) and drug use (2.1) carry most of the value of the record; body size is of no clear use (-1.0, -2.3 to 0.3) and lowers accuracy when it is the only section available (-2.8). Over ten seeds the withholding-trained model is ahead in 204 to 252 combinations, and drinking, diagnoses and drug use always have the highest values. All these figures average predictions over five repeats; without that averaging it leads in 178 to 232 combinations, and its lead is gone once seven or eight sections are available. |
| Copies or indicator | A third model, trained on the same copies but with hidden sections disguised as investigator blanks, reaches 51.7% with every section hidden, against 42.9% for the naive model and 52.6% with the separate "not available" indicator. Over the 255 incomplete combinations the copies are worth 2.2 points on average (0.5 to 4.0), mostly when little of the record is left, and the indicator 0.5 (-0.2 to 1.2), so the improvement comes mainly from the training copies. |
| Other learners | The problem does not come from gradient boosting. Random forest, logistic regression and the average of the three learners also drop below their own age-and-sex versions when every section is hidden and read as blank (41.8% to 43.0%, against 47.9% to 49.4%), and no learner then names a drug or alcohol death correctly. Withholding sections during training helps each of them, in 219 to 255 of the 255 combinations. |
| Next question | Starting from age and sex, letting the model choose which section to ask about next is not clearly better than one fixed order (+1.3 points after two questions, -0.4 to +3.1) or a random order (+1.6, -0.5 to +3.8). The model most often asks first about body size. |
| Reliability | Shortlists reach 90.0%, 95.0% and 99.2% coverage with average lengths of 1.99, 2.31 and 2.69 of three causes. With one threshold, 90% coverage varies from 86.4% to 92.4% across levels of missingness; adjusting the threshold for the number of blank sections keeps it between 90.0% and 91.1%. When sections are unavailable, 90% shortlists with a threshold set on complete records cover as little as 67.8% of people with the naive model; setting the threshold with the same sections withheld keeps coverage between 89.9% and 90.2% in all 256 combinations, at the price of longer shortlists (2.01 causes for complete records, 2.20 with every section hidden for the withholding-trained model). Answering only when the top probability is at least 0.7 covers 32.7% of people at 72.1% accuracy. The withholding-trained model is about as well calibrated as the standard model (calibration slopes 0.82 to 0.91, against 0.78 to 0.89). |
| Explanation | Which lifestyle sections are filled in carries 61% of the lifestyle gain; what they say carries at least 35%. Among 243 people with drinking, tobacco and diagnoses all recorded, the gain over age and sex is +0.010 AUC (-0.039 to +0.062). |
| Controls | Negative control: no gain (-0.028 AUC, -0.128 to +0.067). Shuffled labels score 0.498 (200 shuffles, p = 0.005). Results hold under four robustness checks (macro AUC 0.772 to 0.778), and adding zip code changes macro AUC by only +0.007. |

Full numbers and interpretation: [`results/methods_draft.md`](results/methods_draft.md). Reporting checklist: [`results/reporting_checklist.md`](results/reporting_checklist.md).

## Key figures
**Same people, less information.** As sections are hidden at random, the standard model falls below a model that only knows age and sex, while the withholding-trained model degrades gently.

![Accuracy as sections of the record are hidden](results/figures/missing_information_withheld.png)

**Where the loss comes from.** Grey bars show what a dedicated model refitted without the hidden sections loses, which is the information itself. The extra loss of the standard model is the cost of misreading unavailable sections as investigator blanks.

![Information loss versus misreading loss](results/figures/missing_loss_decomposition.png)

**Shortlists that keep their promise.** A shortlist adjusted for the number of blank sections holds about 90% coverage at every level of missingness.

![Confident answers and 90% shortlists by level of missingness](results/figures/reliability_shortlists.png)

**Later years and other regions.** Accuracy and discrimination barely change outside the training data.

![Validation on later years and held-out regions](results/figures/validation.png)

## Methods in brief
**Missing information.** A section can be recorded, left blank by the investigator, or not available to the model. These differ: investigators leave different sections blank for different causes of death, so a blank is itself informative. Five ways of handling an unavailable section are compared:
1. present it as left blank (the naive approach);
2. fill in typical values from the training data;
3. multiple imputation: three donors drawn from the ten most similar training people supply the hidden sections, and the predictions are averaged;
4. a single **withholding-trained model**, trained on the records plus copies in which sections are hidden at random, with a separate "not available" indicator so it never confuses a withheld section with an investigator blank (a tenth of the training people is set aside before the copies are made and only decides when boosting stops, so nobody has copies on both sides);
5. a dedicated model refitted without the section (a reference, not practical when any combination of sections can be missing).

**Where the loss comes from.** The accuracy a handling loses against the complete record is split into the **information loss** (what the dedicated model also loses) and the **handling loss** (dedicated model minus the handling). For the naive approach the second part is the **misreading loss**: the cost of reading "not available" as "left blank by the investigator". The same fitted models are applied to **all 256 combinations** of the eight sections; dedicated models refitted for 34 incomplete combinations check the withholding-trained model, and Shapley values and pairwise Shapley interactions over the 256 combinations give the value of each section.

Two tools build on this: **shortlists adjusted for missingness** (split conformal prediction with one threshold per level of blank sections, and, for sections unavailable at prediction time, a threshold set on calibration people with the same sections withheld) and a **"which question to ask next"** ranking by expected reduction in uncertainty.

**Models and validation.** Gradient boosting (main model), random forest, logistic regression and their average, with fixed settings. Every estimate comes from people a model never saw (stratified 5-fold cross-validation repeated 5 times, seed 42), with 95% intervals from 1,000 paired bootstrap resamples. The whole accuracy protocol and the central missing-information results are also recomputed with ten seeds, and the missing-information results with the other learners. Further checks: training up to 2014 and testing on 2015 onwards, the same split where recording changed (2014), and holding out groups of counties, each averaged over 50 fits with different seeds.

**Safeguards.**
- **Leakage control.** Seventeen administrative and post-mortem columns (`FORBIDDEN_INPUTS` in `src/config.py`) are blocked from every model and checked at build time. The source cart alone would score 98.2% accuracy (`controls_leakage_demo.csv`), which is why it is blocked.
- **Cadaver BMI.** The main analysis uses autopsy weight and length with an implausibility filter only. Blanking it for decomposition would copy a blocked post-mortem variable into its flag (`bmi_flag_audit.csv`).
- **Cart design.** The 43 decedents found in two carts have identical records in all eight linked tables (`cart_invariance_check.csv`).
- **Held-out everything.** Imputation and scaling are fitted on training people only, SHAP values are computed for held-out people, and shortlist thresholds are set on calibration people who are not used to measure coverage. A small nested search appears only in the accuracy-ceiling analysis.
- **Fair comparison.** Every comparison uses the same folds and the same bootstrap resamples.
- **Subgroups.** Accuracy is reported by sex, age, race and ethnicity. Race and ethnicity are not model inputs.
- **Privacy.** Only aggregate tables are published, personal characteristics shared by only 1 to 4 people are suppressed or pooled, and person-level data and trained models are never committed.

## Limitations
- One database and one medical investigator office; no data from other offices yet.
- Each data cart was drawn for one cause of death; identical duplicate records show that extraction does not alter records, but further selection when the carts were assembled cannot be excluded.
- Three broad causes only; intent within injury deaths remains hard to estimate.
- Missingness in the main experiments is simulated at random; a sensitivity analysis ties unavailability to the cause of death (risk ratio 3), but real gaps elsewhere may follow other patterns. The map of all 256 combinations relies on one withholding-trained model, checked against dedicated models on 34 combinations.
- The negative control is small (30 gunshot deaths).
- Every death in NMDID was investigated by a medical examiner, so the models do not apply to living people.

## Repository structure
```text
nmdid-cause-of-death/
├── src/
│   ├── config.py                    # Paths, seed (42), outcome definitions, blocked columns, fast mode
│   ├── model_utils.py               # Cohorts, input sets, record sections, models, CV, metrics, bootstrap
│   ├── 01_build_dataset.py          # De-duplication, cohort, 87 model inputs + extra columns
│   ├── 02_data_audit.py             # Cohort flow, Table 1, coverage, leakage, BMI and cart audits
│   ├── 03_accuracy.py               # Accuracy by inputs and model, accuracy ceiling, subgroups
│   ├── 03b_seed_variation.py        # Accuracy protocol rerun with ten seeds (mean and SD)
│   ├── 04_missing_information.py    # Records as they are; sections hidden; five handlings; information vs misreading loss; all 256 combinations
│   ├── 04b_next_question.py         # Which question to ask next
│   ├── 04c_cause_dependent_withholding.py  # Sensitivity analysis: sections unavailable more often in one cause
│   ├── 04d_indicator_ablation.py    # What the separate "not available" indicator adds to the training copies
│   ├── 04e_seed_stability.py        # Central missing-information results recomputed with ten seeds
│   ├── 04f_other_learners.py        # The same test with random forest, logistic regression and the ensemble
│   ├── 04g_worked_example.py        # What misreading does to the estimate for people near the median age
│   ├── 04h_single_repetitions.py    # Both models within each repetition, without averaging predictions
│   ├── 05_explanation.py            # Content versus blank pattern, complete cases, factor tests, SHAP
│   ├── 06_reliability.py            # Calibration, confident answers, conformal shortlists, shortlists with unavailable sections
│   ├── 07_controls.py               # Negative control, permutation test, robustness, leakage demonstration
│   ├── 07b_validation.py            # Validation on later years and on held-out county groups
│   ├── 08_paper_outputs.py          # Manuscript tables and the auto-filled methods and results draft
│   └── 09_train_demo_model.py       # Demo models for the app (output is git-ignored)
├── app/app.py                       # Streamlit demo and results dashboard
├── results/
│   ├── tables/                      # Aggregate CSV tables (safe to publish)
│   ├── figures/                     # PNG figures
│   ├── methods_draft.md             # Methods, results and limitations draft (generated)
│   └── reporting_checklist.md       # TRIPOD+AI mapping
├── data/                            # raw/ and processed/ (git-ignored, NMDID data-use agreement)
└── requirements.txt
```

## Reproducing the results
Individual-level NMDID records are governed by the NMDID Data Use Agreement and must never be committed or uploaded to public services. After obtaining authorised access from [NMDID](https://nmdid.unm.edu/), place the eight CSV tables of each cart in `data/raw/cart2960/`, `data/raw/cart2966/` and `data/raw/cart2975/`.

The reported results were produced with Python 3.11.9 and these exact package versions, which you should install to reproduce the numbers exactly:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas==3.1.0 numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 matplotlib==3.11.2 statsmodels==0.15.0 shap==0.51.0 joblib==1.6.0 streamlit==1.67.0
$env:OMP_NUM_THREADS = "1"      # one thread per process; avoids slowdowns when two scripts run in parallel

python -W ignore -u src/01_build_dataset.py
python -W ignore -u src/02_data_audit.py
python -W ignore -u src/03_accuracy.py
python -W ignore -u src/03b_seed_variation.py # needs 03; about 50 minutes
python -W ignore -u src/04_missing_information.py
python -W ignore -u src/04b_next_question.py
python -W ignore -u src/04c_cause_dependent_withholding.py # needs 04; about 20 minutes
python -W ignore -u src/04d_indicator_ablation.py # needs 04; about 3 minutes
python -W ignore -u src/04e_seed_stability.py # needs 04; about 50 minutes (the seeds can be split between two processes)
python -W ignore -u src/04f_other_learners.py # needs 03 and 04; about 6 minutes
python -W ignore -u src/04g_worked_example.py # needs 04; a few seconds
python -W ignore -u src/04h_single_repetitions.py # needs 04; about 4 minutes
python -W ignore -u src/05_explanation.py
python -W ignore -u src/06_reliability.py      # needs 04
python -W ignore -u src/07_controls.py         # about 25 minutes (200 label shuffles per outcome)
python -W ignore -u src/07b_validation.py      # needs 03; about 35 minutes (the 50 seeds can be split between processes)
python -W ignore -u src/08_paper_outputs.py    # needs 02 to 07b
python -W ignore -u src/09_train_demo_model.py # needs 06
streamlit run app/app.py
```
`pip install -r requirements.txt` installs compatible newer versions instead; it is what the deployed app uses, and the numbers may then differ slightly. On a dual-core laptop the other scripts take about an hour with two parallel streams (03, 04b and 05; and 04, 06 and 07). Setting `NMDID_FAST=1` runs a quick smoke test with one cross-validation repeat and 50 bootstrap draws; its numbers are not for reporting.

## Demo app and deployment
`app/app.py` is a Streamlit research demonstration, not a forensic tool. It has three tabs:
- **Case simulator.** Describe a hypothetical person across all eight record sections and see the probability of each broad cause from age and sex alone, from the standard model (which reads a blank as "not recorded by the investigator") and from the withholding-trained model (which reads it as "not available"), with 90% shortlists adjusted for the number of blank sections.
- **Compare missing fields.** The same person with different sections removed, side by side, for both models.
- **Results dashboard.** An overview of the main numbers, then every analysis with its key figures, readable tables and the full tables on request.

| Mode | Models used | When |
|---|---|---|
| Local | Gradient boosting and the withholding-trained model from `models/demo_models.joblib`, plus a personal "which question to ask next" ranking | After running `src/09_train_demo_model.py`; the file is git-ignored because it is derived from restricted data |
| Deployed | Standard and withholding-trained logistic regressions rebuilt from the aggregate weights in `results/tables/demo_logreg_weights.csv`, with shortlist thresholds from `results/tables/demo_shortlist_thresholds.csv` | When the model file is absent, as on Streamlit Community Cloud |

The deployed app runs on Streamlit Community Cloud from this repository (branch `master`, main file `app/app.py`) and rebuilds automatically after every push. It uses only aggregate weights and thresholds; no individual-level data is deployed. After results change, rerun `src/09_train_demo_model.py` so the weights and thresholds match, then push.

## Output tables
All tables are in `results/tables/`.

| File | Content |
|---|---|
| `cohort_flow.csv`, `cohort_characteristics.csv`, `cohort_specific_causes.csv`, `table1_by_class.csv` | Sample flow, characteristics by cause and by period, specific causes and manner of death |
| `coverage_by_section.csv`, `coverage_by_class.csv`, `missingness_tests.csv`, `completeness_by_year.csv` | Which sections and fields are recorded, by cause and by year of death |
| `leakage_check.csv`, `bmi_flag_audit.csv`, `cart_invariance_check.csv`, `intent_parsing_audit.csv` | Data audits |
| `accuracy_metrics.csv`, `accuracy_gains.csv`, `accuracy_per_class.csv`, `accuracy_pairwise.csv`, `confusion_matrix.csv` | Accuracy |
| `accuracy_ceiling.csv`, `accuracy_subgroups.csv` | Accuracy ceiling and subgroups |
| `accuracy_seeds.csv`, `accuracy_seeds_summary.csv`, `accuracy_subgroups_seeds.csv` | Accuracy and macro AUC for ten seeds, their mean and standard deviation, and the gain within subgroups |
| `paper_table3_missing_information.csv` | Accuracy by named missing fields and true cause |
| `missing_natural.csv`, `missing_natural_patterns.csv`, `paper_table3c_records_as_they_are.csv` | Records as they are, by sections the investigator left blank |
| `missing_withheld_scenarios.csv`, `missing_withheld_curve.csv`, `missing_recalibration.csv` | Sections hidden at test time; recalibration |
| `missing_loss_decomposition.csv`, `paper_table3d_loss_decomposition.csv` | Information loss versus misreading loss |
| `missing_cause_dependent.csv` | Sensitivity analysis: unavailability tied to the cause of death (risk ratio 3), by handling |
| `missing_indicator_ablation.csv`, `missing_indicator_ablation_summary.csv` | Withholding-trained model with and without the separate "not available" indicator |
| `missing_seeds.csv`, `missing_seeds_summary.csv` | Central missing-information results for ten seeds, and their mean, standard deviation and range |
| `missing_other_learners.csv` | Hidden sections with random forest, logistic regression and the ensemble |
| `missing_single_repetitions.csv` | Standard and withholding-trained model within each repetition of the cross-validation, without averaging |
| `missing_worked_example.csv` | Mean estimate and observed share of each cause for people near the median age, with every section hidden |
| `missing_lattice.csv`, `missing_lattice_summary.csv` | All 256 combinations of available sections, with dedicated-model checks |
| `missing_section_values.csv`, `missing_section_interactions.csv`, `paper_table3e_section_values.csv` | Shapley value of each section and pairwise interactions |
| `reliability_unavailable_sections.csv`, `reliability_unavailable_summary.csv` | Shortlists when sections are unavailable |
| `questions_curve.csv`, `questions_comparison.csv`, `questions_first_choice.csv` | Which question to ask next |
| `reliability_calibration.csv`, `reliability_calibration_bins.csv`, `reliability_selective.csv`, `reliability_conformal.csv` | Reliability |
| `explanation_regimes.csv`, `explanation_gain_shares.csv`, `factors_*.csv`, `explanation_shap.csv` | Explanation |
| `controls_level3.csv`, `controls_permutation.csv`, `controls_permutation_draws.csv`, `controls_robustness.csv`, `controls_withholding_design.csv`, `controls_leakage_demo.csv` | Controls |
| `validation_temporal.csv`, `validation_recording_change.csv`, `validation_temporal_shortlists.csv`, `validation_regional.csv`, `validation_differences.csv` | Validation on later years, across the change in recording and on held-out regions (50 seeds averaged) |
| `paper_table1_cohort.csv` to `paper_table4_reliability_explanation_controls.csv` | Formatted manuscript tables |

## Data source
Edgar HJH, Daneshvari Berry S, Moes E, Adolphi NL, Bridges P, Nolte KB. *New Mexico Decedent Image Database.* Office of the Medical Investigator, University of New Mexico; 2020. doi:[10.25827/5s8c-n515](https://doi.org/10.25827/5s8c-n515).
