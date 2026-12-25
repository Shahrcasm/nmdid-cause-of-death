"""Step 7b - Validation on later years and on other regions (internal-external validation).

  A. Later years. Models are trained on deaths up to 2014 and tested on deaths
     from 2015 on, which none of them saw. Shortlist thresholds are calibrated on
     2014 deaths with a model trained on deaths up to 2013, then checked on 2015+.
     Lifestyle and medical history were recorded about half as often from 2014 on
     (tables/completeness_by_year.csv), so the split is repeated at that point:
     trained on deaths up to 2013, tested on all later ones. Random splits of the
     same size show what the smaller training set alone costs.
  B. Other regions. Counties are split into five groups (the largest county is a
     group by itself); each group is predicted by models trained on the other
     counties. County only defines the groups and is never a model input.

The year and the county are blocked as inputs; here they only decide who is in
the training and who is in the test data. Every model is fitted with five random
seeds and its probabilities are averaged, as the main analysis averages over the
five repetitions of cross-validation (one fit alone moves accuracy by about a
point). The seed sets the learners' random state and the withheld sections.

Outputs: tables/validation_temporal.csv, validation_recording_change.csv,
         validation_temporal_shortlists.csv, validation_regional.csv,
         validation_differences.csv, figures/validation.png
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
import config
import model_utils as mu

C = mu.LEVEL1_CLASSES
MAIN_SEED = config.SEED
SEEDS = [42, 1, 2, 3, 4][:config.N_REPEATS]     # the first five seeds of 03b_seed_variation.py
STD, WT = "all inputs (standard model)", "all inputs (withholding-trained model)"
STD_0, WT_0 = "everything hidden, read as blank (standard model)", "everything hidden (withholding-trained model)"
PAIRS = [("withholding-trained minus standard, complete records", WT, STD),
         ("withholding-trained minus standard, everything hidden", WT_0, STD_0)]
N_RANDOM_SPLITS = 3 if config.FAST else 20
BANDS = [("none", 0, 0), ("1 to 3", 1, 3), ("4 or 5", 4, 5), ("6", 6, 6), ("7 or 8", 7, 8)]


def calibration_slopes(y, p):
    out = []
    for i in range(p.shape[1]):
        z = np.log(np.clip(p[:, i], 1e-6, 1 - 1e-6) / np.clip(1 - p[:, i], 1e-6, 1))
        out.append(float(sm.Logit((y == i).astype(float), sm.add_constant(z)).fit(disp=0).params[1]))
    return out


def threshold(scores, alpha):
    sc = np.sort(scores)
    k = int(np.ceil((len(sc) + 1) * (1 - alpha)))
    return float(sc[k - 1]) if k <= len(sc) else 1.0


def band_of(n_blank):
    return np.array([next(b for b, lo, hi in BANDS if lo <= v <= hi) for v in n_blank], dtype=object)


def fit_set(X, X0, y, sec, seed):
    return {"std": mu.make_model("HistGB", n_train=len(y)).fit(X, y),
            "base": mu.make_model("HistGB", n_train=len(y)).fit(X0, y),
            "withheld": sec.fit_withholding_model(X, y, seed=seed)}


def predict_set(models, X, X0, sec):
    every = sec.mask(len(X), sec.names)
    return {"age and sex only": models["base"].predict_proba(X0),
            STD: models["std"].predict_proba(X),
            WT: models["withheld"].predict_proba(sec.as_withheld(X, sec.mask(len(X), []))),
            STD_0: models["std"].predict_proba(sec.as_not_recorded(X, every)),
            WT_0: models["withheld"].predict_proba(sec.as_withheld(X, every))}


def over_seeds(run):
    """`run(seed)` for every seed. Returns the averaged probabilities and the single runs."""
    runs = []
    for s in SEEDS:
        config.SEED = s                         # read at call time by mu.make_model
        runs.append(run(s))
    config.SEED = MAIN_SEED
    return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}, runs


def seed_sd(y, runs, key):
    """Standard deviation of accuracy over single fits with different seeds."""
    return round(float(np.std([mu.accuracy(y, r[key]) for r in runs], ddof=1)), 4) if len(runs) > 1 else np.nan


def later_years(last, l1, y, year, m0, m2, sec):
    """Every model trained on the deaths up to `last` and tested on all later ones."""
    tr, te = year <= last, year > last
    name = f"trained to {last}, tested {last + 1} on"
    print(f"Temporal split: {name} ({tr.sum()} and {te.sum()} deaths)")
    P, runs = over_seeds(lambda s: predict_set(fit_set(l1.loc[tr, m2], l1.loc[tr, m0], y[tr], sec, s),
                                               l1.loc[te, m2].reset_index(drop=True), l1.loc[te, m0], sec))
    rows, diffs = mu.bootstrap_compare(y[te], P, reference="age and sex only", pairs=PAIRS)
    for r in rows:
        r["accuracy_seed_sd"] = seed_sd(y[te], runs, r["feature_set"])
        r["calibration_slope_range"] = "{:.2f} to {:.2f}".format(*[f(calibration_slopes(y[te], P[r["feature_set"]])) for f in (min, max)])
    table = pd.DataFrame(rows).rename(columns={"feature_set": "inputs"})
    table.insert(0, "validation", name)
    print(table[["inputs", "n", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_auc", "macro_auc_ci_low",
                 "macro_auc_ci_high", "calibration_slope_range"]].to_string(index=False))
    return table, pd.DataFrame(diffs).assign(validation=name)


def random_splits(n_train, l1, y, m0, m2):
    """The same numbers of training and test deaths as in a temporal split, but drawn at random from all years."""
    probs = {}
    splits = list(StratifiedShuffleSplit(n_splits=N_RANDOM_SPLITS, train_size=n_train, test_size=len(y) - n_train, random_state=MAIN_SEED).split(l1, y))
    for i, (tr, te) in enumerate(splits):
        def run(s):
            return {name: mu.make_model("HistGB", n_train=n_train).fit(l1.iloc[tr][cols], y[tr]).predict_proba(l1.iloc[te][cols])
                    for name, cols in [("age and sex only", m0), (STD, m2)]}
        for name, p in over_seeds(run)[0].items():
            probs.setdefault(name, []).append((mu.accuracy(y[te], p), mu.fast_ovr_auc(y[te], p)))
    return pd.DataFrame([{"validation": f"random split of the same size (mean of {N_RANDOM_SPLITS})", "inputs": k, "n": len(y) - n_train,
                          "accuracy": round(np.mean(v, axis=0)[0], 3), "accuracy_split_sd": round(np.std(v, axis=0, ddof=1)[0], 3),
                          "macro_auc": round(np.mean(v, axis=0)[1], 3), "macro_auc_split_sd": round(np.std(v, axis=0, ddof=1)[1], 3)}
                         for k, v in probs.items()])


def plot_validation(temporal, regional):
    """Accuracy and macro AUC of the standard model inside and outside the training data."""
    acc_tab = pd.read_csv(config.TABLES_DIR / "accuracy_metrics.csv")
    internal = acc_tab[(acc_tab["level"] == "Level1") & (acc_tab["model"] == "HistGB") & (acc_tab["feature_set"] == "M2_med_history")].iloc[0]
    res = [internal, temporal.set_index("inputs").loc[STD],
           regional[regional["validation"] == "pooled over held-out county groups"].set_index("inputs").loc[STD]]
    labels = ["Internal\n(5 x 5 cross-validation)", "Later years\n(2015 on)", "Other regions\n(held-out counties)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title, lims in [(axes[0], "accuracy", "Accuracy, all inputs", (0.45, 0.70)), (axes[1], "macro_auc", "Macro AUC, all inputs", (0.68, 0.85))]:
        for i, r in enumerate(res):
            v, lo, hi = r[metric], r[metric + "_ci_low"], r[metric + "_ci_high"]
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", color="#1f77b4", ms=8, capsize=4, lw=2)
            ax.text(i, hi + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(*lims)
        ax.set_title(title, fontsize=10); ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle("Does the estimate hold for later years and other regions? (95% intervals)", fontsize=11)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    m0, m2 = nested["M0_base"], nested["M2_med_history"]
    l1, y = mu.level1_frame(cohort, features, extra=["death_year", "death_county"])
    sec = mu.Sections(m2)
    year = pd.to_numeric(l1["death_year"], errors="coerce").values
    n_blank = sec.not_recorded(l1).sum(axis=1)

    # ---------- A. Later years ----------
    temporal, diff_t = later_years(2014, l1, y, year, m0, m2, sec)
    temporal.to_csv(config.TABLES_DIR / "validation_temporal.csv", index=False)
    change, diff_c = later_years(2013, l1, y, year, m0, m2, sec)          # split where the recording changed
    change = pd.concat([change, random_splits(int((year <= 2013).sum()), l1, y, m0, m2)], ignore_index=True)
    change.to_csv(config.TABLES_DIR / "validation_recording_change.csv", index=False)
    print(change.tail(2)[["validation", "inputs", "n", "accuracy", "accuracy_split_sd", "macro_auc", "macro_auc_split_sd"]].to_string(index=False))
    mu.log("A split at the change in recording done", t0)

    # Shortlists: model trained to 2013, thresholds from 2014, coverage on 2015 on.
    fit, cal, te = year <= 2013, year == 2014, year >= 2015
    yt = y[te]
    def calibrate(s):
        std_c = mu.make_model("HistGB", n_train=int(fit.sum())).fit(l1.loc[fit, m2], y[fit])
        return {"cal": std_c.predict_proba(l1.loc[cal, m2]), "te": std_c.predict_proba(l1.loc[te, m2])}
    avg, _ = over_seeds(calibrate)
    p_cal, p_te = avg["cal"], avg["te"]
    s_cal = 1 - p_cal[np.arange(cal.sum()), y[cal]]
    b_cal, b_te = band_of(n_blank[cal]), band_of(n_blank[te])
    srows = []
    for alpha in [0.10, 0.05]:
        for method in ["one threshold", "threshold adjusted for blank sections"]:
            sets = np.zeros_like(p_te, dtype=bool)
            if method == "one threshold":
                sets = p_te >= 1 - threshold(s_cal, alpha)
            else:
                for b in np.unique(b_te):
                    m = b_te == b
                    sets[m] = p_te[m] >= 1 - threshold(s_cal[b_cal == b], alpha)
            hit = sets[np.arange(len(yt)), yt]
            row = {"target_coverage_pct": round(100 * (1 - alpha)), "method": method, "n_test": int(len(yt)),
                   "n_calibration": int(cal.sum()), "coverage_pct": round(100 * float(hit.mean()), 1),
                   "mean_shortlist_size": round(float(sets.sum(axis=1).mean()), 2)}
            for b in [b_ for b_, _, _ in BANDS]:
                m = b_te == b
                row[f"coverage_pct_{b.replace(' ', '_')}_blank"] = round(100 * float(hit[m].mean()), 1) if m.sum() >= 10 else np.nan
            srows.append(row)
    short = pd.DataFrame(srows)
    short.to_csv(config.TABLES_DIR / "validation_temporal_shortlists.csv", index=False)
    print(short.to_string(index=False))
    mu.log("A later years done", t0)

    # ---------- B. Other regions ----------
    county = l1["death_county"].fillna("unknown").values
    folds = list(GroupKFold(n_splits=5).split(l1, y, groups=county))
    pooled = {}
    pooled_runs = [{} for _ in SEEDS]
    fold_rows = []
    for g, (tr_i, te_i) in enumerate(folds):
        Pg, runs = over_seeds(lambda s: predict_set(fit_set(l1.iloc[tr_i][m2], l1.iloc[tr_i][m0], y[tr_i], sec, s),
                                                    l1.iloc[te_i][m2].reset_index(drop=True), l1.iloc[te_i][m0], sec))
        for store, probs in [(pooled, Pg)] + list(zip(pooled_runs, runs)):
            for k, v in probs.items():
                store.setdefault(k, np.zeros((len(y), 3)))[te_i] = v
        mu.log(f"B county group {g + 1} done", t0)
        counts = np.bincount(y[te_i], minlength=3)
        fold_rows.append({"validation": f"held-out county group {g + 1}", "n": len(te_i),
                          "class_counts": "; ".join(f"{c}: {n if n >= 5 else '<5'}" for c, n in zip(C, counts)),
                          "accuracy_all_inputs": round(mu.accuracy(y[te_i], Pg[STD]), 3),
                          "macro_auc_all_inputs": round(mu.fast_ovr_auc(y[te_i], Pg[STD]), 3),
                          "accuracy_age_sex_only": round(mu.accuracy(y[te_i], Pg["age and sex only"]), 3)})
    rows, diff_r = mu.bootstrap_compare(y, pooled, reference="age and sex only", pairs=PAIRS)
    for r in rows:
        r["accuracy_seed_sd"] = seed_sd(y, pooled_runs, r["feature_set"])
    regional = pd.DataFrame(rows).rename(columns={"feature_set": "inputs"})
    regional.insert(0, "validation", "pooled over held-out county groups")
    regional = pd.concat([regional, pd.DataFrame(fold_rows)], ignore_index=True)
    regional.to_csv(config.TABLES_DIR / "validation_regional.csv", index=False)
    print(regional[["validation", "inputs", "n", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_auc",
                    "accuracy_all_inputs", "macro_auc_all_inputs"]].to_string(index=False))

    diffs = pd.concat([diff_t, diff_c, pd.DataFrame(diff_r).assign(validation="pooled over held-out county groups")])
    diffs = diffs[["validation", "comparison", "n", "accuracy_gain", "accuracy_ci_low", "accuracy_ci_high",
                   "macro_auc_gain", "macro_auc_ci_low", "macro_auc_ci_high"]]
    diffs.to_csv(config.TABLES_DIR / "validation_differences.csv", index=False)
    print(diffs.to_string(index=False))

    plot_validation(temporal, regional)
    mu.log("07b_validation finished", t0)
