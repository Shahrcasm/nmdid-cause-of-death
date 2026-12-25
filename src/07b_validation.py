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
the training and who is in the test data. Every model is fitted with 50 random
seeds and its probabilities are averaged: with only 493 later deaths, one fit
alone moves accuracy by one to two points, and an average of five fits still by
about one. The seed sets the learners' random state, the people set aside for
early stopping and the withheld sections.

Run from the repository root (about half a minute per seed). The seeds can be
divided between processes:
    .venv\\Scripts\\python.exe -W ignore -u src/07b_validation.py 1-25
    .venv\\Scripts\\python.exe -W ignore -u src/07b_validation.py 26-50
Without numbers all 50 seeds are run. One file with the predictions of each seed
is kept in data/processed (git-ignored); the tables are written as soon as all
50 are there.

Outputs: tables/validation_temporal.csv, validation_recording_change.csv,
         validation_temporal_shortlists.csv, validation_regional.csv,
         validation_differences.csv, figures/validation.png
"""
import sys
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
SEEDS = [42] if config.FAST else list(range(1, 51))     # includes the ten seeds of 03b_seed_variation.py
BASE = "age and sex only"
STD, WT = "all inputs (standard model)", "all inputs (withholding-trained model)"
STD_0, WT_0 = "everything hidden, read as blank (standard model)", "everything hidden (withholding-trained model)"
INPUTS = [BASE, STD, WT, STD_0, WT_0]           # order of the predictions in the seed files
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


def seed_file(seed):
    return config.PROCESSED_DIR / f"validation_seed_{seed}{'_fast' if config.FAST else ''}.npz"


def fit_and_predict(tr, te, seed, l1, y, m0, m2, sec):
    """The three models fitted to the rows `tr`, and their predictions for `te` in the order of INPUTS."""
    X, X0 = l1.iloc[te][m2].reset_index(drop=True), l1.iloc[te][m0]
    std = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m2], y[tr])
    base = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr])
    withheld = sec.fit_withholding_model(l1.iloc[tr][m2], y[tr], seed=seed)
    nothing, every = sec.mask(len(te), []), sec.mask(len(te), sec.names)
    return np.stack([base.predict_proba(X0), std.predict_proba(X), withheld.predict_proba(sec.as_withheld(X, nothing)),
                     std.predict_proba(sec.as_not_recorded(X, every)), withheld.predict_proba(sec.as_withheld(X, every))])


def one_seed(seed, l1, y, year, splits, folds, m0, m2, sec):
    """Every prediction of this step for one seed."""
    config.SEED = seed                          # read at call time by mu.make_model
    out = {f"after_{last}": fit_and_predict(np.flatnonzero(year <= last), np.flatnonzero(year > last), seed, l1, y, m0, m2, sec)
           for last in (2014, 2013)}
    out["random"] = np.stack([[mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][cols], y[tr]).predict_proba(l1.iloc[te][cols])
                               for cols in (m0, m2)] for tr, te in splits])
    out["counties"] = np.zeros((len(INPUTS), len(y), 3))
    for tr, te in folds:
        out["counties"][:, te] = fit_and_predict(tr, te, seed, l1, y, m0, m2, sec)
    config.SEED = MAIN_SEED
    return out


def seed_sd(y, runs):
    """Standard deviation of accuracy over single fits with different seeds."""
    return round(float(np.std([mu.accuracy(y, r) for r in runs], ddof=1)), 4) if len(runs) > 1 else np.nan


def later_years(last, runs, y, year):
    """Every model trained on the deaths up to `last` and tested on all later ones. `runs`: seeds x inputs x people x causes."""
    te = year > last
    name = f"trained to {last}, tested {last + 1} on"
    print(f"Temporal split: {name} ({(year <= last).sum()} and {te.sum()} deaths)")
    P = dict(zip(INPUTS, runs.mean(axis=0)))
    rows, diffs = mu.bootstrap_compare(y[te], P, reference=BASE, pairs=PAIRS)
    for r in rows:
        r["accuracy_seed_sd"] = seed_sd(y[te], runs[:, INPUTS.index(r["feature_set"])])
        r["calibration_slope_range"] = "{:.2f} to {:.2f}".format(*[f(calibration_slopes(y[te], P[r["feature_set"]])) for f in (min, max)])
    table = pd.DataFrame(rows).rename(columns={"feature_set": "inputs"})
    table.insert(0, "validation", name)
    print(table[["inputs", "n", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_auc", "macro_auc_ci_low",
                 "macro_auc_ci_high", "calibration_slope_range"]].to_string(index=False))
    return table, pd.DataFrame(diffs).assign(validation=name)


def random_splits(runs, splits, y):
    """The same numbers of training and test deaths as in a temporal split, but drawn at random from all years."""
    rows = []
    for j, name in enumerate([BASE, STD]):
        v = np.array([(mu.accuracy(y[te], runs[:, i, j].mean(axis=0)), mu.fast_ovr_auc(y[te], runs[:, i, j].mean(axis=0)))
                      for i, (_, te) in enumerate(splits)])
        rows.append({"validation": f"random split of the same size (mean of {N_RANDOM_SPLITS})", "inputs": name, "n": len(splits[0][1]),
                     "accuracy": round(v[:, 0].mean(), 3), "accuracy_split_sd": round(v[:, 0].std(ddof=1), 3),
                     "macro_auc": round(v[:, 1].mean(), 3), "macro_auc_split_sd": round(v[:, 1].std(ddof=1), 3)})
    return pd.DataFrame(rows)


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


def seeds_from(args):
    """Seeds named on the command line, single (7) or as a range (1-25); all of them without arguments."""
    ends = [a.split("-") for a in args]
    return [s for e in ends for s in range(int(e[0]), int(e[-1]) + 1)] or SEEDS


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    m0, m2 = nested["M0_base"], nested["M2_med_history"]
    l1, y = mu.level1_frame(cohort, features, extra=["death_year", "death_county"])
    sec = mu.Sections(m2)
    year = pd.to_numeric(l1["death_year"], errors="coerce").values
    n_blank = sec.not_recorded(l1).sum(axis=1)
    n_early = int((year <= 2013).sum())
    splits = list(StratifiedShuffleSplit(n_splits=N_RANDOM_SPLITS, train_size=n_early, test_size=len(y) - n_early, random_state=MAIN_SEED).split(l1, y))
    folds = list(GroupKFold(n_splits=5).split(l1, y, groups=l1["death_county"].fillna("unknown").values))

    for s in seeds_from(sys.argv[1:]):
        np.savez(seed_file(s), y=y, **{k: v.astype(np.float32) for k, v in one_seed(s, l1, y, year, splits, folds, m0, m2, sec).items()})
        mu.log(f"seed {s} done", t0)
    missing = [s for s in SEEDS if not seed_file(s).exists()]
    if missing:
        print(f"Tables not written yet: {len(missing)} of {len(SEEDS)} seeds still missing.")
        sys.exit()
    stored = [np.load(seed_file(s)) for s in SEEDS]
    assert all(np.array_equal(f["y"], y) for f in stored), "seed files belong to another cohort: run all seeds again"
    R = {k: np.stack([f[k] for f in stored]).astype(float) for k in ["after_2014", "after_2013", "random", "counties"]}

    # ---------- A. Later years ----------
    temporal, diff_t = later_years(2014, R["after_2014"], y, year)
    temporal.to_csv(config.TABLES_DIR / "validation_temporal.csv", index=False)
    change, diff_c = later_years(2013, R["after_2013"], y, year)          # split where the recording changed
    change = pd.concat([change, random_splits(R["random"], splits, y)], ignore_index=True)
    change.to_csv(config.TABLES_DIR / "validation_recording_change.csv", index=False)
    print(change.tail(2)[["validation", "inputs", "n", "accuracy", "accuracy_split_sd", "macro_auc", "macro_auc_split_sd"]].to_string(index=False))

    # Shortlists: model trained to 2013, thresholds from 2014, coverage on 2015 on.
    p13, y13, b13 = R["after_2013"][:, INPUTS.index(STD)].mean(axis=0), y[year > 2013], band_of(n_blank[year > 2013])
    cal = year[year > 2013] == 2014
    p_cal, p_te, yt, b_cal, b_te = p13[cal], p13[~cal], y13[~cal], b13[cal], b13[~cal]
    s_cal = 1 - p_cal[np.arange(cal.sum()), y13[cal]]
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

    # ---------- B. Other regions ----------
    pooled = dict(zip(INPUTS, R["counties"].mean(axis=0)))
    fold_rows = []
    for g, (_, te_i) in enumerate(folds):
        counts = np.bincount(y[te_i], minlength=3)
        fold_rows.append({"validation": f"held-out county group {g + 1}", "n": len(te_i),
                          "class_counts": "; ".join(f"{c}: {n if n >= 5 else '<5'}" for c, n in zip(C, counts)),
                          "accuracy_all_inputs": round(mu.accuracy(y[te_i], pooled[STD][te_i]), 3),
                          "macro_auc_all_inputs": round(mu.fast_ovr_auc(y[te_i], pooled[STD][te_i]), 3),
                          "accuracy_age_sex_only": round(mu.accuracy(y[te_i], pooled[BASE][te_i]), 3)})
    rows, diff_r = mu.bootstrap_compare(y, pooled, reference=BASE, pairs=PAIRS)
    for r in rows:
        r["accuracy_seed_sd"] = seed_sd(y, R["counties"][:, INPUTS.index(r["feature_set"])])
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
