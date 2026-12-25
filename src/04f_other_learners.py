"""Step 4f - Is the misreading of unavailable sections specific to gradient boosting?

Step 4 studies withheld sections with gradient boosting only. Here random forest, logistic regression
and the ensemble of the three learners go through the same test on the same folds: each learner is
trained on the records as they are (standard model), on age and sex only (dedicated model) and on
copies with randomly withheld sections (withholding-trained model). Both models are then asked for
all 256 combinations of available sections. The gradient-boosting predictions come from step 4, so
its row must reproduce the published numbers.

Run from the repository root after 03 and 04 (about 5 minutes on a dual-core laptop):
    .venv\\Scripts\\python.exe -W ignore -u src/04f_other_learners.py

Output: tables/missing_other_learners.csv (one row per learner, paired bootstrap intervals)
"""
import importlib
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

CHUNK = 32                                        # combinations predicted per call (memory)
step4 = importlib.import_module("04_missing_information")


def one_learner(name, l1, y, m0, m2, sec, available, t0):
    """Held-out probabilities averaged over the repetitions: standard and withholding-trained model
    for every combination of available sections, dedicated model for age and sex."""
    n, X = len(y), l1[m2]
    splits, R = mu.cv_splits(X, y)
    standard, robust, dedicated = np.zeros((len(available), n, 3)), np.zeros((len(available), n, 3)), np.zeros((n, 3))
    for f, (rep, tr, te) in enumerate(splits):
        X_tr, vals = X.iloc[tr], X.iloc[te][sec.columns].values
        std = mu.make_model(name, n_train=len(tr)).fit(X_tr, y[tr])
        rob = sec.fit_withholding_model(X_tr, y[tr], seed=config.SEED + f, model_name=name)
        dedicated[te] += mu.make_model(name, n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr]).predict_proba(l1.iloc[te][m0]) / R
        for start in range(0, len(available), CHUNK):
            ids = np.arange(start, min(start + CHUNK, len(available)))
            X_rep = pd.DataFrame(np.tile(vals, (len(ids), 1)), columns=sec.columns)
            hid = np.repeat(~available[ids], len(te), axis=0)
            shape = (len(ids), len(te), 3)
            standard[np.ix_(ids, te)] += std.predict_proba(sec.as_not_recorded(X_rep, hid)).reshape(shape) / R
            robust[np.ix_(ids, te)] += rob.predict_proba(sec.as_withheld(X_rep, hid)).reshape(shape) / R
        if (f + 1) % 5 == 0:
            mu.log(f"{name}: repeat {rep + 1} of {R} done", t0)
    return standard, robust, dedicated


def summarise(name, standard, robust, dedicated, y, Wb):
    """One row of results; every interval uses the same resamples of people as the other tables."""
    n, full = len(y), len(standard) - 1
    c_std, c_rob, c_ded = (step4.correct_matrix(p, y) for p in (standard, robust, dedicated))
    d_std, d_rob, d_ded = (c @ Wb / n for c in (c_std, c_rob, c_ded))
    row = {"model": name, "n": n}

    def add(tag, point, draws, nd=3):
        row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = step4.est_ci(point, draws, nd)

    add("complete_standard", c_std[full].mean(), d_std[full])
    add("complete_withholding_trained", c_rob[full].mean(), d_rob[full])
    add("none_read_as_blank", c_std[0].mean(), d_std[0])
    add("none_dedicated_age_sex", c_ded.mean(), d_ded)
    add("none_withholding_trained", c_rob[0].mean(), d_rob[0])
    add("total_loss", c_std[full].mean() - c_std[0].mean(), d_std[full] - d_std[0])
    add("information_loss", c_std[full].mean() - c_ded.mean(), d_std[full] - d_ded)
    add("misreading_loss", c_ded.mean() - c_std[0].mean(), d_ded - d_std[0])
    total = d_std[full] - d_std[0]
    if row["total_loss_ci_low"] >= step4.SHARE_MIN_LOSS:
        add("misreading_share_pct", 100 * (c_ded.mean() - c_std[0].mean()) / (c_std[full].mean() - c_std[0].mean()),
            100 * (d_ded - d_std[0]) / total, 1)
    add("none_withholding_trained_minus_standard", c_rob[0].mean() - c_std[0].mean(), d_rob[0] - d_std[0])
    pred0 = standard[0].argmax(axis=1)
    for i, c in enumerate(mu.LEVEL1_CLASSES):
        row[f"none_read_as_blank_recall_{c}"] = round(float((pred0[y == i] == i).mean()), 3)
    diff, d_diff = c_rob[:full].mean(axis=1) - c_std[:full].mean(axis=1), d_rob[:full] - d_std[:full]
    lo, hi = np.percentile(d_diff, [2.5, 97.5], axis=1)
    row["n_incomplete_combinations"] = full
    row["n_withholding_trained_better"] = int((c_rob[:full].sum(axis=1) > c_std[:full].sum(axis=1)).sum())
    row["n_clearly_better"], row["n_clearly_worse"] = int((lo > 0).sum()), int((hi < 0).sum())
    add("mean_gain_over_standard", diff.mean(), d_diff.mean(axis=0))
    row["n_standard_below_age_sex"] = int((c_std[:full].sum(axis=1) < c_ded.sum()).sum())
    row["n_withholding_trained_below_age_sex"] = int((c_rob[:full].sum(axis=1) < c_ded.sum()).sum())
    return row


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    m0, m2 = nested["M0_base"], nested["M2_med_history"]
    l1, y = mu.level1_frame(cohort, features)
    sec = mu.Sections(m2)
    S = len(sec.names)
    available = np.array([[(p >> j) & 1 == 1 for j in range(S)] for p in range(2 ** S)])

    stored = np.load(config.PROCESSED_DIR / "oof_level1_lattice.npz")
    assert (stored["y"] == y).all() and (stored["available"] == available).all(), "step 4 was run on other data"
    none_id = int(np.flatnonzero(stored["dedicated_ids"] == 0)[0])
    P = {"HistGB": (stored["standard_left_blank"], stored["withheld_model"], stored["dedicated"][none_id])}
    for name in ["RF", "LogReg"]:
        P[name] = one_learner(name, l1, y, m0, m2, sec, available, t0)
    P["Ensemble"] = tuple(np.mean([P[m][k] for m in ("HistGB", "RF", "LogReg")], axis=0) for k in range(3))

    Wb = step4.boot_weights(y, config.N_BOOT)
    table = pd.DataFrame([summarise(m, *P[m], y, Wb) for m in ["HistGB", "RF", "LogReg", "Ensemble"]])
    if not config.FAST:
        # complete records and age and sex only must agree with step 3; gradient boosting with step 4
        acc = pd.read_csv(config.TABLES_DIR / "accuracy_metrics.csv")
        acc = acc[acc["level"] == "Level1"].set_index(["model", "feature_set"])["accuracy"]
        for _, r in table.iterrows():
            assert abs(r["complete_standard"] - acc.loc[(r["model"], "M2_med_history")]) < 0.0011, r["model"]
            assert abs(r["none_dedicated_age_sex"] - acc.loc[(r["model"], "M0_base")]) < 0.0011, r["model"]
        d = pd.read_csv(config.TABLES_DIR / "missing_loss_decomposition.csv")
        d = d[(d["hidden_at_test_time"] == "Everything except age and sex") & (d["handling"] == "not_recorded")].iloc[0]
        h = table.set_index("model").loc["HistGB"]
        for a, b in [("total_loss", "total_loss"), ("information_loss", "information_loss"), ("misreading_loss", "handling_loss")]:
            for end in ("", "_ci_low", "_ci_high"):
                assert abs(h[a + end] - d[b + end]) < 0.0011, (a + end, h[a + end], d[b + end])
        lat = pd.read_csv(config.TABLES_DIR / "missing_lattice_summary.csv").set_index("sections_available").loc["0 to 7 (any section unavailable)"]
        assert h["n_withholding_trained_better"] == lat["withheld_better_n"] and h["n_standard_below_age_sex"] == lat["standard_below_age_sex_n"]
    table.to_csv(config.TABLES_DIR / "missing_other_learners.csv", index=False)
    print(table.T.to_string(header=False))
    mu.log("04f_other_learners finished", t0)
