"""Step 4h - Does the advantage of the withholding-trained model come from averaging over repetitions?

Step 4 averages each person's held-out probabilities over the five repetitions of the cross-validation.
An average of five models is a small ensemble, and it may help one model more than another. Here the two
models are compared for all 256 combinations of available sections within each repetition as well,
and the split of the loss into information and misreading is repeated.

Run from the repository root after 04 (about 4 minutes):
    .venv\\Scripts\\python.exe -W ignore -u src/04h_single_repetitions.py

Output: tables/missing_single_repetitions.csv (one row per repetition and one for the averaged
probabilities; the latter must reproduce the tables of step 4)
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

CHUNK = 32                                        # combinations predicted per call (memory)


def summary(right, base_right, n, k):
    """One row of the table from the numbers of people classified correctly (k: sections available)."""
    acc = {m: v / n for m, v in right.items()}
    base, full, none, incomplete = base_right / n, int(np.argmax(k)), int(np.argmin(k)), k < k.max()
    gain = acc["withholding_trained"] - acc["standard"]
    total, misreading = acc["standard"][full] - acc["standard"][none], base - acc["standard"][none]
    return {"complete_standard": acc["standard"][full], "complete_withholding_trained": acc["withholding_trained"][full],
            "none_read_as_blank": acc["standard"][none], "none_dedicated_age_sex": base,
            "none_withholding_trained": acc["withholding_trained"][none],
            "total_loss": total, "information_loss": acc["standard"][full] - base, "misreading_loss": misreading,
            "misreading_share": misreading / total,
            "mean_accuracy_standard": acc["standard"][incomplete].mean(),
            "mean_accuracy_withholding_trained": acc["withholding_trained"][incomplete].mean(),
            "mean_gain_over_standard": gain[incomplete].mean(),
            "n_withholding_trained_better": int((right["withholding_trained"] > right["standard"])[incomplete].sum()),
            **{f"gain_with_{j}_sections": gain[k == j].mean() for j in range(k.max() + 1)}}


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    l1, y = mu.level1_frame(cohort, features)
    nested = mu.get_nested_sets(features)
    m0, X = nested["M0_base"], l1[nested["M2_med_history"]]
    sec = mu.Sections(list(X.columns))
    n, S = len(y), len(sec.names)
    available = np.array([[(p >> j) & 1 == 1 for j in range(S)] for p in range(2 ** S)])
    k = available.sum(axis=1)
    splits, R = mu.cv_splits(X, y)
    prob = {m: np.zeros((R, 2 ** S, n, 3), dtype=np.float32) for m in ["standard", "withholding_trained"]}
    base = np.zeros((R, n, 3))
    for f, (rep, tr, te) in enumerate(splits):    # the folds, models and seeds of step 4
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        std = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr, y[tr])
        robust = sec.fit_withholding_model(X_tr, y[tr], seed=config.SEED + f)
        base[rep, te] = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr]).predict_proba(l1.iloc[te][m0])
        vals = X_te[sec.columns].values
        for start in range(0, 2 ** S, CHUNK):
            ids = np.arange(start, min(start + CHUNK, 2 ** S))
            X_rep = pd.DataFrame(np.tile(vals, (len(ids), 1)), columns=sec.columns)
            hid = np.repeat(~available[ids], len(te), axis=0)
            shape = (len(ids), len(te), 3)
            prob["standard"][rep][np.ix_(ids, te)] = std.predict_proba(sec.as_not_recorded(X_rep, hid)).reshape(shape)
            prob["withholding_trained"][rep][np.ix_(ids, te)] = robust.predict_proba(sec.as_withheld(X_rep, hid)).reshape(shape)
        if (f + 1) % (len(splits) // R) == 0:
            mu.log(f"repetition {rep + 1} of {R} done", t0)

    correct = lambda p: (p.argmax(axis=-1) == y).sum(axis=-1)
    rows = [{"held_out_probabilities": f"repetition {r + 1}", **summary({m: correct(p[r]) for m, p in prob.items()}, correct(base[r]), n, k)}
            for r in range(R)]
    averaged = {m: correct(p.mean(axis=0)) for m, p in prob.items()}
    rows.append({"held_out_probabilities": "averaged over the repetitions", **summary(averaged, correct(base.mean(axis=0)), n, k)})
    if not config.FAST:                           # the averaged row must agree with the published tables of step 4
        lattice = pd.read_csv(config.TABLES_DIR / "missing_lattice.csv").set_index("combination_id")
        for m, col in [("standard", "accuracy_standard_left_blank"), ("withholding_trained", "accuracy_withheld_model")]:
            assert np.allclose(lattice.loc[range(2 ** S), col], averaged[m] / n, atol=1.1e-3), f"{m} differs from step 4"
    table = pd.DataFrame(rows).round(4)
    table.to_csv(config.TABLES_DIR / "missing_single_repetitions.csv", index=False)
    print(table.T.to_string())
    mu.log("04h_single_repetitions finished", t0)
