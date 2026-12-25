"""Step 4e - Do the missing-information results depend on the random seed?

Step 4 uses one seed (42) for the cross-validation folds, the learners and the sections withheld from
the training copies. Here its central results are recomputed with the ten seeds of step 3b: accuracy
with everything except age and sex withheld (five handlings), the split of the standard model's loss
into information and misreading, the comparison over all 256 combinations of available sections, and
the Shapley value of every section. The seed-42 row must reproduce the tables of step 4.

Run from the repository root (about 4 minutes per seed). The seeds can be divided between processes:
    .venv\\Scripts\\python.exe -W ignore -u src/04e_seed_stability.py 42 1 2 3 4
    .venv\\Scripts\\python.exe -W ignore -u src/04e_seed_stability.py 5 6 7 8 9
Without numbers all ten seeds are run. One small file per seed is kept in data/processed (git-ignored);
the tables are written as soon as all ten are there.

Outputs: tables/missing_seeds.csv (one row per seed),
         tables/missing_seeds_summary.csv (mean, standard deviation and range over the seeds)
"""
import importlib
import sys
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]          # the seeds of 03b_seed_variation.py
CHUNK = 32                                        # combinations predicted per call (memory)
step4 = importlib.import_module("04_missing_information")


def seed_file(seed):
    return config.PROCESSED_DIR / f"missing_seed_{seed}{'_fast' if config.FAST else ''}.csv"


def one_seed(seed, l1, y, m0, m2, sec):
    """The protocol of step 4 with another seed; returns one row of results."""
    config.SEED = seed                            # read at call time by mu.cv_splits and mu.make_model
    n, S = len(y), len(sec.names)
    X = l1[m2]
    available = np.array([[(p >> j) & 1 == 1 for j in range(S)] for p in range(2 ** S)])
    splits, R = mu.cv_splits(X, y)
    lattice = {m: np.zeros((R, 2 ** S, n, 3)) for m in ["standard", "withholding_trained"]}
    none = {m: np.zeros((R, n, 3)) for m in ["dedicated_age_sex", "typical_values", "multiple_imputation"]}
    for f, (rep, tr, te) in enumerate(splits):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        std = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr, y[tr])
        robust = sec.fit_withholding_model(X_tr, y[tr], seed=seed + f)
        base = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr])
        every = sec.mask(len(te), sec.names)
        none["dedicated_age_sex"][rep, te] = base.predict_proba(l1.iloc[te][m0])
        none["typical_values"][rep, te] = std.predict_proba(sec.as_imputed(X_te, every, sec.typical_values(X_tr)))
        none["multiple_imputation"][rep, te] = sec.predict_multiply_imputed(std, X_te, every, sec.fit_imputers(X_tr, seed=seed + 100 * f))
        vals = X_te[sec.columns].values
        for start in range(0, 2 ** S, CHUNK):
            ids = np.arange(start, min(start + CHUNK, 2 ** S))
            X_rep = pd.DataFrame(np.tile(vals, (len(ids), 1)), columns=sec.columns)
            hid = np.repeat(~available[ids], len(te), axis=0)
            shape = (len(ids), len(te), 3)
            lattice["standard"][rep][np.ix_(ids, te)] = std.predict_proba(sec.as_not_recorded(X_rep, hid)).reshape(shape)
            lattice["withholding_trained"][rep][np.ix_(ids, te)] = robust.predict_proba(sec.as_withheld(X_rep, hid)).reshape(shape)

    right = {m: (p.mean(axis=0).argmax(axis=-1) == y).sum(axis=1) for m, p in lattice.items()}      # people classified correctly
    base_right = int((none["dedicated_age_sex"].mean(axis=0).argmax(axis=1) == y).sum())
    acc = {m: v / n for m, v in right.items()}
    acc0 = {m: mu.accuracy(y, p.mean(axis=0)) for m, p in none.items()}
    full, incomplete = 2 ** S - 1, available.sum(axis=1) < S
    total = acc["standard"][full] - acc["standard"][0]
    misreading = acc0["dedicated_age_sex"] - acc["standard"][0]
    phi = step4.shapley_weights(S) @ acc["withholding_trained"]
    return {"seed": seed, "complete_standard": acc["standard"][full], "complete_withholding_trained": acc["withholding_trained"][full],
            "none_read_as_blank": acc["standard"][0], "none_typical_values": acc0["typical_values"],
            "none_multiple_imputation": acc0["multiple_imputation"], "none_dedicated_age_sex": acc0["dedicated_age_sex"],
            "none_withholding_trained": acc["withholding_trained"][0],
            "total_loss": total, "information_loss": acc["standard"][full] - acc0["dedicated_age_sex"], "misreading_loss": misreading,
            "misreading_share": misreading / total, "withholding_trained_loss": acc["standard"][full] - acc["withholding_trained"][0],
            "mean_gain_over_standard": float((acc["withholding_trained"] - acc["standard"])[incomplete].mean()),
            "n_withholding_trained_better": int((right["withholding_trained"] > right["standard"])[incomplete].sum()),
            "n_standard_below_age_sex": int((right["standard"] < base_right)[incomplete].sum()),
            "n_withholding_trained_below_age_sex": int((right["withholding_trained"] < base_right)[incomplete].sum()),
            **{f"shapley_{s}": phi[j] for j, s in enumerate(sec.names)}}


def check_seed_42(row, sec):
    """The seed-42 row must agree with the published tables of step 4 (rounded to 3 or 4 decimals there)."""
    every = "Everything except age and sex"
    sc = pd.read_csv(config.TABLES_DIR / "missing_withheld_scenarios.csv").set_index(["hidden_at_test_time", "handling"])["accuracy"]
    for col, key in [("complete_standard", ("nothing hidden", "not_recorded")), ("complete_withholding_trained", ("nothing hidden", "withheld_model")),
                     ("none_read_as_blank", (every, "not_recorded")), ("none_typical_values", (every, "imputed")),
                     ("none_multiple_imputation", (every, "multiple_imputation")), ("none_dedicated_age_sex", (every, "reduced_model")),
                     ("none_withholding_trained", (every, "withheld_model"))]:
        assert abs(row[col] - sc.loc[key]) < 0.0006, (col, row[col], sc.loc[key])
    lat = pd.read_csv(config.TABLES_DIR / "missing_lattice_summary.csv").set_index("sections_available").loc["0 to 7 (any section unavailable)"]
    assert row["n_withholding_trained_better"] == lat["withheld_better_n"] and row["n_standard_below_age_sex"] == lat["standard_below_age_sex_n"]
    val = pd.read_csv(config.TABLES_DIR / "missing_section_values.csv").set_index("section")["shapley_accuracy"]
    for s in sec.names:
        assert abs(row[f"shapley_{s}"] - val[mu.SECTION_LABELS[s]]) < 0.00006, s


if __name__ == "__main__":
    t0 = time.time()
    seeds = [int(a) for a in sys.argv[1:]] or SEEDS
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    l1, y = mu.level1_frame(cohort, features)
    sec = mu.Sections(nested["M2_med_history"])
    for seed in seeds:
        row = one_seed(seed, l1, y, nested["M0_base"], nested["M2_med_history"], sec)
        if seed == 42 and not config.FAST:
            check_seed_42(row, sec)
        pd.DataFrame([row]).to_csv(seed_file(seed), index=False)
        mu.log(f"seed {seed} done", t0)

    if not config.FAST and all(seed_file(s).exists() for s in SEEDS):
        df = pd.concat([pd.read_csv(seed_file(s)) for s in SEEDS], ignore_index=True)
        check_seed_42(df[df["seed"] == 42].iloc[0], sec)
        df.round(4).to_csv(config.TABLES_DIR / "missing_seeds.csv", index=False)
        q = df.drop(columns="seed")
        summary = pd.DataFrame({"quantity": q.columns, "seed_42": q.iloc[0].values, "mean": q.mean().values, "sd": q.std().values,
                                "min": q.min().values, "max": q.max().values}).round(4)
        summary.to_csv(config.TABLES_DIR / "missing_seeds_summary.csv", index=False)
        print(summary.to_string(index=False))
    mu.log("04e_seed_stability finished", t0)
