"""Step 3b - Sensitivity of the accuracy results to the random seed.

The main analysis uses one seed (42) for the cross-validation folds and for the learners.
Here the same protocol (stratified 5-fold cross-validation repeated five times, out-of-fold
probabilities averaged per person) is rerun with ten seeds: 42 and 1 to 9. The seed sets both
the fold split and the learners' random state. For every learner and input set of the primary
outcome, accuracy and macro AUC are reported per seed and as mean and standard deviation over
the ten seeds. The seed-42 rows must reproduce tables/accuracy_metrics.csv exactly.

For gradient boosting, the accuracy gained from the record sections is also reported within
the subgroups of step 3 (sex, age, race, ethnicity), because small groups vary more.

Run from the repository root (the second line runs the subgroup part alone, about 5 minutes):
    .venv\\Scripts\\python.exe -W ignore -u src/03b_seed_variation.py
    .venv\\Scripts\\python.exe -W ignore -u src/03b_seed_variation.py subgroups

Outputs: tables/accuracy_seeds.csv (one row per seed, learner and input set; written after
         every seed), tables/accuracy_seeds_summary.csv (mean and SD over the seeds),
         tables/accuracy_subgroups_seeds.csv (gain within subgroups, mean and range over the seeds)
"""
import sys
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
MODELS = ["HistGB", "RF", "LogReg"]


def subgroup_rows(seed, l1, y, probs):
    """Gradient boosting within each subgroup: accuracy from age and sex only, accuracy and macro AUC from all inputs."""
    rows = []
    for kind, label, mask in mu.subgroups(l1):
        a0, a2 = (mu.accuracy(y[mask], probs[fs][mask]) for fs in ("M0_base", "M2_med_history"))
        rows.append({"seed": seed, "subgroup_type": kind, "subgroup": label, "n": int(mask.sum()), "accuracy_age_sex": a0,
                     "accuracy_all_inputs": a2, "gain": a2 - a0, "macro_auc": mu.fast_ovr_auc(y[mask], probs["M2_med_history"][mask])})
    return rows


def write_subgroups(rows):
    """Mean, standard deviation and range over the seeds; the seed-42 rows must reproduce the table of step 3."""
    df = pd.DataFrame(rows)
    pub = pd.read_csv(config.TABLES_DIR / "accuracy_subgroups.csv").set_index(["subgroup", "feature_set"])
    for _, r in df[df.seed == 42].iterrows():
        for fs, col in [("M0_base", "accuracy_age_sex"), ("M2_med_history", "accuracy_all_inputs")]:
            assert abs(r[col] - pub.loc[(r["subgroup"], fs), "accuracy"]) < 0.0006, (r["subgroup"], fs)
    out = (df.groupby(["subgroup_type", "subgroup"], sort=False)
             .agg(n=("n", "first"), n_seeds=("seed", "nunique"), accuracy_age_sex_mean=("accuracy_age_sex", "mean"),
                  accuracy_all_inputs_mean=("accuracy_all_inputs", "mean"), gain_mean=("gain", "mean"), gain_sd=("gain", "std"),
                  gain_min=("gain", "min"), gain_max=("gain", "max"), macro_auc_mean=("macro_auc", "mean"), macro_auc_sd=("macro_auc", "std"))
             .reset_index().round(4))
    out.to_csv(config.TABLES_DIR / "accuracy_subgroups_seeds.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    l1, y = mu.level1_frame(cohort, features)
    print(f"Level 1: {len(l1)} people | repeats per seed: {config.N_REPEATS} | seeds: {SEEDS}")
    if sys.argv[1:] == ["subgroups"]:
        part = {fs: nested[fs] for fs in ("M0_base", "M2_med_history")}
        sub = []
        for seed in SEEDS:
            config.SEED = seed
            sub += subgroup_rows(seed, l1, y, {fs: mu.repeated_oof_probs(l1[cols], y, "HistGB")[0] for fs, cols in part.items()})
            mu.log(f"seed {seed} done", t0)
        write_subgroups(sub)
        sys.exit()
    rows, sub = [], []
    for seed in SEEDS:
        config.SEED = seed          # read at call time by mu.cv_splits and mu.make_model
        probs = {m: {} for m in MODELS}
        for m in MODELS:
            for fs, cols in nested.items():
                probs[m][fs], _ = mu.repeated_oof_probs(l1[cols], y, m)
        probs["Ensemble"] = {fs: np.mean([probs[m][fs] for m in MODELS], axis=0) for fs in nested}
        for m, by_set in probs.items():
            for fs, p in by_set.items():
                pm = mu.point_metrics(y, p)
                rows.append({"seed": seed, "model": m, "feature_set": fs, "n": len(y),
                             "accuracy": round(pm["accuracy"], 4), "macro_auc": round(pm["macro_auc"], 4)})
        sub += subgroup_rows(seed, l1, y, probs["HistGB"])
        pd.DataFrame(rows).to_csv(config.TABLES_DIR / "accuracy_seeds.csv", index=False)
        mu.log(f"seed {seed} done", t0)

    df = pd.DataFrame(rows)
    # The seed-42 rows must reproduce the published accuracy table (rounded to 3 decimals there).
    pub = pd.read_csv(config.TABLES_DIR / "accuracy_metrics.csv")
    pub = pub[pub.level == "Level1"].set_index(["model", "feature_set"])
    s42 = df[df.seed == 42].set_index(["model", "feature_set"])
    for k in s42.index:
        for metric in ["accuracy", "macro_auc"]:
            assert abs(s42.loc[k, metric] - pub.loc[k, metric]) < 0.0006, (k, metric)
    summary = (df.groupby(["model", "feature_set"])
                 .agg(n_seeds=("seed", "nunique"), accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                      accuracy_min=("accuracy", "min"), accuracy_max=("accuracy", "max"),
                      macro_auc_mean=("macro_auc", "mean"), macro_auc_sd=("macro_auc", "std"),
                      macro_auc_min=("macro_auc", "min"), macro_auc_max=("macro_auc", "max"))
                 .reset_index().round(4))
    summary.to_csv(config.TABLES_DIR / "accuracy_seeds_summary.csv", index=False)
    print(summary.to_string(index=False))
    write_subgroups(sub)
    mu.log("seed variation done; seed 42 reproduces accuracy_metrics.csv", t0)
