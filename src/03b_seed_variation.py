"""Step 3b - Sensitivity of the accuracy results to the random seed.

The main analysis uses one seed (42) for the cross-validation folds and for the learners.
Here the same protocol (stratified 5-fold cross-validation repeated five times, out-of-fold
probabilities averaged per person) is rerun with ten seeds: 42 and 1 to 9. The seed sets both
the fold split and the learners' random state. For every learner and input set of the primary
outcome, accuracy and macro AUC are reported per seed and as mean and standard deviation over
the ten seeds. The seed-42 rows must reproduce tables/accuracy_metrics.csv exactly.

Run from the repository root:
    .venv\\Scripts\\python.exe -W ignore -u src/03b_seed_variation.py

Outputs: tables/accuracy_seeds.csv (one row per seed, learner and input set; written after
         every seed), tables/accuracy_seeds_summary.csv (mean and SD over the seeds)
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
MODELS = ["HistGB", "RF", "LogReg"]

if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    l1, y = mu.level1_frame(cohort, features)
    print(f"Level 1: {len(l1)} people | repeats per seed: {config.N_REPEATS} | seeds: {SEEDS}")
    rows = []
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
    mu.log("seed variation done; seed 42 reproduces accuracy_metrics.csv", t0)
