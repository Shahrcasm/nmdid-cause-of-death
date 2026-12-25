"""Step 4d - Ablation: what does the separate "not available" indicator add?

The withholding-trained model of step 4 differs from the standard model in two ways: its training data
contain copies with sections withheld at random, and a withheld section is marked by an indicator of its
own instead of looking like a section the investigator left blank. This script separates the two. A
third model is trained on exactly the same copies (same folds, random masks and settings), but a
withheld section is presented as an investigator blank, in training and at prediction time, so the two
states cannot be told apart.

The comparison covers records as collected (overall and by number of sections the investigator left
blank), the named scenarios of step 4 and all 256 combinations of available sections. Predictions of the
standard and the withholding-trained model are read from step 4's cache (data/processed, git-ignored).
Accuracy uses probabilities averaged over the repetitions; intervals are paired percentile intervals
from the bootstrap resamples of people used throughout.

Run from the repository root (after 04_missing_information.py):
    .venv\\Scripts\\python.exe -W ignore -u src/04d_indicator_ablation.py

Outputs: tables/missing_indicator_ablation.csv, tables/missing_indicator_ablation_summary.csv
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

CHUNK = 32             # combinations predicted per call (memory)
BANDS = [("none", 0, 0), ("1 to 3", 1, 3), ("4 or 5", 4, 5), ("6", 6, 6), ("7 or 8", 7, 8)]


def boot_weights(y, n_boot, n_classes=3):
    """Bootstrap resamples of people as weights (people x resamples); identical to step 4."""
    rng = np.random.default_rng(config.SEED)
    n, cols = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < n_classes:
            continue
        cols.append(np.bincount(idx, minlength=n))
    return np.array(cols, dtype=float).T


def fit_without_indicator(sec, X_tr, y_tr, seed):
    """Same people, copies and random masks as Sections.fit_withholding_model, with withheld sections
    shown as investigator blanks."""
    def copies(X, y, s):
        rng, n_tr, k = np.random.default_rng(s), len(X), len(sec.names)
        parts = [sec.as_not_recorded(X, np.zeros((n_tr, k), dtype=bool))]
        for r in mu.WITHHOLD_RATES:
            parts.append(sec.as_not_recorded(X, rng.random((n_tr, k)) < r))
        return pd.concat(parts, ignore_index=True), np.tile(y, len(parts))
    return mu.fit_on_copies(X_tr, y_tr, copies, seed)


def est_ci(point, draws, nd=3):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(float(point), nd), round(float(lo), nd), round(float(hi), nd)


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    m2 = mu.get_nested_sets(features)["M2_med_history"]
    l1, y = mu.level1_frame(cohort, features)
    C, n = mu.LEVEL1_CLASSES, len(y)
    sec = mu.Sections(m2)
    S = len(sec.names)
    X = l1[m2]
    cache = np.load(config.PROCESSED_DIR / "oof_level1_lattice.npz")
    available = cache["available"]
    assert (cache["y"] == y).all() and available.shape == (2 ** S, S), "cache of step 4 does not match the data"
    P = {"standard": cache["standard_left_blank"], "with_indicator": cache["withheld_model"]}

    splits, R = mu.cv_splits(X, y)
    p_no = np.zeros((R, 2 ** S, n, 3))
    for f, (rep, tr, te) in enumerate(splits):
        model = fit_without_indicator(sec, X.iloc[tr], y[tr], seed=config.SEED + f)     # seed as in step 4
        vals = X.iloc[te][sec.columns].values
        for start in range(0, 2 ** S, CHUNK):
            ids = np.arange(start, min(start + CHUNK, 2 ** S))
            X_rep = pd.DataFrame(np.tile(vals, (len(ids), 1)), columns=sec.columns)
            hid = np.repeat(~available[ids], len(te), axis=0)
            p_no[rep][np.ix_(ids, te)] = model.predict_proba(sec.as_not_recorded(X_rep, hid)).reshape(len(ids), len(te), 3)
        if (f + 1) % 5 == 0:
            mu.log(f"repeat {rep + 1} of {R} done", t0)
    P["without_indicator"] = p_no.mean(axis=0)

    Wb = boot_weights(y, config.N_BOOT)
    correct = {m: (p.argmax(-1) == y).astype(float) for m, p in P.items()}            # combinations x people
    n_blank = sec.not_recorded(l1).sum(axis=1)
    full = 2 ** S - 1
    combos = {"nothing withheld": full}
    combos.update({mu.SECTION_LABELS[s]: full ^ (1 << j) for j, s in enumerate(sec.names)})
    for label, group in [("All lifestyle sections", mu.LIFESTYLE_SECTIONS), ("All medical sections", mu.MEDICAL_SECTIONS)]:
        combos[label] = full ^ sum(1 << sec.names.index(s) for s in group)
    combos["Everything except age and sex"] = 0

    def row_for(kind, label, cid, people):
        """Accuracy of the three models for one combination among the selected people, with paired differences."""
        w = Wb * people[:, None]
        den = w.sum(axis=0)
        r = {"comparison": kind, "withheld_or_group": label, "n": int(people.sum())}
        draws = {}
        for m in ["standard", "without_indicator", "with_indicator"]:
            c = correct[m][cid]
            draws[m] = (c @ w) / den
            r[f"accuracy_{m}"], r[f"accuracy_{m}_ci_low"], r[f"accuracy_{m}_ci_high"] = est_ci(c[people].mean(), draws[m])
            if people.all():
                r[f"macro_auc_{m}"] = round(mu.fast_ovr_auc(y, P[m][cid]), 3)
        for tag, a, b in [("with_minus_without", "with_indicator", "without_indicator"),
                          ("without_minus_standard", "without_indicator", "standard")]:
            d = correct[a][cid][people].mean() - correct[b][cid][people].mean()
            r[tag], r[f"{tag}_ci_low"], r[f"{tag}_ci_high"] = est_ci(d, draws[a] - draws[b])
        return r

    everyone = np.ones(n, dtype=bool)
    rows = [row_for("sections withheld", label, cid, everyone) for label, cid in combos.items()]
    rows += [row_for("records as collected, by sections left blank", name, full, (n_blank >= lo) & (n_blank <= hi))
             for name, lo, hi in BANDS]
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLES_DIR / "missing_indicator_ablation.csv", index=False)

    # All incomplete combinations: how often, and by how much, does the indicator help?
    acc = {m: c.mean(axis=1) for m, c in correct.items()}
    boot = {m: c @ Wb / n for m, c in correct.items()}
    k_av = available.sum(axis=1)
    rows = []
    for label, sel in [(str(k), k_av == k) for k in range(S)] + [("0 to 7 (any section unavailable)", k_av < S)]:
        r = {"sections_available": label, "n_combinations": int(sel.sum())}
        for tag, a, b in [("with_minus_without", "with_indicator", "without_indicator"),
                          ("without_minus_standard", "without_indicator", "standard")]:
            d, dd = acc[a][sel] - acc[b][sel], boot[a][sel] - boot[b][sel]
            lo, hi = np.percentile(dd, 2.5, axis=1), np.percentile(dd, 97.5, axis=1)
            r[f"mean_{tag}"], r[f"mean_{tag}_ci_low"], r[f"mean_{tag}_ci_high"] = est_ci(d.mean(), dd.mean(axis=0), 4)
            r[f"min_{tag}"], r[f"max_{tag}"] = round(float(d.min()), 3), round(float(d.max()), 3)
            r[f"{tag}_better_n"], r[f"{tag}_better_ci_n"], r[f"{tag}_worse_ci_n"] = int((d > 0).sum()), int((lo > 0).sum()), int((hi < 0).sum())
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(config.TABLES_DIR / "missing_indicator_ablation_summary.csv", index=False)

    show = ["withheld_or_group", "n", "accuracy_standard", "accuracy_without_indicator", "accuracy_with_indicator",
            "with_minus_without", "with_minus_without_ci_low", "with_minus_without_ci_high"]
    print(out[show].to_string(index=False))
    print()
    print(summary[["sections_available", "n_combinations", "mean_with_minus_without", "mean_with_minus_without_ci_low",
                   "mean_with_minus_without_ci_high", "with_minus_without_better_n", "with_minus_without_better_ci_n",
                   "with_minus_without_worse_ci_n", "mean_without_minus_standard"]].to_string(index=False))
    mu.log("04d_indicator_ablation finished", t0)
