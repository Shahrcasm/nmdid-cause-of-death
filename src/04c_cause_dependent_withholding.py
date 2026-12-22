"""Step 4c - Sensitivity analysis: sections unavailable more often in one cause of death.

Step 4 withholds sections completely at random. Real unavailability may depend on the cause, for
instance if family interviews are missing more often after some kinds of death. Here sections are
withheld from held-out people with a probability that is three times as high in one cause as in the
other two, scaled so that the same share is withheld overall (one half) as under random withholding,
which is run alongside for comparison. Two patterns:
  all    all eight sections (everything except age and sex) withheld together from the selected people
  each   each of the eight sections withheld independently with the person's probability
Handlings: the five of step 4 (the dedicated model only for 'all', where it is the age-and-sex model
for the people concerned and the standard model for everyone else) plus a withholding-trained model
whose training copies follow the same cause-dependent pattern (the best case, in which the mechanism
is known and stable). The standard and withholding-trained models are those of step 4 (same folds and
seeds); a check reproduces step 4's predictions with everything withheld.

Masks differ between repetitions, so, as for step 4's random-k curve, accuracy and macro AUC are
averaged over single repetitions and three random draws per fold (slightly below repetition-averaged
values). Accuracy intervals are paired percentile intervals from the bootstrap resamples of people
used throughout.

Run from the repository root (after 04_missing_information.py):
    .venv\\Scripts\\python.exe -W ignore -u src/04c_cause_dependent_withholding.py

Output: tables/missing_cause_dependent.csv
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import config
import model_utils as mu

RISK_RATIO = 3.0       # withholding probability in the affected cause relative to the other two
OVERALL = 0.5          # expected share withheld overall (people for 'all', sections for 'each')
N_DRAWS = 3            # random masks per fold, mechanism and pattern
PATTERNS = ["all", "each"]
PATTERN_LABELS = {"all": "all eight sections together", "each": "each section separately"}
HANDLINGS = ["not_recorded", "imputed", "multiple_imputation", "withheld_model", "matched_withheld_model", "reduced_model"]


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


def class_probabilities(target, prev):
    """Withholding probability per cause: RISK_RATIO times higher in `target` (None = at random),
    with the prevalence-weighted mean equal to OVERALL."""
    if target is None:
        return np.full(len(prev), OVERALL)
    q = OVERALL / (prev[target] * RISK_RATIO + (1 - prev[target]))
    p = np.full(len(prev), q)
    p[target] = RISK_RATIO * q
    assert p.max() <= 1.0 and np.isclose((prev * p).sum(), OVERALL)
    return p


def draw_mask(y_part, p_class, pattern, n_sections, rng):
    """True = section withheld. 'all': whole record except age and sex; 'each': section by section."""
    pp = p_class[y_part]
    if pattern == "all":
        return np.repeat((rng.random(len(y_part)) < pp)[:, None], n_sections, axis=1)
    return rng.random((len(y_part), n_sections)) < pp[:, None]


def fit_matched(sec, X_tr, y_tr, p_class, pattern, seed):
    """Withholding-trained model whose training copies follow the cause-dependent pattern:
    the records as they are plus as many withheld copies as in the default design."""
    rng = np.random.default_rng(seed)
    n_tr, k = len(X_tr), len(sec.names)
    parts = [sec.as_withheld(X_tr, np.zeros((n_tr, k), dtype=bool))]
    for _ in mu.WITHHOLD_RATES:
        parts.append(sec.as_withheld(X_tr, draw_mask(y_tr, p_class, pattern, k, rng)))
    Xa = pd.concat(parts, ignore_index=True)
    ya = np.tile(y_tr, len(mu.WITHHOLD_RATES) + 1)
    return mu.make_model("HistGB", n_train=len(Xa)).fit(Xa, ya)


def est_ci(point, draws, nd=3):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(float(point), nd), round(float(lo), nd), round(float(hi), nd)


if __name__ == "__main__":
    t0 = time.time()
    cohort, features = mu.load_data()
    nested = mu.get_nested_sets(features)
    m0, m2 = nested["M0_base"], nested["M2_med_history"]
    l1, y = mu.level1_frame(cohort, features)
    C, n = mu.LEVEL1_CLASSES, len(y)
    sec = mu.Sections(m2)
    S = len(sec.names)
    X = l1[m2]
    prev = np.bincount(y, minlength=3) / n
    mechanisms = [("at random", None)] + [(c, i) for i, c in enumerate(C)]
    pc = {m: class_probabilities(t, prev) for m, t in mechanisms}
    print(f"Level 1: {n} people; prevalence " + ", ".join(f"{c} {p:.3f}" for c, p in zip(C, prev)))
    for m, _ in mechanisms:
        print(f"  withheld more often in {m:15s}: probability by cause " + ", ".join(f"{v:.3f}" for v in pc[m]))

    splits, R = mu.cv_splits(X, y)
    keys = [(m, pat, h) for m, _ in mechanisms for pat in PATTERNS for h in HANDLINGS
            if not (h == "reduced_model" and pat == "each")]
    probs = {k: np.zeros((R, N_DRAWS, n, 3)) for k in keys}
    shares = {(m, pat): [] for m, _ in mechanisms for pat in PATTERNS}     # share withheld per cause, per draw
    p_full, p_base = np.zeros((R, n, 3)), np.zeros((R, n, 3))
    p_all_w, p_all_n = np.zeros((R, n, 3)), np.zeros((R, n, 3))

    for f, (rep, tr, te) in enumerate(splits):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        std = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr, y[tr])                 # as in step 4
        typical = sec.typical_values(X_tr)
        robust = sec.fit_withholding_model(X_tr, y[tr], seed=config.SEED + f)          # as in step 4
        imputers = sec.fit_imputers(X_tr, seed=config.SEED + 100 * f)                   # as in step 4
        base = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr])
        p_full[rep, te], p_base[rep, te] = std.predict_proba(X_te), base.predict_proba(l1.iloc[te][m0])
        everything = sec.mask(len(te), sec.names)
        p_all_w[rep, te] = robust.predict_proba(sec.as_withheld(X_te, everything))
        p_all_n[rep, te] = std.predict_proba(sec.as_not_recorded(X_te, everything))
        rng = np.random.default_rng(config.SEED + 3000 + f)
        for mi, (m, _) in enumerate(mechanisms):
            for pi, pat in enumerate(PATTERNS):
                matched = fit_matched(sec, X_tr, y[tr], pc[m], pat, seed=config.SEED + 4000 + 100 * f + 10 * mi + pi)
                for d in range(N_DRAWS):
                    mask = draw_mask(y[te], pc[m], pat, S, rng)
                    P = {"not_recorded": std.predict_proba(sec.as_not_recorded(X_te, mask)),
                         "imputed": std.predict_proba(sec.as_imputed(X_te, mask, typical)),
                         "multiple_imputation": sec.predict_multiply_imputed(std, X_te, mask, imputers),
                         "withheld_model": robust.predict_proba(sec.as_withheld(X_te, mask)),
                         "matched_withheld_model": matched.predict_proba(sec.as_withheld(X_te, mask))}
                    if pat == "all":
                        P["reduced_model"] = np.where(mask[:, :1], p_base[rep, te], p_full[rep, te])
                    for h, p in P.items():
                        probs[(m, pat, h)][rep, d, te] = p
                    per_person = mask.any(axis=1) if pat == "all" else mask.mean(axis=1)
                    shares[(m, pat)].append([float(per_person[y[te] == i].mean()) for i in range(3)] + [float(per_person.mean())])
        if (f + 1) % 5 == 0:
            mu.log(f"repeat {rep + 1} of {R} done", t0)

    # Same folds and models as step 4: its predictions with everything withheld are reproduced exactly
    # (full run only; the quick test mode uses one repetition).
    if config.N_REPEATS == 5:
        cache = np.load(config.PROCESSED_DIR / "oof_level1_lattice.npz")
        assert np.allclose(p_all_w.mean(axis=0), cache["withheld_model"][0]) and \
            np.allclose(p_all_n.mean(axis=0), cache["standard_left_blank"][0]), "step 4 predictions not reproduced"
        print("Check passed: the everything-withheld predictions of step 4 are reproduced exactly.")

    # Single-repetition estimates (mean over repetitions and draws); paired bootstrap over people.
    Wb = boot_weights(y, config.N_BOOT)
    cb = {k: (v.argmax(-1) == y).mean(axis=(0, 1)) for k, v in probs.items()}     # per person: share correct
    cb_full, cb_base = (p_full.argmax(-1) == y).mean(axis=0), (p_base.argmax(-1) == y).mean(axis=0)
    d_full, d_base = cb_full @ Wb / n, cb_base @ Wb / n
    dr = {k: v @ Wb / n for k, v in cb.items()}
    rows = []
    for (m, pat, h), v in cb.items():
        sh = np.array(shares[(m, pat)]).mean(axis=0)
        row = {"withheld_more_often_in": m, "risk_ratio": 1.0 if m == "at random" else RISK_RATIO,
               "pattern": PATTERN_LABELS[pat], "handling": h, "n": n}
        for i, c in enumerate(C):
            row[f"withholding_probability_{c}"] = round(float(pc[m][i]), 3)
        for i, c in enumerate(C):
            row[f"share_withheld_{c}"] = round(float(sh[i]), 3)
        row["share_withheld_overall"] = round(float(sh[3]), 3)
        row["accuracy"], row["accuracy_ci_low"], row["accuracy_ci_high"] = est_ci(v.mean(), dr[(m, pat, h)])
        row["macro_auc"] = round(float(np.mean([mu.fast_ovr_auc(y, probs[(m, pat, h)][r, d])
                                                for r in range(R) for d in range(N_DRAWS)])), 3)
        for i, c in enumerate(C):
            k = (y == i).astype(float)
            row[f"recall_{c}"], row[f"recall_{c}_ci_low"], row[f"recall_{c}_ci_high"] = \
                est_ci((v * k).sum() / k.sum(), ((v * k) @ Wb) / (k @ Wb))
        comps = [("vs_complete_record", cb_full, d_full), ("vs_age_sex_only", cb_base, d_base),
                 ("vs_at_random", cb[("at random", pat, h)], dr[("at random", pat, h)])]
        if h in ("withheld_model", "matched_withheld_model"):
            comps.append(("vs_standard_left_blank", cb[(m, pat, "not_recorded")], dr[(m, pat, "not_recorded")]))
            comps.append(("vs_multiple_imputation", cb[(m, pat, "multiple_imputation")], dr[(m, pat, "multiple_imputation")]))
        if h == "matched_withheld_model":
            comps.append(("vs_withholding_trained", cb[(m, pat, "withheld_model")], dr[(m, pat, "withheld_model")]))
        if pat == "all" and h != "reduced_model":
            comps.append(("vs_dedicated", cb[(m, pat, "reduced_model")], dr[(m, pat, "reduced_model")]))
        for tag, ref, ref_d in comps:
            row[f"diff_{tag}"], row[f"diff_{tag}_ci_low"], row[f"diff_{tag}_ci_high"] = \
                est_ci(v.mean() - ref.mean(), dr[(m, pat, h)] - ref_d)
        row["accuracy_complete_record"] = round(float(cb_full.mean()), 3)
        row["accuracy_age_sex_only"] = round(float(cb_base.mean()), 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLES_DIR / "missing_cause_dependent.csv", index=False)
    print(f"\nComplete records: {cb_full.mean():.3f}; age and sex only: {cb_base.mean():.3f} (single repetitions)")
    for pat in PATTERNS:
        print(f"\n--- Accuracy, {PATTERN_LABELS[pat]} ---")
        print(out[out.pattern == PATTERN_LABELS[pat]].pivot(index="withheld_more_often_in", columns="handling", values="accuracy")
              .reindex([m for m, _ in mechanisms])[[h for h in HANDLINGS if h != "reduced_model" or pat == "all"]].to_string())
    mu.log("04c_cause_dependent_withholding finished", t0)
