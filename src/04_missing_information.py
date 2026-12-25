"""Step 4 - Missing information: how much does the estimate suffer when parts
of the record are missing, and can a model be trained to cope?

  A. Records as they are. Held-out accuracy by how many of the eight record
     sections the investigator left blank, and by true cause. This is the table
     with the columns: missing fields, share of training data, ground truth,
     share of test data, test accuracy.
  B. Same people, less information. Sections are hidden at test time: one at a
     time, in groups, and k at random. Five ways of handling a hidden section:
       not_recorded         naive: it looks like a section the investigator left blank
       imputed              typical values of the training fold are filled in
       multiple_imputation  3 donors from the 10 most similar training people supply the hidden sections
       withheld_model       ONE model trained with randomly withheld sections
       reduced_model        a dedicated model refitted without the section (reference)
     The withholding-trained model is also recalibrated by temperature scaling,
     learned on a split of each training fold (accuracy is unchanged by design).
  C. Out-of-fold predictions are cached in data/processed (git-ignored) for
     06_reliability.py.
  D. Where the loss comes from. The loss of each handling against the standard
     model on complete records is split into an information loss (what the
     dedicated model also loses: the hidden information itself) and a handling
     loss (dedicated model minus the handling). For the naive handling the
     handling loss is the cost of reading "not available" as "left blank by the
     investigator". Paired bootstrap intervals throughout.
  E. Every combination of available sections (2^8 = 256), predicted by the same
     fitted withholding-trained and standard models. Dedicated models are also
     refitted for 34 incomplete combinations as an exact check. From the 256
     combinations: the Shapley value of each section (its average contribution
     over all combinations of the others) and the Shapley interaction of every
     pair of sections.

Outputs: tables/missing_natural.csv, missing_natural_patterns.csv,
         missing_withheld_scenarios.csv, missing_withheld_curve.csv, missing_recalibration.csv,
         missing_loss_decomposition.csv, missing_lattice.csv, missing_lattice_summary.csv,
         missing_section_values.csv, missing_section_interactions.csv,
         figures/missing_information_natural.png, missing_information_withheld.png,
         missing_loss_decomposition.png, missing_lattice.png
"""
import time
import warnings
from math import factorial
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
import config
import model_utils as mu

STRATEGIES = ["not_recorded", "imputed", "multiple_imputation", "withheld_model", "reduced_model"]
CURVE_STRATEGIES = ["not_recorded", "imputed", "multiple_imputation", "withheld_model"]
STRATEGY_LABELS = {"not_recorded": "Standard model, hidden = left blank",
                   "imputed": "Standard model, hidden = typical values",
                   "multiple_imputation": "Standard model, hidden = multiple imputation (similar donors)",
                   "withheld_model": "Withholding-trained model",
                   "reduced_model": "Dedicated reduced models (reference)"}
N_DRAWS = 3            # random section subsets per person, per k, per fold
BANDS = [("none", 0, 0), ("1 to 3", 1, 3), ("4 or 5", 4, 5), ("6", 6, 6), ("7 or 8", 7, 8)]
MIN_CELL = 10          # rows with fewer people are not reported
LOSS_MEANING = {"not_recorded": "misreading: an unavailable section is read as left blank by the investigator",
                "imputed": "filling in typical values",
                "multiple_imputation": "filling in values from similar people",
                "withheld_model": "one withholding-trained model instead of a dedicated model"}
SHARE_MIN_LOSS = 0.02  # share of the loss reported only when the total loss is above 2 points (lower 95% bound)
LATTICE_CHUNK = 32     # combinations of available sections predicted per call (memory)
N_EXTRA_PER_K = 3      # random extra combinations with dedicated models, per number of available sections (2 to 6)


def acc_ci(correct, n_boot):
    """Accuracy with a percentile bootstrap interval for one group of people.
    Uses the same random sequence as mu.bootstrap_compare (fresh generator with
    the study seed, one draw of people per resample), so for the whole cohort
    the interval is identical to the one in accuracy_metrics.csv."""
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(config.SEED)
    draws = np.array([correct[rng.integers(0, len(correct), size=len(correct))].mean() for _ in range(n_boot)])
    return round(float(correct.mean()), 3), round(float(np.percentile(draws, 2.5)), 3), round(float(np.percentile(draws, 97.5)), 3)


def boot_weights(y, n_boot, n_classes=3):
    """How often each person appears in each bootstrap resample (people x draws).
    The draws are those of mu.bootstrap_compare (fresh generator with the study
    seed, one draw of people per resample; a resample missing a class is skipped
    there too), so intervals computed from these weights are paired with, and
    identical to, the ones in the other tables."""
    rng = np.random.default_rng(config.SEED)
    n, cols = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < n_classes:
            continue
        cols.append(np.bincount(idx, minlength=n))
    return np.array(cols, dtype=float).T


def correct_matrix(p, y):
    """1 where the most probable cause is the true one (people on the second-to-last axis)."""
    return (p.argmax(axis=-1) == y).astype(float)


def est_ci(point, draws, nd=3):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(float(point), nd), round(float(lo), nd), round(float(hi), nd)


def shapley_weights(k):
    """Rows: sections; columns: the 2**k combinations of available sections (bit j
    set = section j available). Row j applied to the values of all combinations
    gives the Shapley value of section j: its contribution averaged over every
    combination of the other sections, with the standard Shapley weights."""
    M = np.zeros((k, 2 ** k))
    for j in range(k):
        for p in range(2 ** k):
            if p >> j & 1:
                continue
            s = bin(p).count("1")
            w = factorial(s) * factorial(k - s - 1) / factorial(k)
            M[j, p | 1 << j] += w
            M[j, p] -= w
    return M


def interaction_weights(k):
    """Shapley interaction index of every pair of sections (Grabisch and Roubens).
    Below zero: the two sections carry overlapping information, so each is worth
    less when the other is present. Above zero: each is worth more together."""
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    M = np.zeros((len(pairs), 2 ** k))
    for r, (a, b) in enumerate(pairs):
        for p in range(2 ** k):
            if p >> a & 1 or p >> b & 1:
                continue
            s = bin(p).count("1")
            w = factorial(s) * factorial(k - s - 2) / factorial(k - 1)
            M[r, p | 1 << a | 1 << b] += w
            M[r, p | 1 << a] -= w
            M[r, p | 1 << b] -= w
            M[r, p] += w
    return pairs, M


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

    scenarios = {"nothing hidden": []}
    scenarios.update({mu.SECTION_LABELS[s]: [s] for s in sec.names})
    scenarios.update({"All lifestyle sections": mu.LIFESTYLE_SECTIONS,
                      "All medical sections": mu.MEDICAL_SECTIONS,
                      "Everything except age and sex": sec.names})
    kind = {"nothing hidden": "none", "All lifestyle sections": "group", "All medical sections": "group",
            "Everything except age and sex": "group"}

    splits, R = mu.cv_splits(X, y)
    probs = {st: {sc: np.zeros((R, n, 3)) for sc in scenarios} for st in STRATEGIES}
    p_base = np.zeros((R, n, 3))
    curve = {st: np.zeros((S - 1, N_DRAWS, R, n, 3)) for st in CURVE_STRATEGIES}
    p_rob_recal = np.zeros((R, n, 3))
    temps = []
    train_share = {}            # (band, ground truth) -> share of each training fold
    blank = sec.not_recorded(l1)                 # natural state, people x sections
    n_blank = blank.sum(axis=1)

    # E. Every combination of available sections (bit j set = section j available).
    available = np.array([[(p >> j) & 1 == 1 for j in range(S)] for p in range(2 ** S)])
    n_combo, full_id = len(available), 2 ** S - 1
    combo_of = {sc: sum(1 << j for j, s in enumerate(sec.names) if s not in hidden) for sc, hidden in scenarios.items()}
    combo_name = {cid: sc for sc, cid in combo_of.items()}
    # Dedicated reference models: the named scenarios, every combination with a
    # single section available, and a few random combinations with 2 to 6.
    pick = np.random.default_rng(config.SEED + 7)
    dedicated_ids = set(combo_of.values()) | {1 << j for j in range(S)}
    for k_av in range(2, S - 1):
        cand = sorted(p for p in range(n_combo) if available[p].sum() == k_av and p not in dedicated_ids)
        dedicated_ids |= set(int(v) for v in pick.choice(cand, N_EXTRA_PER_K, replace=False))
    dedicated_ids = sorted(dedicated_ids)
    lattice_p = {"withheld_model": np.zeros((R, n_combo, n, 3)), "not_recorded": np.zeros((R, n_combo, n, 3))}
    dedicated_p = {cid: np.zeros((R, n, 3)) for cid in dedicated_ids}

    for f, (rep, tr, te) in enumerate(splits):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        std = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr, y[tr])
        typical = sec.typical_values(X_tr)
        robust = sec.fit_withholding_model(X_tr, y[tr], seed=config.SEED + f)
        imputers = sec.fit_imputers(X_tr, seed=config.SEED + 100 * f)
        # Temperature for the withholding-trained model, learned inside the training fold only.
        in_tr, in_cal = next(StratifiedKFold(5, shuffle=True, random_state=config.SEED + f).split(X_tr, y[tr]))
        inner = sec.fit_withholding_model(X_tr.iloc[in_tr], y[tr][in_tr], seed=config.SEED + 500 + f)
        T_f = mu.fit_temperature(inner.predict_proba(sec.as_withheld(X_tr.iloc[in_cal], sec.mask(len(in_cal), []))), y[tr][in_cal])
        temps.append({"repeat": rep + 1, "fold": f % 5 + 1, "temperature": round(T_f, 3),
                      "boosting_iterations_standard": std.n_iter_, "boosting_iterations_withheld": robust.n_iter_})
        p_rob_recal[rep, te] = mu.apply_temperature(robust.predict_proba(sec.as_withheld(X_te, sec.mask(len(te), []))), T_f)
        base = mu.make_model("HistGB", n_train=len(tr)).fit(l1.iloc[tr][m0], y[tr])
        p_base[rep, te] = base.predict_proba(l1.iloc[te][m0])
        for sc, hidden in scenarios.items():
            mask = sec.mask(len(te), hidden)
            probs["not_recorded"][sc][rep, te] = std.predict_proba(sec.as_not_recorded(X_te, mask))
            probs["imputed"][sc][rep, te] = std.predict_proba(sec.as_imputed(X_te, mask, typical))
            probs["multiple_imputation"][sc][rep, te] = sec.predict_multiply_imputed(std, X_te, mask, imputers)
            probs["withheld_model"][sc][rep, te] = robust.predict_proba(sec.as_withheld(X_te, mask))
            if not hidden:
                probs["reduced_model"][sc][rep, te] = probs["not_recorded"][sc][rep, te]
            elif len(hidden) == S:
                probs["reduced_model"][sc][rep, te] = p_base[rep, te]
            else:
                drop = set(c for s in hidden for c in sec.section_columns(s))
                keep = [c for c in m2 if c not in drop]
                red = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr[keep], y[tr])
                probs["reduced_model"][sc][rep, te] = red.predict_proba(X_te[keep])
        # E. All 256 combinations from the same fitted models (prediction only).
        X_te_vals = X_te[sec.columns].values
        for start in range(0, n_combo, LATTICE_CHUNK):
            ids = np.arange(start, min(start + LATTICE_CHUNK, n_combo))
            X_rep = pd.DataFrame(np.tile(X_te_vals, (len(ids), 1)), columns=sec.columns)
            hid = np.repeat(~available[ids], len(te), axis=0)
            shape = (len(ids), len(te), 3)
            lattice_p["withheld_model"][rep][np.ix_(ids, te)] = robust.predict_proba(sec.as_withheld(X_rep, hid)).reshape(shape)
            lattice_p["not_recorded"][rep][np.ix_(ids, te)] = std.predict_proba(sec.as_not_recorded(X_rep, hid)).reshape(shape)
        for cid in dedicated_ids:
            if cid in combo_name:
                dedicated_p[cid][rep, te] = probs["reduced_model"][combo_name[cid]][rep, te]
                continue
            drop = set(c for j, s in enumerate(sec.names) if not available[cid, j] for c in sec.section_columns(s))
            keep = [c for c in m2 if c not in drop]
            red = mu.make_model("HistGB", n_train=len(tr)).fit(X_tr[keep], y[tr])
            dedicated_p[cid][rep, te] = red.predict_proba(X_te[keep])
        rng = np.random.default_rng(config.SEED + 1000 + f)
        for k in range(1, S):
            for d in range(N_DRAWS):
                mask = sec.random_mask(len(te), k, rng)
                curve["not_recorded"][k - 1, d, rep, te] = std.predict_proba(sec.as_not_recorded(X_te, mask))
                curve["imputed"][k - 1, d, rep, te] = std.predict_proba(sec.as_imputed(X_te, mask, typical))
                curve["multiple_imputation"][k - 1, d, rep, te] = sec.predict_multiply_imputed(std, X_te, mask, imputers)
                curve["withheld_model"][k - 1, d, rep, te] = robust.predict_proba(sec.as_withheld(X_te, mask))
        for name, lo, hi in BANDS + [("any (all people)", 0, S)]:
            in_band_tr = (n_blank[tr] >= lo) & (n_blank[tr] <= hi)
            train_share.setdefault((name, "all causes"), []).append(float(in_band_tr.mean()))
            for i, c in enumerate(C):
                train_share.setdefault((name, c), []).append(float((in_band_tr & (y[tr] == i)).mean()))
        if (f + 1) % 5 == 0:
            mu.log(f"repeat {rep + 1} of {R} done", t0)

    P = {st: {sc: probs[st][sc].mean(axis=0) for sc in scenarios} for st in STRATEGIES}
    P0 = p_base.mean(axis=0)
    p_std, p_rob = P["not_recorded"]["nothing hidden"], P["withheld_model"]["nothing hidden"]
    print(f"Check: standard model on records as they are: macro AUC {mu.fast_ovr_auc(y, p_std):.3f}, accuracy {mu.accuracy(y, p_std):.3f} "
          f"(must equal HistGB M2 in accuracy_metrics.csv)")

    # ---------- A. Records as they are ----------
    correct = {"age_sex_only": P0.argmax(1) == y, "standard_model": p_std.argmax(1) == y, "withheld_model": p_rob.argmax(1) == y}
    rows = []
    for name, lo, hi in BANDS + [("any (all people)", 0, S)]:
        in_band = (n_blank >= lo) & (n_blank <= hi)
        for truth in ["all causes"] + C:
            idx = np.flatnonzero(in_band & ((y == C.index(truth)) if truth in C else True))
            if len(idx) < MIN_CELL:
                continue
            # shares of ALL people in this row (band and ground truth): in the training folds
            # (mean over the CV folds) and in the test data (each person is tested once per repeat)
            row = {"sections_not_recorded": name, "ground_truth": truth, "n": len(idx),
                   "train_data_pct": round(100 * float(np.mean(train_share[(name, truth)])), 1),
                   "test_data_pct": round(100 * len(idx) / n, 1)}
            for model, ok in correct.items():
                row[f"test_accuracy_{model}"], row[f"{model}_ci_low"], row[f"{model}_ci_high"] = acc_ci(ok[idx], config.N_BOOT)
            rows.append(row)
    natural = pd.DataFrame(rows)
    natural.to_csv(config.TABLES_DIR / "missing_natural.csv", index=False)
    print("\n--- A. Records as they are: accuracy by number of sections not recorded ---")
    print(natural[["sections_not_recorded", "ground_truth", "n", "train_data_pct", "test_data_pct", "test_accuracy_age_sex_only",
                   "test_accuracy_standard_model", "test_accuracy_withheld_model"]].to_string(index=False))

    codes = pd.Series(["".join("1" if b else "0" for b in r) for r in blank])
    rows = []
    for code, cnt in codes.value_counts().items():
        if cnt < 30:
            continue
        idx = np.flatnonzero((codes == code).values)
        missing = [mu.SECTION_LABELS[s] for s, b in zip(sec.names, code) if b == "1"]
        mix = np.bincount(y[idx], minlength=3)
        rows.append({"sections_not_recorded": "; ".join(missing) if missing else "none", "n_sections_not_recorded": len(missing),
                     "n": int(cnt), "data_pct": round(100 * cnt / n, 1),
                     "ground_truth_pct_cardiac_drug_injury": " / ".join(str(int(round(100 * v / cnt))) for v in mix),
                     "test_accuracy_age_sex_only": round(float(correct["age_sex_only"][idx].mean()), 3),
                     "test_accuracy_standard_model": round(float(correct["standard_model"][idx].mean()), 3),
                     "test_accuracy_withheld_model": round(float(correct["withheld_model"][idx].mean()), 3)})
    patterns = pd.DataFrame(rows)
    patterns.to_csv(config.TABLES_DIR / "missing_natural_patterns.csv", index=False)
    print("\n--- Most common exact patterns (30 or more people) ---")
    print(patterns.to_string(index=False))

    # ---------- B. Sections hidden at test time ----------
    sets = {f"{sc} | {st}": P[st][sc] for sc in scenarios for st in STRATEGIES}
    pairs = [(f"{sc} | {st} | vs_full", f"{sc} | {st}", f"nothing hidden | {st}") for sc in scenarios for st in STRATEGIES]
    pairs += [(f"{sc} | withheld_model | vs_not_recorded", f"{sc} | withheld_model", f"{sc} | not_recorded") for sc in scenarios]
    pairs += [(f"{sc} | withheld_model | vs_reduced", f"{sc} | withheld_model", f"{sc} | reduced_model") for sc in scenarios]
    pairs += [(f"{sc} | withheld_model | vs_mi", f"{sc} | withheld_model", f"{sc} | multiple_imputation") for sc in scenarios]
    # D. Loss decomposition (adds comparisons only; the resamples are unchanged).
    full_key = "nothing hidden | not_recorded"          # standard model, complete records
    for sc in scenarios:
        if sc == "nothing hidden":
            continue
        pairs.append((f"{sc} | information_loss", full_key, f"{sc} | reduced_model"))
        for st in CURVE_STRATEGIES:
            pairs.append((f"{sc} | {st} | total_loss", full_key, f"{sc} | {st}"))
            pairs.append((f"{sc} | {st} | handling_loss", f"{sc} | reduced_model", f"{sc} | {st}"))
    mrows, grows = mu.bootstrap_compare(y, sets, pairs=pairs)
    gains = {g["comparison"]: g for g in grows}
    rows = []
    for r in mrows:
        sc, st = r["feature_set"].split(" | ")
        p = P[st][sc]
        pred = p.argmax(1)
        agree = np.mean([(probs[st][sc][k].argmax(1) == probs[st]["nothing hidden"][k].argmax(1)).mean() for k in range(R)])
        g = gains[f"{sc} | {st} | vs_full"]
        row = {"hidden_at_test_time": sc, "scenario_type": kind.get(sc, "single section"), "handling": st, "n": n,
               "accuracy": r["accuracy"], "accuracy_ci_low": r["accuracy_ci_low"], "accuracy_ci_high": r["accuracy_ci_high"],
               "accuracy_change_vs_full_record": g["accuracy_gain"], "acc_change_ci_low": g["accuracy_ci_low"], "acc_change_ci_high": g["accuracy_ci_high"],
               "macro_auc": r["macro_auc"], "macro_auc_ci_low": r["macro_auc_ci_low"], "macro_auc_ci_high": r["macro_auc_ci_high"],
               "auc_change_vs_full_record": g["macro_auc_gain"], "auc_change_ci_low": g["macro_auc_ci_low"], "auc_change_ci_high": g["macro_auc_ci_high"],
               "same_answer_as_full_record_pct": round(100 * float(agree), 1),
               "mean_probability_of_true_cause": round(float(p[np.arange(n), y].mean()), 3)}
        for i, c in enumerate(C):
            row[f"accuracy_true_{c}"], row[f"accuracy_true_{c}_ci_low"], row[f"accuracy_true_{c}_ci_high"] =                 acc_ci(pred[y == i] == i, config.N_BOOT)
        if st == "withheld_model":
            for other, tag in [("vs_not_recorded", "vs_standard_left_blank"), ("vs_reduced", "vs_reduced_model"),
                               ("vs_mi", "vs_multiple_imputation")]:
                h = gains[f"{sc} | withheld_model | {other}"]
                row[f"acc_diff_{tag}"], row[f"acc_diff_{tag}_ci_low"], row[f"acc_diff_{tag}_ci_high"] = h["accuracy_gain"], h["accuracy_ci_low"], h["accuracy_ci_high"]
                row[f"auc_diff_{tag}"], row[f"auc_diff_{tag}_ci_low"], row[f"auc_diff_{tag}_ci_high"] = h["macro_auc_gain"], h["macro_auc_ci_low"], h["macro_auc_ci_high"]
        rows.append(row)
    scen = pd.DataFrame(rows)
    scen.to_csv(config.TABLES_DIR / "missing_withheld_scenarios.csv", index=False)
    print("\n--- B. Sections hidden at test time ---")
    print(scen[["hidden_at_test_time", "handling", "accuracy", "accuracy_change_vs_full_record", "macro_auc",
                "same_answer_as_full_record_pct"] + [f"accuracy_true_{c}" for c in C]].to_string(index=False))

    # Curve: every point is the mean over single CV repeats (and random draws), never
    # over repeat-averaged probabilities, so that all points are computed the same way.
    def per_repeat(prob_list):
        accs = [mu.accuracy(y, p) for p in prob_list]
        aucs = [mu.fast_ovr_auc(y, p) for p in prob_list]
        sd = (lambda v: round(float(np.std(v, ddof=1)), 4)) if len(prob_list) > 1 else (lambda v: 0.0)
        return round(float(np.mean(accs)), 3), sd(accs), round(float(np.mean(aucs)), 3), sd(aucs)

    base_acc, _, base_auc, _ = per_repeat([p_base[r] for r in range(R)])
    rows = []
    for st in CURVE_STRATEGIES:
        for k in range(S + 1):
            if k == 0:
                plist = [probs[st]["nothing hidden"][r] for r in range(R)]
            elif k == S:
                plist = [probs[st]["Everything except age and sex"][r] for r in range(R)]
            else:
                plist = [curve[st][k - 1, d, r] for d in range(N_DRAWS) for r in range(R)]
            a, a_sd, u, u_sd = per_repeat(plist)
            rows.append({"handling": st, "sections_hidden": k, "accuracy": a, "accuracy_sd": a_sd,
                         "macro_auc": u, "macro_auc_sd": u_sd})
    curve_df = pd.DataFrame(rows)
    curve_df["age_sex_only_accuracy"], curve_df["age_sex_only_macro_auc"] = round(base_acc, 3), round(base_auc, 3)
    curve_df.to_csv(config.TABLES_DIR / "missing_withheld_curve.csv", index=False)
    print("\n--- k random sections hidden (accuracy) ---")
    print(curve_df.pivot(index="sections_hidden", columns="handling", values="accuracy").to_string())

    # ---------- D. Where the loss comes from ----------
    # Loss of a handling against the standard model on complete records =
    # information loss (dedicated model refitted without the hidden sections)
    # + handling loss (dedicated model minus the handling).
    Wb = boot_weights(y, config.N_BOOT)
    c_full, c_base = correct_matrix(p_std, y), correct_matrix(P0, y)
    d_full, d_base = c_full @ Wb / n, c_base @ Wb / n
    ev = "Everything except age and sex"
    c_chk = correct_matrix(P["not_recorded"][ev], y)
    g_chk = gains[f"{ev} | not_recorded | total_loss"]
    assert np.allclose(est_ci(c_full.mean() - c_chk.mean(), d_full - c_chk @ Wb / n),
                       (g_chk["accuracy_gain"], g_chk["accuracy_ci_low"], g_chk["accuracy_ci_high"]), atol=1.01e-3), \
        "bootstrap weights do not reproduce the paired resamples"
    rows = []
    for sc in scenarios:
        if sc == "nothing hidden":
            continue
        info = gains[f"{sc} | information_loss"]
        c_ded = correct_matrix(P["reduced_model"][sc], y)
        for st in CURVE_STRATEGIES:
            tot, hl = gains[f"{sc} | {st} | total_loss"], gains[f"{sc} | {st} | handling_loss"]
            c_h = correct_matrix(P[st][sc], y)
            row = {"hidden_at_test_time": sc, "scenario_type": kind.get(sc, "single section"), "handling": st,
                   "handling_loss_meaning": LOSS_MEANING[st], "n": n,
                   "accuracy_full_record": round(float(c_full.mean()), 3),
                   "accuracy_dedicated_model": round(float(c_ded.mean()), 3),
                   "accuracy_with_handling": round(float(c_h.mean()), 3)}
            for tag, g in [("total_loss", tot), ("information_loss", info), ("handling_loss", hl)]:
                row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = g["accuracy_gain"], g["accuracy_ci_low"], g["accuracy_ci_high"]
            share = lo = hi = np.nan
            if tot["accuracy_ci_low"] >= SHARE_MIN_LOSS:
                dr = np.stack([c_full, c_ded, c_h]) @ Wb / n
                share = 100 * (c_ded.mean() - c_h.mean()) / (c_full.mean() - c_h.mean())
                lo, hi = np.percentile(100 * (dr[1] - dr[2]) / (dr[0] - dr[2]), [2.5, 97.5])
            row["handling_share_of_loss_pct"], row["handling_share_ci_low"], row["handling_share_ci_high"] = \
                (round(float(v), 1) for v in (share, lo, hi))
            for tag, g in [("total_auc_loss", tot), ("information_auc_loss", info), ("handling_auc_loss", hl)]:
                row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = g["macro_auc_gain"], g["macro_auc_ci_low"], g["macro_auc_ci_high"]
            rows.append(row)
    decomp = pd.DataFrame(rows)
    decomp.to_csv(config.TABLES_DIR / "missing_loss_decomposition.csv", index=False)
    print("\n--- D. Where the loss comes from (accuracy, standard model on complete records = reference) ---")
    print(decomp[["hidden_at_test_time", "handling", "total_loss", "information_loss", "handling_loss",
                  "handling_share_of_loss_pct"]].to_string(index=False))

    # ---------- E. Every combination of available sections ----------
    LW, LN = lattice_p["withheld_model"].mean(axis=0), lattice_p["not_recorded"].mean(axis=0)
    LD = {cid: v.mean(axis=0) for cid, v in dedicated_p.items()}
    for sc, cid in combo_of.items():          # the combinations reproduce every named scenario exactly
        assert np.allclose(LW[cid], P["withheld_model"][sc]) and np.allclose(LN[cid], P["not_recorded"][sc]) \
            and np.allclose(LD[cid], P["reduced_model"][sc]), f"combination {cid} does not reproduce {sc}"
    cW, cN = correct_matrix(LW, y), correct_matrix(LN, y)          # combinations x people
    dW, dN = cW @ Wb / n, cN @ Wb / n                              # combinations x resamples
    cD = {cid: correct_matrix(LD[cid], y) for cid in dedicated_ids}
    dD = {cid: cD[cid] @ Wb / n for cid in dedicated_ids}
    llW = -np.log(np.clip(LW[:, np.arange(n), y], 1e-12, 1.0))     # log-loss per combination and person
    llN = -np.log(np.clip(LN[:, np.arange(n), y], 1e-12, 1.0))

    def sections_text(bits):
        return "; ".join(mu.SECTION_LABELS[s] for s, b in zip(sec.names, bits) if b) or "none"

    rows = []
    for cid in range(n_combo):
        row = {"combination_id": cid, "n_sections_available": int(available[cid].sum()),
               "sections_available": sections_text(available[cid]), "sections_hidden": sections_text(~available[cid]),
               "named_scenario": combo_name.get(cid, ""), "n": n}
        for tag, c, d, L, ll in [("withheld_model", cW[cid], dW[cid], LW[cid], llW[cid]),
                                 ("standard_left_blank", cN[cid], dN[cid], LN[cid], llN[cid])]:
            row[f"accuracy_{tag}"], row[f"accuracy_{tag}_ci_low"], row[f"accuracy_{tag}_ci_high"] = est_ci(c.mean(), d)
            row[f"macro_auc_{tag}"] = round(mu.fast_ovr_auc(y, L), 3)
            row[f"log_loss_{tag}"] = round(float(ll.mean()), 3)
        for tag, a, b, da, db in [("withheld_minus_standard", cW[cid], cN[cid], dW[cid], dN[cid]),
                                  ("standard_minus_age_sex", cN[cid], c_base, dN[cid], d_base),
                                  ("withheld_minus_age_sex", cW[cid], c_base, dW[cid], d_base)]:
            row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = est_ci(a.mean() - b.mean(), da - db)
        row["dedicated_model_fitted"] = cid in LD
        if cid in LD:
            row["accuracy_dedicated"], row["accuracy_dedicated_ci_low"], row["accuracy_dedicated_ci_high"] = est_ci(cD[cid].mean(), dD[cid])
            row["macro_auc_dedicated"] = round(mu.fast_ovr_auc(y, LD[cid]), 3)
            for tag, a, b, da, db in [("information_loss", c_full, cD[cid], d_full, dD[cid]),
                                      ("misreading_loss", cD[cid], cN[cid], dD[cid], dN[cid]),
                                      ("withheld_minus_dedicated", cW[cid], cD[cid], dW[cid], dD[cid])]:
                row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = est_ci(a.mean() - b.mean(), da - db)
        rows.append(row)
    lattice = pd.DataFrame(rows)
    lattice.to_csv(config.TABLES_DIR / "missing_lattice.csv", index=False)

    rows = []
    for label, m in [(str(k), lattice["n_sections_available"] == k) for k in range(S + 1)] + \
                    [("0 to 7 (any section unavailable)", lattice["n_sections_available"] < S)]:
        d = lattice[m]
        dd = d[d["dedicated_model_fitted"] & (d["n_sections_available"] < S)]
        row = {"sections_available": label, "n_combinations": len(d),
               "full_record_accuracy": round(float(c_full.mean()), 3), "age_sex_only_accuracy": round(float(c_base.mean()), 3)}
        for tag in ["withheld_model", "standard_left_blank"]:
            v = d[f"accuracy_{tag}"]
            row[f"{tag}_accuracy_min"], row[f"{tag}_accuracy_median"], row[f"{tag}_accuracy_max"] = v.min(), round(float(v.median()), 3), v.max()
        row.update({"mean_withheld_minus_standard": round(float(d["withheld_minus_standard"].mean()), 3),
                    "withheld_better_n": int((d["withheld_minus_standard"] > 0).sum()),
                    "withheld_better_ci_n": int((d["withheld_minus_standard_ci_low"] > 0).sum()),
                    "standard_better_ci_n": int((d["withheld_minus_standard_ci_high"] < 0).sum()),
                    "standard_below_age_sex_n": int((d["standard_minus_age_sex"] < 0).sum()),
                    "standard_below_age_sex_ci_n": int((d["standard_minus_age_sex_ci_high"] < 0).sum()),
                    "withheld_below_age_sex_n": int((d["withheld_minus_age_sex"] < 0).sum()),
                    "withheld_below_age_sex_ci_n": int((d["withheld_minus_age_sex_ci_high"] < 0).sum()),
                    "n_with_dedicated_model": len(dd)})
        if len(dd):
            row.update({"mean_withheld_minus_dedicated": round(float(dd["withheld_minus_dedicated"].mean()), 3),
                        "min_withheld_minus_dedicated": dd["withheld_minus_dedicated"].min(),
                        "max_withheld_minus_dedicated": dd["withheld_minus_dedicated"].max(),
                        "dedicated_inside_ci_n": int(((dd["withheld_minus_dedicated_ci_low"] <= 0) & (dd["withheld_minus_dedicated_ci_high"] >= 0)).sum()),
                        "withheld_worse_ci_n": int((dd["withheld_minus_dedicated_ci_high"] < 0).sum()),
                        "mean_information_loss": round(float(dd["information_loss"].mean()), 3),
                        "mean_misreading_loss": round(float(dd["misreading_loss"].mean()), 3),
                        "misreading_above_zero_ci_n": int((dd["misreading_loss_ci_low"] > 0).sum())})
        rows.append(row)
    lat_sum = pd.DataFrame(rows)
    lat_sum.to_csv(config.TABLES_DIR / "missing_lattice_summary.csv", index=False)
    print("\n--- E. All 256 combinations of available sections, by number available ---")
    print(lat_sum.to_string(index=False))
    inc = lattice[(lattice["n_sections_available"] < S) & lattice["dedicated_model_fitted"]]
    print(f"Withholding-trained versus dedicated models on {len(inc)} incomplete combinations: correlation of accuracy "
          f"{np.corrcoef(inc['accuracy_withheld_model'], inc['accuracy_dedicated'])[0, 1]:.3f}")

    # Value of each section: Shapley values over the 256 combinations (withholding-trained model).
    M_sh = shapley_weights(S)
    pair_idx, M_int = interaction_weights(S)
    v_acc, v_acc_d = cW.mean(axis=1), dW
    v_ll, v_ll_d = -llW.mean(axis=1), -(llW @ Wb) / n                # value = minus the log-loss
    phi, phi_d, phi_ll, phi_ll_d = M_sh @ v_acc, M_sh @ v_acc_d, M_sh @ v_ll, M_sh @ v_ll_d
    assert np.isclose(phi.sum(), v_acc[full_id] - v_acc[0]), "Shapley values must add up to the full-record gain"
    rows = []
    for j, s in enumerate(sec.names):
        alone, loo = 1 << j, full_id ^ (1 << j)
        row = {"section": mu.SECTION_LABELS[s]}
        for tag, pt, dr in [("shapley_accuracy", phi[j], phi_d[j]),
                            ("alone_accuracy", v_acc[alone] - v_acc[0], v_acc_d[alone] - v_acc_d[0]),
                            ("leave_one_out_accuracy", v_acc[full_id] - v_acc[loo], v_acc_d[full_id] - v_acc_d[loo]),
                            ("dedicated_alone_accuracy", cD[alone].mean() - cD[0].mean(), dD[alone] - dD[0]),
                            ("dedicated_leave_one_out_accuracy", c_full.mean() - cD[loo].mean(), d_full - dD[loo]),
                            ("shapley_log_loss_reduction", phi_ll[j], phi_ll_d[j])]:
            row[tag], row[f"{tag}_ci_low"], row[f"{tag}_ci_high"] = est_ci(pt, dr, 4)
        rows.append(row)
    values = pd.DataFrame(rows)
    values.insert(1, "shapley_rank", values["shapley_accuracy"].rank(ascending=False, method="min").astype(int))
    values.insert(2, "leave_one_out_rank", values["leave_one_out_accuracy"].rank(ascending=False, method="min").astype(int))
    total = {"section": "All eight sections (total)"}
    for tag, pt, dr in [("shapley_accuracy", v_acc[full_id] - v_acc[0], v_acc_d[full_id] - v_acc_d[0]),
                        ("shapley_log_loss_reduction", v_ll[full_id] - v_ll[0], v_ll_d[full_id] - v_ll_d[0])]:
        total[tag], total[f"{tag}_ci_low"], total[f"{tag}_ci_high"] = est_ci(pt, dr, 4)
    values = pd.concat([values, pd.DataFrame([total])], ignore_index=True)
    values.to_csv(config.TABLES_DIR / "missing_section_values.csv", index=False)
    print("\n--- Value of each section (Shapley over all combinations; accuracy) ---")
    print(values[["section", "shapley_rank", "shapley_accuracy", "shapley_accuracy_ci_low", "shapley_accuracy_ci_high",
                  "alone_accuracy", "leave_one_out_accuracy", "shapley_log_loss_reduction"]].to_string(index=False))

    I_acc, I_acc_d, I_ll, I_ll_d = M_int @ v_acc, M_int @ v_acc_d, M_int @ v_ll, M_int @ v_ll_d
    rows = []
    for r_, (a, b) in enumerate(pair_idx):
        row = {"section_a": mu.SECTION_LABELS[sec.names[a]], "section_b": mu.SECTION_LABELS[sec.names[b]]}
        row["interaction_accuracy"], lo, hi = est_ci(I_acc[r_], I_acc_d[r_], 4)
        row["interaction_accuracy_ci_low"], row["interaction_accuracy_ci_high"] = lo, hi
        row["interaction_log_loss"], row["interaction_log_loss_ci_low"], row["interaction_log_loss_ci_high"] = est_ci(I_ll[r_], I_ll_d[r_], 4)
        row["reading"] = "overlapping information" if hi < 0 else ("complementary" if lo > 0 else "no clear interaction")
        rows.append(row)
    inter = pd.DataFrame(rows)
    inter.to_csv(config.TABLES_DIR / "missing_section_interactions.csv", index=False)
    print("\n--- Pairwise interaction of sections (accuracy) ---")
    print(inter.sort_values("interaction_accuracy")[["section_a", "section_b", "interaction_accuracy",
                                                     "interaction_accuracy_ci_low", "interaction_accuracy_ci_high", "reading"]].to_string(index=False))

    # ---------- C. Cache for 06_reliability.py (person-level, git-ignored) ----------
    cache = pd.DataFrame({config.KEY: l1[config.KEY], "y": y, "n_sections_not_recorded": n_blank})
    for tag, p in [("age_sex", P0), ("standard", p_std), ("withheld", p_rob), ("withheld_recal", p_rob_recal.mean(axis=0))]:
        for i, c in enumerate(C):
            cache[f"p_{tag}_{c}"] = p[:, i]
    cache.to_csv(config.PROCESSED_DIR / "oof_level1.csv", index=False)
    np.savez_compressed(config.PROCESSED_DIR / "oof_level1_lattice.npz", y=y, available=available,
                        withheld_model=LW, standard_left_blank=LN, dedicated_ids=np.array(dedicated_ids),
                        dedicated=np.stack([LD[cid] for cid in dedicated_ids]))
    tdf = pd.DataFrame(temps)
    tdf.to_csv(config.TABLES_DIR / "missing_recalibration.csv", index=False)
    print(f"Temperature of the withholding-trained model: mean {tdf['temperature'].mean():.2f} "
          f"(range {tdf['temperature'].min():.2f} to {tdf['temperature'].max():.2f}; above 1 = probabilities softened)")
    for tag in ("standard", "withheld"):
        it = tdf[f"boosting_iterations_{tag}"]
        print(f"Boosting iterations before early stopping, {tag} model: median {it.median():.0f} (range {it.min()} to {it.max()}; limit 50)")

    # ---------- Figures ----------
    colors = {"not_recorded": "#c0392b", "imputed": "#e67e22", "multiple_imputation": "#8e44ad",
              "withheld_model": "#1f77b4", "reduced_model": "#7f8c8d"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    d = natural[natural["sections_not_recorded"] != "any (all people)"]
    order = [b[0] for b in BANDS]
    for truth, style in [("all causes", dict(color="black", linewidth=2.2, marker="o"))] + [
            (c, dict(linewidth=1.2, marker="s", alpha=0.8)) for c in C]:
        sub = d[d["ground_truth"] == truth].set_index("sections_not_recorded").reindex(order)
        axes[0].plot(range(len(order)), sub["test_accuracy_standard_model"], label=mu.CLASS_LABELS.get(truth, "All causes"), **style)
    sub = d[d["ground_truth"] == "all causes"].set_index("sections_not_recorded").reindex(order)
    axes[0].plot(range(len(order)), sub["test_accuracy_age_sex_only"], color="grey", linestyle="--", label="All causes, age + sex only")
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels([f"{b}\n(n={int(sub.loc[b, 'n'])})" for b in order])
    axes[0].set_xlabel("Sections the investigator left blank (of 8)"); axes[0].set_ylabel("Held-out accuracy")
    axes[0].set_title("Records as they are", fontsize=10); axes[0].legend(fontsize=8); axes[0].grid(linestyle="--", alpha=0.5)
    single = scen[(scen["scenario_type"] == "single section") & scen["handling"].isin(["withheld_model", "reduced_model"])]
    names = [mu.SECTION_LABELS[s] for s in sec.names]
    ypos = np.arange(len(names))
    for k, st in enumerate(["withheld_model", "reduced_model"]):
        sub = single[single["handling"] == st].set_index("hidden_at_test_time").loc[names]
        val = sub["accuracy_change_vs_full_record"]
        err = [val - sub["acc_change_ci_low"], sub["acc_change_ci_high"] - val]
        axes[1].barh(ypos + (k - 0.5) * 0.38, val, 0.38, xerr=err, capsize=2, color=colors[st], label=STRATEGY_LABELS[st])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(ypos); axes[1].set_yticklabels(names); axes[1].invert_yaxis()
    axes[1].set_xlabel("Change in accuracy when the section is hidden (95% interval)")
    axes[1].set_title("One section hidden from the same people", fontsize=10); axes[1].legend(fontsize=8); axes[1].grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "missing_information_natural.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, base, title in [(axes[0], "accuracy", base_acc, "Accuracy"), (axes[1], "macro_auc", base_auc, "Macro AUC")]:
        for st in CURVE_STRATEGIES:
            sub = curve_df[curve_df["handling"] == st]
            ax.errorbar(sub["sections_hidden"], sub[metric], yerr=sub[metric + "_sd"], marker="o", capsize=2,
                        color=colors[st], label=STRATEGY_LABELS[st])
        ax.axhline(base, color="grey", linestyle="--", linewidth=1, label="Model that only ever saw age + sex")
        ax.set_xlabel("Number of sections hidden at random (of 8)"); ax.set_title(title, fontsize=10)
        ax.grid(linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)
    fig.suptitle("Same people, less information: what happens as sections of the record are hidden", fontsize=11)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "missing_information_withheld.png", dpi=150)
    plt.close(fig)

    # Where the loss comes from: three bars per scenario (grey = information lost).
    nr = decomp[decomp["handling"] == "not_recorded"].set_index("hidden_at_test_time")
    wm = decomp[decomp["handling"] == "withheld_model"].set_index("hidden_at_test_time")
    singles = nr.loc[[mu.SECTION_LABELS[s] for s in sec.names]].sort_values("total_loss", ascending=False).index.tolist()
    order = ["Everything except age and sex", "All lifestyle sections", "All medical sections"] + singles
    short_name = {"Everything except age and sex": "Every section", "All lifestyle sections": "All six lifestyle sections",
                  "All medical sections": "Both medical sections"}
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ypos, hgt = np.arange(len(order)), 0.26
    for col, src, color, lab, off, hatch in [
            ("information_loss", nr, colors["reduced_model"], "Dedicated model refitted without the sections (information lost)", -hgt, "//"),
            ("total_loss", nr, colors["not_recorded"], STRATEGY_LABELS["not_recorded"], 0.0, None),
            ("total_loss", wm, colors["withheld_model"], STRATEGY_LABELS["withheld_model"], hgt, None)]:
        val = 100 * src.loc[order, col]
        err = [val - 100 * src.loc[order, f"{col}_ci_low"], 100 * src.loc[order, f"{col}_ci_high"] - val]
        ax.barh(ypos + off, val, hgt, xerr=err, capsize=2, color=color, edgecolor="white", linewidth=0.8, hatch=hatch,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333"}, label=lab)
    for i, sc in enumerate(order):
        share = nr.loc[sc, "handling_share_of_loss_pct"]
        if np.isfinite(share) and nr.loc[sc, "handling_loss_ci_low"] > 0:   # label only a clearly positive misreading loss
            ax.text(100 * nr.loc[sc, "total_loss_ci_high"] + 0.4, i, f"misreading: {share:.0f}% of the loss",
                    va="center", fontsize=7.5, color="#333333")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(right=100 * nr["total_loss_ci_high"].max() + 11)
    ax.set_yticks(ypos); ax.set_yticklabels([short_name.get(s, s) for s in order]); ax.invert_yaxis()
    ax.set_xlabel("Accuracy lost against the complete record (percentage points, 95% interval)")
    ax.set_title("Where the loss comes from: information that is gone versus blanks that are misread", fontsize=10)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "missing_loss_decomposition.png", dpi=150)
    plt.close(fig)

    # All 256 combinations, the value of each section, and pairwise interactions.
    from matplotlib.colors import LinearSegmentedColormap
    fig = plt.figure(figsize=(16.5, 5.4))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
    ax0, ax1, ax2 = (fig.add_subplot(grid[i]) for i in range(3))
    jit = np.random.default_rng(config.SEED).uniform(-0.09, 0.09, n_combo)
    k_av = lattice["n_sections_available"].values
    for col, color, marker, off in [("accuracy_standard_left_blank", colors["not_recorded"], "o", -0.17),
                                    ("accuracy_withheld_model", colors["withheld_model"], "s", 0.17)]:
        lab = STRATEGY_LABELS["not_recorded" if "standard" in col else "withheld_model"]
        ax0.scatter(k_av + off + jit, 100 * lattice[col], s=14, marker=marker, color=color, alpha=0.75,
                    edgecolors="white", linewidths=0.4, label=lab)
    dd = lattice[lattice["dedicated_model_fitted"]]
    ax0.scatter(dd["n_sections_available"], 100 * dd["accuracy_dedicated"], s=34, marker="D", facecolors="none",
                edgecolors="#333333", linewidths=1.0, label=f"Dedicated model ({len(dd)} combinations)")
    ax0.axhline(100 * c_base.mean(), color="grey", linestyle="--", linewidth=1, label=f"Age and sex only ({100 * c_base.mean():.1f}%)")
    ax0.axhline(100 * c_full.mean(), color="black", linestyle=":", linewidth=1, label=f"Complete record ({100 * c_full.mean():.1f}%)")
    ax0.set_xticks(range(S + 1)); ax0.set_xlabel("Sections available (of 8); each point is one combination")
    ax0.set_ylabel("Held-out accuracy (%)"); ax0.set_title("(a) All 256 combinations of available sections", fontsize=10)
    ax0.legend(fontsize=7, loc="upper left"); ax0.grid(linestyle="--", alpha=0.5)

    vv = values[values["section"] != "All eight sections (total)"].sort_values("shapley_accuracy")
    yb = np.arange(len(vv))
    val = 100 * vv["shapley_accuracy"]
    ax1.barh(yb, val, 0.6, xerr=[val - 100 * vv["shapley_accuracy_ci_low"], 100 * vv["shapley_accuracy_ci_high"] - val],
             capsize=2, color=colors["withheld_model"], edgecolor="white", error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
             label="Shapley value: average over all combinations")
    ax1.scatter(100 * vv["leave_one_out_accuracy"], yb, marker="o", facecolors="white", edgecolors="black", s=30, zorder=3,
                label="Loss when only this section is hidden")
    ax1.scatter(100 * vv["alone_accuracy"], yb, marker="^", color="black", s=30, zorder=3, label="Gain when it is the only section")
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_yticks(yb); ax1.set_yticklabels(vv["section"], fontsize=8)
    ax1.set_ylim(-2.6, len(vv) - 0.4)                      # room for the legend below the last section
    ax1.set_xlabel("Accuracy points (withholding-trained model)"); ax1.set_title("(b) Value of each section", fontsize=10)
    ax1.legend(fontsize=7, loc="lower center"); ax1.grid(axis="x", linestyle="--", alpha=0.5)

    # Lower triangle without the empty first row and last column: rows = sections 2-8, columns = 1-7.
    heat = np.full((S - 1, S - 1), np.nan)
    clear = np.zeros((S - 1, S - 1), dtype=bool)
    for r_, (a, b) in enumerate(pair_idx):
        heat[b - 1, a] = 100 * inter.loc[r_, "interaction_accuracy"]
        clear[b - 1, a] = inter.loc[r_, "reading"] != "no clear interaction"
    lim = max(float(np.nanmax(np.abs(heat))), 0.1)
    im = ax2.imshow(heat, cmap=LinearSegmentedColormap.from_list("overlap", ["#8c510a", "#e8e8e8", "#01665e"]), vmin=-lim, vmax=lim)
    for a in range(S - 1):
        for b in range(a + 1, S):
            ax2.text(a, b - 1, f"{heat[b - 1, a]:+.1f}", ha="center", va="center", fontsize=7,
                     fontweight="bold" if clear[b - 1, a] else "normal", color="#111111")
    sec_labels = [mu.SECTION_LABELS[s] for s in sec.names]
    ax2.set_xticks(range(S - 1)); ax2.set_xticklabels(sec_labels[:-1], rotation=45, ha="right", fontsize=7)
    ax2.set_yticks(range(S - 1)); ax2.set_yticklabels(sec_labels[1:], fontsize=7)
    ax2.set_title("(c) Pairwise interaction, accuracy points\n(bold: 95% interval excludes 0)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("below 0: overlapping information; above 0: complementary", fontsize=7)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "missing_lattice.png", dpi=150)
    plt.close(fig)
    mu.log("04_missing_information finished", t0)
