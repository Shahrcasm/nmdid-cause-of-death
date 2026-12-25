"""Step 4g - A worked example: what misreading does to the estimate for one group of people.

Everything except age and sex is hidden. For people within five years of the median age, the table
sets the mean held-out probability of each cause under three handlings from step 4 next to the share
of these people who actually died of it. Only group averages are written. The held-out probabilities
saved by step 4 are used, so no model is fitted.

Run from the repository root after 04 (a few seconds):
    .venv\\Scripts\\python.exe -W ignore -u src/04g_worked_example.py

Output: tables/missing_worked_example.csv
"""
import numpy as np
import pandas as pd
import config
import model_utils as mu

HALF_WIDTH = 5                                    # years on either side of the median age
SMALL_CELL = 5

if __name__ == "__main__":
    cohort, features = mu.load_data()
    l1, y = mu.level1_frame(cohort, features)
    stored = np.load(config.PROCESSED_DIR / "oof_level1_lattice.npz")
    assert (stored["y"] == y).all(), "step 4 was run on other data"
    none = int(np.flatnonzero(~stored["available"].any(axis=1))[0])
    dedicated = int(np.flatnonzero(stored["dedicated_ids"] == none)[0])
    estimates = {"observed share of deaths": np.eye(3)[y],
                 "standard model, hidden sections read as blank": stored["standard_left_blank"][none],
                 "dedicated age-and-sex model": stored["dedicated"][dedicated],
                 "withholding-trained model": stored["withheld_model"][none]}

    age, male = l1["age_years"].values, l1["male"].values == 1
    median = int(np.median(age))
    near = np.abs(age - median) <= HALF_WIDTH
    rows = []
    for group, who, lo, hi in [("men near the median age", near & male, median - HALF_WIDTH, median + HALF_WIDTH),
                               ("women near the median age", near & ~male, median - HALF_WIDTH, median + HALF_WIDTH),
                               ("all adults", np.ones(len(y), dtype=bool), 18, None)]:
        assert np.bincount(y[who], minlength=3).min() >= SMALL_CELL, f"{group}: a cell is too small to publish"
        for name, p in estimates.items():
            rows.append({"group": group, "age_from": lo, "age_to": hi, "n": int(who.sum()), "estimate": name,
                         **{f"{c}_pct": round(100 * float(p[who, i].mean()), 1) for i, c in enumerate(mu.LEVEL1_CLASSES)}})
    table = pd.DataFrame(rows).astype({"age_to": "Int64"})
    table.to_csv(config.TABLES_DIR / "missing_worked_example.csv", index=False)
    print(table.to_string(index=False))
