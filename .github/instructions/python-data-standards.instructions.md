---
applyTo: "**/*.py,**/*.ipynb"
description: "Code standards for every notebook and script in this project"
---
# Rule: Python & data-handling standards

1. **Raw data is read-only.** Read from `data/raw/`; never write, rename or overwrite anything there.
   Save every derived file to `data/processed/`.
2. **Row-count guard.** For merges and cleaning filters/drops that change the main dataset, print row counts
   and total `num_orders` before/after. After a lookup merge use `validate="many_to_one"` and `assert` both
   numbers are unchanged. For intentional analysis or time-split subsets, report subset sizes and target totals
   when they support a result; do not assert these subsets are unchanged.
3. **Reproducibility.** Define `RANDOM_STATE = 4217` once at the top and pass it to every sampler / model / bootstrap.
4. **Relative paths only** (`../data/raw/...`). No absolute paths, no hard-coded user folders.
5. **Readable code.** snake_case names, one idea per cell, a markdown cell above each section stating the question it answers.
6. **No silent cleaning.** Do not drop or impute rows unless the decision is recorded in `docs/cleaning_decisions.md`.
   Missing weeks are *not* zeros.
7. **Charts:** title = the finding (with the number), labelled axes with units, save PNG to `reports/figures/` with a numbered name.
