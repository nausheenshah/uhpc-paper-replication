# Project log

Major changes and decisions, newest at the bottom.

## Setup (2026-12-01)

- **Virtual environment:** created `.venv` with uv, using Python 3.12.16. The system Python, 3.9.6, was too old.
- **Packages:** installed pandas, numpy, scikit-learn, xgboost, lightgbm, catboost, shap, matplotlib, seaborn and ipykernel. Added `pip` to the environment so `pip` commands work.
- **requirements.txt:** records exact package versions. Rebuild with `pip install -r requirements.txt`.
- **.gitignore:** excludes `.venv/`, `__pycache__/`, `.ipynb_checkpoints/` and `.DS_Store`.
- **Git and GitHub:** initialised the repo and pushed to the public repository github.com/nausheenshah/uhpc-paper-replication.

## Organisation (2026-12-04)

- **One notebook per stage:** `01_data`, `02_eda`, `03_split`, and so on.
- **Scorecard:** created `results/scorecard.csv` with 50 paper target values (item, paper_value, my_value, match?, note), one row per number.

## Stage 2: Load and describe the data (`01_data.ipynb`)

- **Encoding fix:** all `read_csv` calls use `encoding="utf-8-sig"`, so the first column reads as `C`, not `﻿C`.
- **Row counts match the paper:** 863 compressive and 321 flexural. No missing values; the many zeros mean "ingredient not used".

## Stage 3: Kendall correlation (`02_eda.ipynb`)

- **Heatmaps:** saved `fig3_kendall_cs.png` (blue to purple) and `fig3_kendall_fs.png` (blue to gold). The colours differ from the paper on purpose.
- **Kendall τ matches the paper on 11 of 12 values.** S vs QS = −0.60 also matches.
- **Paper typo:** Section 2.2 says flexural S = 0.30, but the data gives S = 0.11 and SSV = 0.30. The conclusion correctly says SSV, so Section 2.2 mislabels it.
- **Paper count mismatch:** the conclusion says 864 compressive data points, but the file has 863. The 864 probably counts the header line.

## Stage 4: Scale and split (`03_split.ipynb`)

- **Scaling:** the StandardScaler is fitted on all rows before the split, as in the authors' code. This is a slight leakage, kept so results match the paper.
- **Split:** 80/20 with `random_state=42`, giving 690/173 compressive and 256/65 flexural. Both match the paper.
- **Cross-validation:** 5-fold KFold with `shuffle=True, random_state=42`. The seed was changed from 1 to 42 to match the authors.
- **Separate flexural objects:** flexural has its own scaler and split (`_f` variables).
- **No saved split files:** each later notebook recreates the split by re-running the Stage 4 setup cells.
