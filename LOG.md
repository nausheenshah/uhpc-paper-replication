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

## Stage 5: CatBoost (`04_catboost.ipynb`)

- **Exact match on both datasets:** compressive test R² 0.9309 (RMSE 9.144, MAE 5.550), CV 0.899; flexural test R² 0.9212, CV 0.865.
- **Git:** stopped tracking CatBoost's auto-generated `catboost_info/` folder.

## Stage 6: The other five models (`05_other_models.ipynb`)

- **Results:** test R² matches 11 of 12 and CV R² matches 11 of 12 (±0.02). All four rankings match the paper.
- **Unseeded models drift:** Extra Trees test R² varied by 0.0048 over 3 runs, GBM by 0.0009. Final runs use `random_state=42` for stability, not to match the paper.
- **XGBoost learning rate:** the code's 0.01 reproduces 0.9147 exactly. Table 4's 0.1 gives 0.9217, so Table 4 is wrong.
- **LightGBM:** `bagging_function=0.5` is not a real parameter and is ignored. Kept for fidelity.
- **DNN layers:** the roadmap said Dense(1), but the authors' code uses 4 × Dense(500) with a Dense(1, relu) output. Dense(1) gave test R² ≈ 0.50, or −7.77 on some seeds.
- **DNN misses:** compressive test R² 0.859 vs 0.8054, and flexural CV 0.667 vs 0.710. Neural networks vary a lot run to run (CV std 0.06–0.15).
- **Packages:** added TensorFlow and SciKeras.
- **Outputs:** combined table in `results/all_models.csv`; radar charts in Figs. 9–10.

## Stage 7: Prediction plots (`06_prediction_plots.ipynb`)

- **Compressive (CatBoost):** mean error −1.60 MPa, std 9.00. 87.9% of test mixes are within ±10% (96.2% of train).
- **Flexural (CatBoost):** mean error −0.28 MPa, std 2.65. 83.1% of test mixes are within ±10% and 92.3% within ±5 MPa.

## Stage 8: skipped

## Stage 9: SHAP (`08_shap.ipynb`)

- **Compressive mean |SHAP|:** Age 14.42, S 6.98, SSV 5.26. Matches exactly.
- **Flexural mean |SHAP|:** Age 3.67 and SSV 3.47 match exactly; SP is 1.61 vs 1.64.
- **Paper error:** the Fig. 15b text says SF is the 2nd most important feature, but the data puts SSV 2nd and SF 8th.
- **Fibers, counting only mixes that contain each fiber (compressive):** SSV 8.64, PPV 5.46, BV 3.24, GV 0.92, vs 5.26 / 0.40 / 0.59 / 0.12 over all mixes. PPV rises from 3rd to 2nd.

## Stage 10: Fiber study, decisions made before coding

- **Mixes:** `sample(100, random_state=42)` on the raw data, separately for each dataset.
- **Other fibers set to 0:** no mix in either dataset uses more than one fiber type.
- **L and D:** option B (median L and D of mixes containing the fiber being swept) is the main result. Option A (keep each mix's own L and D) is a comparison only, because 43 of the 100 sampled compressive mixes have no fiber, so A would add fibers 0 mm long.
- **Steps:** 0–3% in steps of 0.1 (31 points). No extrapolation: BV, PPV and GV all reach exactly 3% in the data.
- **Results (option B, 100-mix average at 3%):** compressive SSV +27.3 > BV +14.0 > PPV +8.9 > GV +2.1 MPa; flexural SSV +18.4 > BV +7.7 > GV +4.3 > PPV +3.9 MPa. Steel fiber is first and the last fiber matches the paper on both; the middle two are swapped on both.
- **Why rankings can't match exactly:** the paper's rankings come from one unidentified random mix (Figs. 17/19), not the 100-mix average.
- **Still open:** option A comparison, Figs. 17 and 19.

## Stage 11: Contour plots and Table 8 (`10_contours.ipynb`)

- **Method:** `plt.tricontourf` on the 335 28-day mixes (the paper doesn't name its method), with the real mixes overlaid. Colour map changed from viridis to YlOrRd.
- **All 14 plots rendered; no jitter needed.** QP, FA, SL, MK, BV, PPV and GV are 76–94% zeros and show fan-shaped interpolation artefacts.
- **Table 8 vs the top 10% of 28-day mixes (≥175 MPa):** C, SF, SL, MK, W, SP, L, GV and SSV roughly agree. S "900–100" is probably 900–1100; QS "0400–800" is probably 400–800, but the strongest mixes use QS 900–1024. FA, PPV and BV ranges aren't backed by the top mixes.

## Stage 12: Uncertainty (`11_uncertainty.ipynb`)

- **Compressive, 100 mixes (seed 42):** mean 129.2 MPa (paper 129.6), std 34.8, 95% CI 122.3–136.0, uncertainty 10.6% (paper ~6%).
- **Why wider:** over 200 random draws the std ranges 26.8–38.7 and is never ≤ 21, so the paper's implied std (~20.7) can't come from a random sample of all 863 mixes.
