# My additions to the UHPC strength paper: step-by-step instructions

Context for Claude: I'm extending the paper "Machine learning-based prediction of mechanical properties of ultra-high-performance concrete incorporating various fibers" (Bolbolvand, Tavakkoli & Alaee, Construction and Building Materials 493, 2025). The authors' data and code are at github.com/MiladBolbolvand/UHPC-Machine-Learning. I'm a beginner. Please write clear, well-commented Python, explain what each part does, and follow the shared protocol below exactly so every model is compared fairly.

---

## 0. Shared protocol (set this up first and reuse it for every addition)

**Data**
- Files: `uhpc_compressive_strength_1.csv` (863 rows, target `CS`) and `uhpc_flexural_strength_1.csv` (321 rows, target `FS`).
- Read them with `pd.read_csv(path, encoding="utf-8-sig")`. The files start with a byte-order mark, so check that the first column is named `C`.
- Inputs are all 17 other columns, in file order: C, SF, QP, FA, SL, MK, S, QS, W, SP, Age, L, D, BV, PPV, GV, SSV.

**Preprocessing and paper split (identical to the authors' code)**
- `StandardScaler` fitted on all X, then `train_test_split(test_size=0.2, random_state=42)`. That gives 690/173 compressive and 256/65 flexural rows.
- Cross-validation: `KFold(n_splits=5, shuffle=True, random_state=42)` on the training set only.

**Baseline to beat: CatBoost with the paper's settings**
- Compressive: `CatBoostRegressor(depth=5, iterations=800, learning_rate=0.2, verbose=0)`. Expected test R² is 0.9309.
- Flexural: `CatBoostRegressor(depth=4, iterations=1000, learning_rate=0.05, verbose=0)`. Expected test R² is 0.9212.
- If these two numbers don't come out, stop and fix the setup before continuing.

**Rules for every new model**
1. Tune hyperparameters **only on the training set**, with the 5-fold CV above (`GridSearchCV` or `RandomizedSearchCV`).
2. Fit the chosen model on the full training set and evaluate on the test set **once**.
3. Report: CV mean R² (± sd), train R², test R², test RMSE and test MAE.

**10 repeat splits (to check that a win isn't luck)**
- Re-split with `train_test_split(np.arange(n), test_size=0.2, random_state=s)` for s = 0–9.
- Keep each model's chosen hyperparameters fixed and retrain on each split.
- Run **CatBoost on the same 10 splits** and compare split by split.
- Report the mean ± sd of test R² over the 10 splits, and the number of splits where the model beat CatBoost ("wins out of 10").

**Housekeeping**
- Fix `random_state` everywhere.
- Save every result to CSV.
- Record library versions with `pip freeze`.

**Results table format (one row per model, separately for compressive and flexural)**

| Model | CV R² | Train R² | Test R² | Test RMSE | 10-split mean ± sd | Wins vs CatBoost |
|---|---|---|---|---|---|---|

---

## 1. Better-tuned neural network (do this before the learning curves)

**Goal:** find out whether the paper's neural network was weak because of its settings, by improving it one change at a time.

**Steps**
1. **Step 0: rebuild the paper's network exactly.**
   - Keras `Sequential` with 4 × `Dense(500, activation="relu")` and an output layer `Dense(1, activation="relu")`.
   - Loss MSE, optimizer Adam (default learning rate 0.001), batch size 5, 250 epochs.
   - In the authors' code it's wrapped in `scikeras.wrappers.KerasRegressor(..., random_state=42)`.
   - Check that test R² is near the paper's 0.805 (compressive) and 0.779 (flexural). Small differences are normal, because neural networks aren't fully deterministic.
2. **Add the improvements cumulatively,** each one on top of the last, in this order:
   1. **Linear output layer:** replace the ReLU output with `Dense(1)`. A ReLU output can't predict below 0 and can "die".
   2. **Standardize the target:** train on (y − mean)/sd and convert predictions back.
   3. **Early stopping:** hold out 15% of the *training* rows as validation, use `patience` 20–30 and restore the best weights. Increase epochs to about 1000.
   4. **Smaller network:** try [64], [128, 64], [256, 128] and [256, 256, 128] neurons.
   5. **Regularisation:** L2 weight decay (1e-5 to 1e-2) and/or dropout (0.1–0.3).
   6. **Batch size:** 16, 32, 64.
   7. **Learning rate:** 1e-4, 3e-4, 1e-3, 3e-3, optionally with a ReduceLROnPlateau scheduler.
3. **Choose each step's setting with the 5-fold CV on the training set only, never the test set.** Keep the best value and move to the next step.
4. **Neural networks are noisy, so for each step's final setting, train with 3–5 different seeds** and report the mean.
5. **Run the final tuned network on the 10 repeat splits.**

**Report:** an ablation table with one row per step: change made, CV R², test R², epochs actually used, and 10-split mean for the final model. Plot CV R² against step to show which changes helped most.

**Pitfalls**
- The changes interact, so the order matters. Say so when presenting.
- The paper's batch size of 5 with 250 epochs is slow on a laptop CPU. Use a Google Colab GPU if needed.

---

## 2. Learning curves: does the neural network lose because of data size?

**Goal:** see how CatBoost and the neural networks improve as they get more training data.

**Steps**
1. **Keep the paper's 20% test set fixed for every point on the curve.**
2. **Sample training fractions** of 10%, 20%, …, 100% from the paper's 80% training set.
   - For flexural strength, start at 20%: 10% of 256 rows is only about 26 mixes.
3. **For each fraction, draw 5 different random subsets (seeds 0–4).** Train each model and record its test R².
4. **Models:**
   - CatBoost (paper settings)
   - The paper's neural network (Step 0 above)
   - Your best tuned neural network (end of Section 1)
   - Optional: Random Forest from Section 3, as a second tree model
5. **Keep each model's hyperparameters fixed across fractions** and say so.
   - Retuning at every size would be fairer but much slower.
   - Early stopping should take its validation rows from the subset, not the full training set.
6. **Plot test R² (mean ± sd shaded band) against the number of training rows,** one line per model, separately for compressive and flexural strength.

**How to read it**
- **Neural network still rising steeply at 100% while CatBoost is flat:** more data would likely help the neural network, so data size is a big part of why it loses.
- **The gap stays roughly constant:** the neural network loses for other reasons, such as tuning or architecture.
- **Don't extrapolate far beyond 100%.** The curves only show the trend within the data you have.

**Pitfalls:** about 100 fits per target in total. Reduce to 3 seeds if it's slow.

---

## 3. Random Forest

**Goal:** add the classic bagging model the paper skipped.

**Steps**
1. Use `RandomForestRegressor(random_state=0, n_jobs=-1)`.
2. Search over:
   - `n_estimators` [300, 500, 800]
   - `max_depth` [None, 10, 20, 30]
   - `max_features` [1.0, 0.5, 0.33, "sqrt"]
   - `min_samples_leaf` [1, 2, 4]
3. Use `RandomizedSearchCV` with about 30 iterations, or a full grid if time allows.
4. Follow the shared protocol and the 10 repeat splits.

**Report:** the results-table row, and the train–test gap. Briefly compare with Extra Trees: both average many trees, but Random Forest searches for the best split while Extra Trees picks splits randomly.

---

## 4 and 6. Simple baselines and the linear family (Ridge / Lasso / Elastic Net)

These go well together on one slide.

**Goal:** show how much the machine-learning models add over very simple ones, and whether linear models can cope with weak or mostly-zero columns.

**Steps**
1. **Mean predictor:** `DummyRegressor(strategy="mean")`. R² should be about 0. This is the floor.
2. **Linear regression:** `LinearRegression()`, no tuning.
3. **Ridge:** search `alpha` over `np.logspace(-3, 3, 25)`.
4. **Lasso:** search `alpha` over `np.logspace(-3, 1, 25)`, with `max_iter=50000`.
5. **Elastic Net:** search `alpha` as for Lasso and `l1_ratio` over [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0].
6. **Optional bonus:** `PolynomialFeatures(degree=2)` followed by Ridge or Lasso in a `Pipeline`. This adds interactions such as cement × water and shows how much non-linearity matters.
7. Use the shared protocol and 10 repeat splits for all of them.

**Report**
- The results-table rows.
- A bar chart of the Lasso coefficients. Which columns did it shrink to exactly zero? Those are the "weak columns".
- How far below CatBoost the linear models land. That gap is evidence that the strength relationships are strongly non-linear.

---

## 5. Retune Extra Trees

**Goal:** check whether the paper's Extra Trees (max depth 30–40, a large train–test gap) improves with less overfitting settings.

**Steps**
1. **Start from the paper's settings** and record them as the baseline:
   - Compressive: `max_depth=30, max_features="log2", n_estimators=100`
   - Flexural: `max_depth=40`, otherwise the same
   - Add `random_state=0`.
2. **Search over:**
   - `max_depth` [None, 5, 10, 15, 20, 30]
   - `min_samples_leaf` [1, 2, 4, 8]
   - `max_features` [1.0, 0.5, "sqrt", "log2"]
   - `n_estimators` [300, 500]
3. Use the shared protocol and the 10 repeat splits.

**Report:** paper settings vs retuned settings, side by side: CV, train and test R², and the train–test gap.

**Note for the presentation:** very deep trees are normal in Extra Trees. A large train–test gap only matters if the *test* score improves when you reduce it, so judge by the test score.

---

## 7. k-Nearest Neighbours, with and without feature selection

**Goal:** show that k-NN suffers when many columns are irrelevant or mostly zero, and test whether selecting features fixes it.

**Steps**
1. **Without selection:** `KNeighborsRegressor`. Search:
   - `n_neighbors` 1–30
   - `weights` ["uniform", "distance"]
   - `p` [1, 2]
   The inputs are already scaled, which k-NN needs.
2. **With selection:** put the selection *inside* a `Pipeline`, so it's refitted inside every CV fold. Selecting on the full data would leak test information. Two options:
   - a. `Pipeline([("sel", SelectKBest(mutual_info_regression)), ("knn", KNeighborsRegressor())])`, tuning `sel__k` from 3 to 17 together with the k-NN settings.
   - b. Optional: `SequentialFeatureSelector(KNeighborsRegressor(), direction="forward", cv=5)`. Slower, but often better.
3. Use the shared protocol and 10 repeat splits for both versions.

**Report:**
- Both rows in the results table.
- Which features were selected, from the selector fitted on the full training set.
- How much selection helped.

---

## 8. TabPFN (a pretrained transformer for small tables)

**Goal:** see how a modern pretrained model does on this small dataset without any tuning.

**Steps**
1. **Run in Google Colab with a GPU:** Runtime → Change runtime type → T4 GPU. `pip install tabpfn catboost`.
2. **Load the model:**
   - `from tabpfn import TabPFNRegressor`
   - The newest version needs a free Prior Labs account and is for non-commercial use only. Set `TABPFN_TOKEN`, or follow the login prompt on first use.
   - TabPFN v2 needs no account:
     ```python
     from tabpfn.constants import ModelVersion
     TabPFNRegressor.create_default_for_version(ModelVersion.V2)
     ```
3. **No hyperparameter tuning.** Fit on the training rows and predict the test rows.
4. **Use the same scaled data, the paper split, 5-fold CV on the training set, and the 10 repeat splits.**
   - Re-run CatBoost in the same notebook so wins are counted on identical splits.
5. **Record which TabPFN version you used.**

**Report:** the results-table row, plus the wins against CatBoost.

---

## Suggested order and story

1. **Shared protocol and CatBoost check** (0.9309 / 0.9212).
2. **Simple baselines and the linear family** (Sections 4 and 6), to establish the floor.
3. **k-NN** (Section 7), **Random Forest** (Section 3) and **retuned Extra Trees** (Section 5): the classic models.
4. **Better-tuned neural network** (Section 1), then **learning curves** (Section 2), which uses its result.
5. **TabPFN** (Section 8).
6. **One combined results table** for each target, plus the learning-curve chart and the neural-network ablation chart.

**Story for the slides:**
- "Did the paper miss simpler or classic models?" (Sections 3–7)
- "Why does the neural network lose, and can it be fixed?" (Sections 1–2)
- "Does a modern pretrained model change the picture?" (Section 8)
