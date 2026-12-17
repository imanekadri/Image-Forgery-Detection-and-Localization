# Corrections Report — Image Forgery Detection and Localization (CASIA 2.0)

This report documents every technical and methodological flaw discovered in the original project, its verified root cause, the exact correction implemented in `Clean_Fixed_Version/`, what you must execute on Google Colab, and what requires experimental confirmation once executed.

---

## 1. Problems Discovered, Root Causes, and Implemented Corrections

### 1.1 Giant-Component Split Skew (`nat00032`) & Split Overwriting
- **Original Problem & Evidence:**
  - In old `04_Classification_Dataset_Exploration_&_Deduplication.ipynb`, transitive Union-Find over `Tp` `(source_1, source_2)` and `Au` duplicates produced one giant component (`nat00032`: `3,892` images = `794 Au + 3,098 Tp`) that was locked into `train`.
  - The greedy allocator then pushed `847 / 876` remaining mixed `(Au+Tp)` components into `validation` (`993 Tp`) and `test` (`991 Tp`), leaving `train` with **only `29` non-`nat00032` `Tp` images** alongside `4,427 Au` images (`99.3% Au`), and pushing `4,347 / 5,399` standalone `3xxxx` `Au` images into `train`.
  - Consequently, `62.0%` of Validation `Tp` images were high-res non-`256×384` images vs. `18.5%` in Train `Tp`.
  - Additionally, old `03` (`dataset_split_manifest.csv`: `3,578 / 767 / 766`) and old `04` (`localization_split_manifest.csv`: `3,127 / 993 / 991`) overwrote localization splits inconsistently, and old `04` omitted helper functions (`extract_au_source`, `source_1`, `source_2`) needed to run top-to-bottom.
- **Correction (`02_Source_Relationship_and_Leakage_Analysis.ipynb`, `03_Corrected_Dataset_Splitting.ipynb`):**
  - Keeps `nat00032` intact in `train` (preserving **100% zero source-level leakage**—no artificial edge dropping or graph cutting).
  - Replaces the unstratified greedy allocator with a **two-phase stratified group allocator**: Phase 1 allocates the `876` non-giant `(Au+Tp)` components across `train / validation / test` stratified by CASIA series and resolution bucket to meet `70/15/15` `Tp` targets (`~480` non-giant `Tp` images in `train` instead of `29`), and Phase 2 allocates `Au`-only components proportionally.
  - Derives `localization_split_manifest.csv` directly from the `Tp` subset of `classification_split_manifest.csv` so both tasks share identical split boundaries.
  - Enforces assertions for `0` filename overlap, `0` SHA-256 overlap, `0` component overlap, and `0` individual `source_id` overlap.

### 1.2 Grayscale Conversion, Black Padding, Double-Resizing & Inconsistent EXIF
- **Original Problem & Evidence:**
  - Old `05_Classification_Preprocessing.ipynb` converted all `12,406` images to grayscale (`BGR2GRAY`), resized with `INTER_AREA` to fit `256×256` with `(0,0,0)` black padding, and saved PNGs. Old `07` then resized again (`256 → 224` bilinear) and duplicated grayscale 3× (`[G,G,G]`).
  - Old `05` read `Au` with `cv2.imread()` (ignoring EXIF orientation) while reading `Tp` from `03` (which applied `ImageOps.exif_transpose()`).
  - Black padding dominated uniform LBP bin `8` (`0.4117` in old `06` Cell 4) and introduced sharp synthetic borders into HOG aligned with aspect ratio.
- **Correction (`04_Classification_Preprocessing.ipynb`):**
  - Applies `ImageOps.exif_transpose()` uniformly to **both** `Au` and `Tp`.
  - Preserves **RGB** color channels for deep learning (`ResNet`).
  - Resizes directly once to `224×224` using `BORDER_REFLECT_101` padding (no double resize, no cropped-out edge forgeries, no black border cliff).
  - Preserves `original_path` in `classification_preprocessed_manifest.csv` so Traditional ML (`06`) extracts features directly without reflection or black padding.

### 1.3 Traditional ML Baselines (`06`): Unconverged HOG, Discrepancy, Missing RF & Tuning
- **Original Problem & Evidence:**
  - Old `06` used a 10-bin global grayscale LBP histogram + 8,100-dim HOG on padded `256×256` grayscale images with default `C=1.0` and no CV. `HOG + LinearSVC` failed to converge (`7,158.88s`, `max_iter=5000`); `Combined` failed to converge (`1,635.37s`, `max_iter=1000`).
  - *HOG discrepancy investigated:* Neither `18,483.62s`, `13,445` iterations, nor `max_iter=50000` appears in any local notebook or git commit; that run originated from a separate unexported Colab session on Drive.
  - Random Forest was absent from current `06` (only present in an abandoned earlier git version `HEAD:notebooks/05_Traditional_ML_Baseline.ipynb`).
- **Correction (`06_Traditional_ML_Baselines.ipynb`):**
  - Tailored single-step ML extraction from `original_path`: **30-dim Color-LBP (`Gray + Cr + Cb`)** + **1,764-dim clean `128×128` HOG** (no padding).
  - Tunes `C ∈ {0.01, 0.1, 1.0, 10.0}` via 5-fold `StratifiedGroupKFold(groups=component)` on `train` only, fits `StandardScaler` inside each fold, uses `tol=1e-3, max_iter=20000`, explicitly logs `n_iter_` and convergence status, adds `CalibratedClassifierCV`, and adds `RandomForestClassifier(oob_score=True, class_weight="balanced")`.

### 1.4 ResNet Classification (`07`): Architecture Mismatch, Interrupted Run & Interpolation Augmentation
- **Original Problem & Evidence:**
  - Old `07_ResNet_Classificationnnnn.ipynb` used **ResNet18** (not ResNet50), trained on grayscale-replicated `224×224` PNGs, used `RandomRotation(5°)` (introducing bilinear resampling blur), and partial fine-tuning stopped prematurely at Epoch 12/15 (`Train Acc=0.8947`, `Val Loss=1.768`, `Val Acc=0.6057` at Epoch 5).
- **Correction (`07_ResNet_Classification.ipynb`):**
  - Explicitly documents `ResNet18` (with clean toggle to `resnet50` if desired), trains on **true RGB** images with ImageNet normalization and lossless flips only (`RandomHorizontalFlip`, `RandomVerticalFlip`).
  - Two-stage training (5-epoch linear probe + up to 20-epoch partial fine-tuning with `CosineAnnealingLR` and `EarlyStopping` patience=6 on Validation Balanced Accuracy).

### 1.5 Stacking Ensemble (`08`): OOF–Validation Distribution Shift & Fold Leakage
- **Original Problem & Evidence:**
  - Old `08` trained OOF `LinearSVC` **without** `class_weight="balanced"` (`LBP OOF mean = -0.2538`), fitted `LogisticRegression` on shifted OOF scores (`intercept = +0.5895`), and evaluated on saved `06` `LinearSVC` models trained **with** `class_weight="balanced"` (`LBP Val mean = +0.0185`), causing `619` False Positives and worse accuracy (`0.5535`) than LBP alone (`0.5604`). It also used `StratifiedKFold` instead of `StratifiedGroupKFold`.
- **Correction (`08_Classification_Ensemble.ipynb`):**
  - Uses identical `best_C` and `class_weight="balanced"` + probability calibration for OOF and full-train base models, uses `StratifiedGroupKFold(groups=component)`, verifies OOF vs. Val probability mean alignment, stacks `LBP-SVM + HOG-SVM + RandomForest`, and evaluates a Validation-only calibrated blend with `ResNet18`. Includes an explicit scientific gate to discard stacking if it fails to beat the best single model on Validation.

### 1.6 U-Net Localization (`09`): Missing Notebooks, Collapse (`V1`) & Overfitting (`V2`)
- **Original Problem & Evidence:**
  - U-Net V1 (`best_unet_model.pth`, Epoch 1, `Dice=0.0161`, `Recall=0.0097`) and V2 (`best_unet_v2.pth`, Epoch 24, `Dice=0.1442`, `IoU=0.0777`, `Precision=0.1199`, `Recall=0.1808`, `val_loss` rising `0.557 → 0.621` after Epoch 11) notebooks were missing locally.
  - Root causes: `train` had only `29` non-`nat00032` pairs vs `993` in `val`; 31M-param RGB U-Net from scratch overfit `nat00032`; ~91% background sparsity caused collapse/low precision.
- **Correction (`05_Localization_Preprocessing.ipynb`, `09_UNet_Localization.ipynb`):**
  - Uses corrected unified split, verified binary masks (`{0, 255}`), non-empty mask check after `256×256` resizing, synchronized flips/90° rotations, `BCEDiceLoss(pos_weight=5.0)`, `ReduceLROnPlateau` + `EarlyStopping`, both per-image and global Dice/IoU tracking, and Validation-only threshold sweep (`0.30..0.70`).

---

## 2. What You Must Execute in Colab & What Remains Uncertain
1. **Execute Notebooks `01` → `10` sequentially in Google Colab** (see `NOTEBOOK_EXECUTION_GUIDE.md`).
2. **Experimental Confirmation Needed After Running:**
   - Exact post-fix validation and test metrics for all models (no fake metrics are claimed here).
   - Whether `256×256` localization resolution preserves all very small (`<1%`) masks cleanly (Notebook `05` asserts `empty_after == 0`; if it triggers or if `Dice` remains limited by RGB-only U-Net capacity, increasing `TARGET_SIZE` to `384` or using a pretrained ResNet34-UNet encoder / noise-residual input is the next justified upgrade).
   - Because `nat00032` cannot be split without sacrificing zero source overlap, check whether `ResNet18` still exhibits a residual gap between `train` (`nat00032`-heavy) and `validation` (`non-nat00032`-heavy) even after adding `457` non-giant `Tp` images to `train`.

---

## 3. Final Pre-Execution Methodological Review & Targeted Fixes

Before Colab execution, all 10 notebooks in `Clean_Fixed_Version/notebooks/` were audited against four strict methodological criteria:

### 3.1 `nat00032` & Dataset Split Distribution (`03_Corrected_Dataset_Splitting.ipynb`, Cell 5)
- **Problem Found (Real Issue):** Simulating the initial Cell 5 squared-error allocator on the CASIA 2.0 manifests revealed that dividing squared errors by `local_target ** 2` weighted small validation/test strata ~17× heavier than train, producing `Train (3,581 Au / 3,668 Tp)`, `Val (2,000 Au / 566 Tp, 99.8% small 256/384)`, and `Test (1,714 Au / 877 Tp, 99.0% larger_other)`.
- **Correction Applied:** Replaced Cell 5 with a **scale-invariant per-stratum proportional fill-ratio assignment** across `(primary_series, res_bucket)` strata.
- **Verified Exact Split Counts (Zero Overlap Maintained):**
  - `train`: `5,106 Au`, `3,555 Tp` (`8,661` total; `69.81%`) — `nat00032` = `3,098 / 3,555` (`87.14%` of Train `Tp`), plus **`457` non-giant `Tp` images** (`165` `0xxxx`, `56` `1xxxx`, `236` `2xxxx`).
  - `validation`: `1,095 Au`, `778 Tp` (`1,873` total; `15.10%`) — `Tp` series: `294` `0xxxx`, `112` `1xxxx`, `372` `2xxxx`; `61.7%` larger_other, `73.14%` `.tif`, `89.20%` copy-move.
  - `test`: `1,094 Au`, `778 Tp` (`1,872` total; `15.09%`) — `Tp` series: `294` `0xxxx`, `112` `1xxxx`, `372` `2xxxx`; `61.4%` larger_other, `72.49%` `.tif`, `87.79%` copy-move.
  - **Overlaps:** `0` component overlaps and `0` individual source-ID overlaps across all split pairs.
  - **Honest Remaining Shift:** Because `nat00032` (`3,098 Tp`) must stay intact in `train` for zero source leakage, `train` `Tp` remains smaller on average (`422×320`, `53.9%` `.tif`, `53.1%` copy-move) than `validation`/`test` `Tp` (`~514×397`, `~73%` `.tif`, `~88%` copy-move), and `train` `Au` contains `78.7%` `3xxxx` singletons (`92.6%` small `256/384`).

### 3.2 Group-Aware Probability Calibration (`06` Cell 5 & `08` Cell 3)
- **Audit Result:** `06_Traditional_ML_Baselines.ipynb` Cell 5 already passed `cv=list(sgkf.split(X_tr, y_train, groups=groups_train))` to `CalibratedClassifierCV`. However, `08_Classification_Ensemble.ipynb` Cell 3 passed `cv=3` (standard `StratifiedKFold`, **not** group-aware) inside the outer OOF loop (**Real Issue**).
- **Correction Applied:** Updated `08` Cell 3 to generate `inner_splits = list(StratifiedGroupKFold(n_splits=3).split(..., groups=inner_groups))` with explicit `assert len(set(inner_groups[in_fit]) & set(inner_groups[in_cal])) == 0` checks before passing `cv=inner_splits` to `CalibratedClassifierCV`.

### 3.3 Stacking & Validation Blend Leakage (`08` Cell 1, 3, 5 & `10` Cell 3)
- **Problem Found (Real Issue):** `08` Cell 5 previously swept `alpha ∈ [0, 1]` directly on `y_val` to optimize `Balanced Accuracy` and then evaluated and compared that tuned blend on the same `y_val`.
- **Correction Applied:** Removed the `y_val` `alpha` sweep completely. Added optional `ENABLE_RESNET_OOF` (`True` = full 4-model `StratifiedGroupKFold` OOF meta-learner fitted strictly on `Train`; `False` = 3-model `Train-OOF` stacking + unfitted `0.50/0.50` fixed average with zero parameters learned on `y_val`). Updated `10` Cell 3 to consume the updated `ensemble_config.json`.

### 3.4 Forensic Preprocessing (`04` Cell 2–3 & `05` Cell 3)
- **Audit Result:** Both `04` and `05` preserve aspect ratio, and `05` Cell 3 now asserts `geom_img == geom_msk` (exact post-thumbnail dimensions and paste offsets) so image and binary mask remain pixel-aligned.
- **Limitations Documented:** `BORDER_REFLECT_101` in `04` avoids black `(0,0,0)` intensity cliffs and preserves edge forgeries, but introduces a mirror-symmetry seam whose location reflects aspect ratio and duplicates boundary pixels (`04` now previews Reflect-101 vs. ImageNet-mean constant padding, while `06` reads `original_path` directly without padding). Downscaling up to `900px` images to `224×224` (`04`) / `256×256` (`05`) attenuates high-frequency sub-pixel traces.

