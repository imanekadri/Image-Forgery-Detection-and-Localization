# Scientific Methodology (CASIA 2.0 Pipeline)

## 1. Tasks & Dataset
- **Classification (Binary):** `Au` (Authentic = `0`, `7,295` deduplicated images) vs. `Tp` (Tampered = `1`, `5,111` verified images) = `12,406` images.
- **Localization (Binary Segmentation):** `5,111` verified `Tp`–`GT` pairs (`12` misaligned/unconfirmed pairs excluded; `5` masks rotated 90° `NEAREST` to match `Tp` orientation).

## 2. Leakage-Free Experimental Protocol
1. **Single Split Definition:** Defined once in Notebook `03` with `RANDOM_STATE = 42`; `localization_split_manifest.csv` is strictly derived from `classification_split_manifest.csv`.
2. **Preprocessing Isolation:**
   - Classification (`04`): EXIF-transposed RGB `224×224` PNGs with `BORDER_REFLECT_101` (no grayscale loss, no black bars, no double-resizing).
   - Localization (`05`): EXIF-transposed RGB `256×256` PNGs + `NEAREST` binary `{0, 255}` masks (`>= 128`).
   - Traditional ML (`06`): Extracts 30-dim YCbCr+Gray LBP and 1,764-dim `128×128` HOG directly from `original_path` without border padding.
3. **Model Selection & Tuning:**
   - `StandardScaler`, `LinearSVC` hyperparameter `C`, and `CalibratedClassifierCV` are fitted strictly on `train` (via 5-fold `StratifiedGroupKFold(groups=component)`).
   - `ResNet18` and `U-Net` checkpoints and `U-Net` binarization threshold (`val_threshold_sweep.csv`) are selected strictly on `validation`.
4. **Untouched Test Set:** `test` is evaluated **only once** in Notebook `10` after all models and thresholds are frozen.

## 3. Evaluation Metrics
- **Classification:** Accuracy, Balanced Accuracy, Precision (`Tp`), Recall (`Tp`), F1-score (`Tp`), ROC-AUC, PR-AUC, Confusion Matrix.
- **Localization:** Both **per-image mean** and **dataset-global** Dice, IoU, Precision, and Recall, plus breakdown by tampering area bucket (`<1%`, `1–5%`, `5–20%`, `>20%`).
