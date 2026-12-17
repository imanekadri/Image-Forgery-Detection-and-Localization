# Notebook Execution Guide (Google Colab)

Execute all notebooks inside `notebooks/` **strictly in numerical order** from top to bottom.

## Prerequisites
1. Place the project repository at `/content/drive/MyDrive/Image-Forgery-Detection-and-Localization` (or update `PROJECT_ROOT` in Cell 1 of each notebook).
2. Ensure CASIA 2.0 files exist at `data/extracted/{Au,Tp,GT}` or `data/raw/{Au.zip,Tp.zip,CASIA 2 Groundtruth.zip}`.
3. Recommended runtime: **CPU** for `01–06` & `08`; **GPU (T4 or better)** for `07`/`07c`, `09`, `10` (`09b` runs on CPU or GPU).

## Exact Execution Order

| Step | Notebook | Runtime | Key Inputs | Key Outputs |
|---:|---|---|---|---|
| 1 | `01_Dataset_Integrity_and_Inspection.ipynb` | CPU | `data/raw/` or `data/extracted/` | `dataset_manifest.csv`, `tp_gt_pairing.csv`, `mask_analysis.csv` |
| 2 | `02_Source_Relationship_and_Leakage_Analysis.ipynb` | CPU | `dataset_manifest.csv`, `tp_gt_pairing.csv` | `au_deduplication_manifest.csv`, `component_analysis.csv` |
| 3 | `03_Corrected_Dataset_Splitting.ipynb` | CPU | Outputs of `01` & `02` | `classification_split_manifest.csv`, `localization_split_manifest.csv`, `{train,validation,test}_{cls,loc}.csv` |
| 4 | `04_Classification_Preprocessing.ipynb` | CPU | `classification_split_manifest.csv` | `data/processed/classification/`, `classification_preprocessed_manifest.csv` |
| 5 | `05_Localization_Preprocessing.ipynb` | CPU | `localization_split_manifest.csv` | `data/processed/localization/`, `localization_preprocessed_manifest.csv` |
| 6 | `06_Traditional_ML_Baselines.ipynb` | CPU | `classification_preprocessed_manifest.csv` | `results/traditional_ml/models/*.joblib`, `val_predictions_trad.csv` |
| 7 | `07_ResNet_Classification.ipynb` | **GPU** | `classification_preprocessed_manifest.csv` | `results/resnet/best_resnet18_finetuned.pth`, `val_predictions_resnet.csv` |
| 8 | `08_Classification_Ensemble.ipynb` | CPU | Outputs of `06` & `07` | `results/ensemble/stacking_ensemble.joblib`, `ensemble_config.json` |
| 9 | `09_UNet_Localization.ipynb` | **GPU** | `localization_preprocessed_manifest.csv` | `results/unet/best_unet.pth`, `unet_validation_summary.json` |
| 10 | `10_Final_Test_Evaluation.ipynb` | **GPU** | Outputs of `04`–`09` | `results/final_evaluation/final_test_*.csv`, `final_evaluation_summary.json` |

> **Warning:** Run `10_Final_Test_Evaluation.ipynb` **only once** after you are completely satisfied with your validation results in `06`–`09`.
