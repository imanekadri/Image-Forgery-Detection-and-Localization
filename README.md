# Image Forgery Detection and Localization (CASIA 2.0)

Scientifically reconstructed and leak-free end-to-end pipeline for **Image Forgery Detection and Localization** on the **CASIA 2.0** dataset, combining handcrafted forensic features (`Color LBP`, `HOG`), regularized Deep Learning (`ResNet18`), group-aware stacking ensemble, pixel-level localization (`MobileNetV2-UNet` / `UNet`), and an interactive `Gradio` web application.

## Folder Structure

```text
├── app/
│   └── app.py                                       # Gradio Web App (Detection + Localization)
├── configs/
│   └── config.yaml                                  # Central reproducible hyperparameters & paths
├── documentation/
│   ├── CORRECTIONS_REPORT.md                        # Audit findings, root causes, and exact fixes
│   ├── DATASET_SPLITTING.md                         # Provenance graph & nat00032 investigation
│   ├── METHODOLOGY.md                               # End-to-end scientific & experimental protocol
│   └── NOTEBOOK_EXECUTION_GUIDE.md                  # Exact Google Colab execution order & I/O map
├── notebooks/
│   ├── 00_Presentation_Visual_Examples.ipynb
│   ├── 01_Dataset_Integrity_and_Inspection.ipynb
│   ├── 02_Source_Relationship_and_Leakage_Analysis.ipynb
│   ├── 03_Corrected_Dataset_Splitting.ipynb
│   ├── 04_Classification_Preprocessing.ipynb
│   ├── 05_Localization_Preprocessing.ipynb
│   ├── 06_Traditional_ML_Baselines.ipynb
│   ├── 06b_LBP_Forensic_Validation.ipynb
│   ├── 07_ResNet_Classification.ipynb
│   ├── 07b_ResNet_Improved.ipynb
│   ├── 07c_ResNet_Regularized.ipynb
│   ├── 08_Classification_Ensemble.ipynb
│   ├── 09_UNet_Localization.ipynb
│   ├── 09b_UNet_Lightweight.ipynb
│   ├── 10_Final_Test_Evaluation.ipynb
│   └── 11_Launch_Web_Demo.ipynb
└── results/
    └── README.md                                    # Expected output artifacts per notebook
```

## Quick Start (Google Colab & Local)

1. Place this repository in your Google Drive project folder (or clone locally):
   `/content/drive/MyDrive/Image-Forgery-Detection-and-Localization`
2. Ensure raw/extracted CASIA 2.0 files exist under `data/raw/` or `data/extracted/`.
3. Follow `documentation/NOTEBOOK_EXECUTION_GUIDE.md` strictly from `01` through `10`, and launch the live demo with `11_Launch_Web_Demo.ipynb` (or locally via `python app/app.py`).
4. **Never** run `10_Final_Test_Evaluation.ipynb` until all model selection and validation threshold tuning (`06–09`) are completely finished.
