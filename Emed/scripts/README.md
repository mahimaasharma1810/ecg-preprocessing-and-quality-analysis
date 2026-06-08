# MedGemma ECG Scripts

This directory is organized into two primary workflows: **Preprocessing** and **Training**.

## 📂 Directory Structure

### 1. [Preprocessing](./preprocesseing/)
Contains the high-speed engine for cleaning and segmenting raw wearable patch recordings.
*   **`ecg_pipeline.py`**: The main entry point for processing raw patch CSVs. Handles signal cleaning, polarity correction, R-peak detection, and quality reporting.

### 2. [Training](./training/)
Contains the **V2 Training Pipeline** for building advanced arrhythmia classifiers.
*   **Multi-Database:** Uses MIT-BIH and INCART for superior class balance.
*   **Advanced Features:** Incorporates RR-interval context for S-class (PAC) detection.
*   **Advanced Models:** Residual 1D CNNs and Ensemble ML (RF + XGBoost).

---

## 🚀 Quick Start — Full V2 Pipeline

To train the latest models and run predictions:

```powershell
# 1. Navigate to training folder
cd Emed/scripts/training

# 2. Download all datasets (MIT-BIH + INCART)
python download_datasets.py

# 3. Process datasets and extract RR features
python prepare_dataset_v2.py

# 4. Train the advanced CNN model
python train_cnn_v2.py --epochs 60

# 5. Run prediction on preprocessed patch data
python predict_patch_ecg.py --model_type cnn
```

---

## ⚖️ Clinical Disclaimer
This software is for **research and screening purposes only**. It does not provide clinical diagnosis. All automated findings must be reviewed by a qualified cardiologist.
