# ECG Arrhythmia Training Pipeline (V2)
### Multi-Database (MIT-BIH + INCART) → Advanced Models

This folder contains the **V2** training pipeline. It improves accuracy by combining multiple databases, adding RR-interval context, and using advanced deep learning architectures (Residual CNN + Focal Loss).

---

## 🚀 Key Improvements in V2

1.  **Multi-Database Support:** Combines MIT-BIH (standard) with INCART (more F and Q beats) for better class balance.
2.  **RR-Interval Context:** PACs (S class) are detected using timing data, not just shape.
3.  **Advanced CNN:** Uses a 1D Residual Network (ResNet-style) with skip connections and Focal Loss.
4.  **Advanced ML:** Ensemble of Random Forest + XGBoost with probability calibration.
5.  **Data Augmentation:** Gaussian noise, amplitude scaling, and time-shifting for robust training.

---

## 📦 Training Step-by-Step

### 1. Download Datasets
Downloads both MIT-BIH and INCART datasets (~400MB total).
```powershell
python download_datasets.py
```

### 2. Prepare Balanced Dataset
Processes both databases, resamples them to 360Hz, extracts RR features, and saves ready-to-train arrays.
```powershell
python prepare_dataset_v2.py
```
*Saves to `data/processed_v2/`*

### 3a. Train ML Model (V2)
Trains a calibrated ensemble of Random Forest and XGBoost.
```powershell
python train_ml_v2.py --model both
```

### 3b. Train CNN Model (V2)
Trains a Residual 1D CNN with Focal Loss and Data Augmentation.
```powershell
python train_cnn_v2.py --epochs 60
```

---

## 🎯 Prediction on Patch Data

Use the updated prediction script to run your trained V2 models on patch segments.

```powershell
python predict_patch_ecg.py --model_type cnn --models_dir models
```

---

## 📂 Folder Structure
*   `download_datasets.py`: Acquisitions tool for PhysioNet records.
*   `prepare_dataset_v2.py`: Feature engineering and normalization.
*   `train_ml_v2.py`: Ensemble ML training script.
*   `train_cnn_v2.py`: Deep learning training script.
*   `predict_patch_ecg.py`: Inference engine with confidence thresholding.
*   `data/`: Raw and processed dataset storage.
*   `models/`: Saved weights and metrics.
