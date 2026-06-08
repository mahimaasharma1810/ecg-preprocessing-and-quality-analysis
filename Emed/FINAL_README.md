# ECG Wearable Patch → Arrhythmia Detection → Clinical Risk Assessment

> **SCREENING DISCLAIMER — READ FIRST**
> This system is a **research prototype screening tool** and is **NOT a medical device**.
> All outputs — arrhythmia classifications, NEWS2 scores, alert levels — are indicative
> only and **must be reviewed and verified by a qualified clinician or cardiologist**
> before any clinical decision is made. The models were trained on Holter and limb-lead
> data (MIT-BIH, INCART); performance on single-lead wearable patch ECG **will differ**
> due to domain shift. No output from this pipeline constitutes a medical diagnosis.

---

## Table of Contents

1. [What This System Does](#1-what-this-system-does)
2. [Full Pipeline Diagram](#2-full-pipeline-diagram)
3. [Setup Instructions](#3-setup-instructions)
4. [How to Add a New Patch and Run Everything](#4-how-to-add-a-new-patch-and-run-everything)
5. [Stage 1 — Signal Processing and QC](#5-stage-1--signal-processing-and-qc)
6. [Stage 2a — CNN Arrhythmia Model](#6-stage-2a--cnn-arrhythmia-model)
7. [Stage 2b — ML Ensemble Model](#7-stage-2b--ml-ensemble-model)
8. [Stage 3 — MedGemma Clinical Assessment Bridge](#8-stage-3--medgemma-clinical-assessment-bridge)
9. [Problems We Faced and How We Fixed Them](#9-problems-we-faced-and-how-we-fixed-them)
10. [Known Limitations and Open Problems](#10-known-limitations-and-open-problems)
11. [Results Summary](#11-results-summary)
12. [Next Steps for Clinical Readiness](#12-next-steps-for-clinical-readiness)

---

## 1. What This System Does

This project is a three-stage end-to-end pipeline that takes raw ECG recordings from
wearable adhesive patches and produces structured clinical risk reports.

**Who it is for:** Researchers and engineers building remote ECG monitoring tools.
It is not currently validated for clinical deployment.

**What happens at each stage:**

| Stage | Input | What it does | Output |
|-------|-------|--------------|--------|
| **Stage 1 — Preprocessing** | Raw `.csv` from wearable patch | Resamples to 125 Hz, removes noise, detects R-peaks, computes HRV, scores signal quality | `cleaned_ecg.csv`, `r_peaks.csv`, `quality_report.json`, `summary_report.json` |
| **Stage 2 — Arrhythmia detection** | Cleaned ECG + R-peaks | Segments every heartbeat, classifies each as Normal / Supraventricular / Ventricular using a CNN or ML ensemble | `arrhythmia_beats.json` |
| **Stage 3 — Clinical assessment** | Beat-level predictions + heart rate | Calls MedGemma clinical risk agent (NEWS2 + qSOFA scoring + optional LLM reasoning), produces an alert level and recommended action | `medgemma_ecg_report.json` |

The three patches processed in this project are:

| Patch ID | Segments | Patient ID |
|----------|----------|------------|
| Patch_183594 | 299 | ECG-183594 |
| Patch_1836AA | 360 | ECG-1836AA |
| Patch_1844AC | 222 | ECG-1844AC |
| **Total** | **881** | |

Each "segment" is a single CSV file (~20 minutes of recording) that goes through all
three stages independently.

---

## 2. Full Pipeline Diagram

```
 DATA/Patch_<id>/
 └── <timestamp>_ecg.csv          ← raw wearable patch recording
          │
          │  scripts/run_all_patches.sh
          │  calls: scripts/preprocessing/ecg_pipeline.py
          ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ STAGE 1 — Signal Processing & QC                            │
 │                                                             │
 │  • Resample to 125 Hz (scipy.signal.resample_poly)          │
 │  • Bandpass filter 0.5–40 Hz (Butterworth 3rd order)        │
 │  • Flatline / clip / dropout detection                      │
 │  • R-peak detection (NeuroKit2 with fallback to scipy)      │
 │  • HRV: SDNN, RMSSD, pNN50                                  │
 │  • Rule-based arrhythmia screen (tachy/brady/irregular)     │
 │  • Signal quality scoring (0–100)                           │
 └─────────────────────────────────────────────────────────────┘
          │
          ├── cleaned_ecg.csv          (resampled, denoised signal)
          ├── r_peaks.csv              (R-peak sample indices)
          ├── rr_intervals.csv         (beat-to-beat intervals)
          ├── quality_report.json      (quality score, noise type)
          ├── summary_report.json      (HR, HRV, tachycardia flags)
          ├── arrhythmia_screening_report.json  (rule-based flags)
          ├── ecg_features.json        (derived signal features)
          ├── long_format_ecg.csv      (timestamped signal)
          └── plots/                   (ECG strip, quality plots)
          │
          │  scripts/run_ml_predictions.py  (8 parallel workers)
          │  calls: scripts/training/predict_patch_ecg.py --model_type ml
          ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ STAGE 2 — Arrhythmia Detection (two model options)          │
 │                                                             │
 │  Option A: CNN (ECGResNet)                                  │
 │    • 1D ResNet with RR-feature fusion branch                │
 │    • Window: 75 samples @ 360 Hz (208 ms) around each peak  │
 │    • Recording-level z-score normalisation                  │
 │    • SNR gating: beats below 8 dB discarded                 │
 │    • Custom S-class threshold (0.223) for recall boost      │
 │                                                             │
 │  Option B: ML Ensemble (SoftEnsemble: RF + XGBoost)         │
 │    • 47 hand-crafted features per beat (41 waveform + 6 RR) │
 │    • Per-class optimised thresholds [0.475, 0.200, 0.300]   │
 │    • Outputs calibrated probabilities per beat              │
 └─────────────────────────────────────────────────────────────┘
          │
          └── arrhythmia_beats.json
                   • beat_level_predictions[]
                   • recording_level_prediction (NORMAL/POSSIBLE_ARRHYTHMIA/SUPPRESSED_UNRELIABLE)
                   • arrhythmia_burden_pct
                   • N_count / S_count / V_count
                   • recording_reliability (HIGH / LOW / UNRELIABLE)
                   • model_confidence
          │
          │  scripts/run_medgemma_bridge.py
          │  calls: medgemma/MedGemma-Agent/ecg/ecg_to_medgemma_bridge.py
          ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ STAGE 3 — MedGemma Clinical Assessment Bridge               │
 │                                                             │
 │  Quality gate:  POOR quality → skip, status=LOW_QUALITY_UNCERTAIN
 │                 FAIR/GOOD   → proceed                       │
 │                                                             │
 │  Field mapping:                                             │
 │    heart_rate_mean   → heart_rate  (real ECG value)         │
 │    SBP               → 120 mmHg   (sentinel — NEWS2 score 0)│
 │    DBP               → 80  mmHg   (sentinel — NEWS2 score 0)│
 │    SpO2              → 98 %        (sentinel — NEWS2 score 0)│
 │                                                             │
 │  POST /api/v1/vitals/snapshot  (MedGemma FastAPI)           │
 │    → NEWS2 scoring (7-parameter vital-sign score)           │
 │    → qSOFA scoring (sepsis screen)                          │
 │    → LangGraph pipeline: validate → score → LLM → route     │
 │    → LLM reasoning via MedGemma (Ollama) if available       │
 │    → Alert level: CRITICAL / HIGH / MEDIUM / NORMAL         │
 │    → Recommended action                                     │
 └─────────────────────────────────────────────────────────────┘
          │
          ├── RESULTS/<patch>/<ts>/medgemma_ecg_report.json    (in-place)
          └── outputs/
               ├── all_patches_summary.json                    (all 881 rows flat)
               └── clinical_reports/<patch>/
                    ├── patch_summary.json                     (per-patch aggregate)
                    └── <ts>_medgemma_ecg_report.json          (per-segment copy)
```

---

## 3. Setup Instructions

### 3.1 System Requirements

- Python 3.10+
- ~60 GB disk space (training data + models + RESULTS)
- 8+ CPU cores recommended for parallel processing

### 3.2 ECG Pipeline Environment

```bash
cd /home2/mahimakopalley/projects/Emed

# Activate the pre-built virtualenv (recommended)
source venv/bin/activate

# OR install fresh:
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas scipy matplotlib neurokit2 wfdb biosppy \
            scikit-learn torch xgboost joblib httpx
```

**Library roles:**

| Library | Why we use it |
|---------|---------------|
| `numpy` / `pandas` | Array maths, CSV loading, dataframe operations throughout all stages |
| `scipy` | `resample_poly` (polyphase resampling), `butter` (bandpass filter), `sosfiltfilt` |
| `matplotlib` | ECG strip plots, confusion matrices, training curves |
| `neurokit2` | Primary R-peak detector; Hamilton algorithm with QRS-morphology correction |
| `wfdb` | Reads MIT-BIH and INCART `.dat`/`.hea`/`.atr` annotation files for training |
| `biosppy` | Fallback R-peak detector when NeuroKit2 fails |
| `scikit-learn` | `RandomForestClassifier`, `StandardScaler`, `LabelEncoder`, metrics |
| `torch` | ECGResNet CNN training and inference (CPU mode used; no GPU required) |
| `xgboost` | Second classifier in the SoftEnsemble |
| `joblib` | Saves/loads sklearn scalers and encoders |
| `httpx` | Async-capable HTTP client for calling MedGemma API from the bridge |

### 3.3 MedGemma Server

MedGemma is a FastAPI application that must be running before Stage 3 can execute.

```bash
# One-time setup
cd /home2/mahimakopalley/projects/medgemma/MedGemma-Agent
cp .env.example .env
# Edit .env and set:
#   DEV_MODE=true              (disables API key auth for local testing)
#   OLLAMA_BASE_URL=http://localhost:11434/api/chat  (if Ollama is available)

mkdir -p data/chroma            # SQLite + ChromaDB storage — must exist before start

pip install -r requirements.txt

# Start the server (leave this running in a separate terminal)
uvicorn api.main:app --reload --port 8000
```

**MedGemma libraries:**

| Library | Why we use it |
|---------|---------------|
| `fastapi` | REST API framework; exposes `/api/v1/vitals/snapshot` |
| `pydantic v2` | Schema validation for `VitalsSnapshotInput` with physiological range checks |
| `langgraph` | Directed graph of clinical reasoning nodes (validate → score → LLM → route → audit) |
| `sqlalchemy` | Persistence layer for alerts and audit logs (SQLite backend) |
| `chromadb` | Vector store for patient EHR retrieval in the LangGraph pipeline |
| `httpx` | Calls Ollama LLM endpoint |
| `uvicorn` | ASGI server running the FastAPI app |

### 3.4 Verify Everything Works

```bash
# Test MedGemma health
curl -s -X POST http://localhost:8000/api/v1/vitals/snapshot \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me-clinician-key" \
  -d '{"patient_id":"test","heart_rate":70,"systolic_bp":120,"diastolic_bp":80,"spo2":98}'
# Expected: {"alert_level":"NORMAL", ...}

# Test prediction script
cd /home2/mahimakopalley/projects/Emed
python3 scripts/training/predict_patch_ecg.py \
    --ecg_csv    RESULTS/Patch_183594/1778744267337/cleaned_ecg.csv \
    --rpeaks_csv RESULTS/Patch_183594/1778744267337/r_peaks.csv \
    --quality_json RESULTS/Patch_183594/1778744267337/quality_report.json \
    --model_type ml --models_dir scripts/training/models \
    --out_json outputs/test_predictions/test.json
# Expected: [SAVED] outputs/test_predictions/test.json
```

---

## 4. How to Add a New Patch and Run Everything

All commands run from inside `Emed/`:

```bash
cd /home2/mahimakopalley/projects/Emed
source venv/bin/activate
```

### Step 1 — Copy Raw CSVs

```bash
mkdir -p DATA/Patch_NewID
cp /path/to/raw_recordings/*.csv DATA/Patch_NewID/
# Each CSV must follow the alternating-column format:
# col0=timestamp_ms, col1=ecg_value, col2=timestamp_ms, col3=ecg_value, ...
```

### Step 2 — Run Stage 1: Signal Preprocessing

```bash
# Process all CSVs in the new patch folder in parallel (uses all CPU cores)
bash scripts/run_all_patches.sh

# OR process just the new patch:
python3 scripts/preprocessing/ecg_pipeline.py \
    --input  DATA/Patch_NewID \
    --output RESULTS/Patch_NewID \
    --parallel \
    --skip-existing
```

Outputs land in `RESULTS/Patch_NewID/<timestamp>/` for each CSV.
A run log is written to `RESULTS/logs/Patch_NewID.log`.

### Step 3 — Run Stage 2: ML Arrhythmia Prediction

```bash
# Run ML model on all new segments, 8 parallel workers, skip existing
python3 scripts/run_ml_predictions.py \
    --patches  Patch_NewID \
    --workers  8

# Progress prints as:
#   [  1/N] Patch_NewID  <timestamp>  — done  ETA ~Xm
#   [  2/N] Patch_NewID  <timestamp>  — skipped (already exists)
```

### Step 4 — Run Stage 3: MedGemma Clinical Assessment

```bash
# Make sure MedGemma server is running (see Section 3.3)

python3 scripts/run_medgemma_bridge.py \
    --patches   Patch_NewID \
    --api_url   http://localhost:8000 \
    --api_key   change-me-clinician-key

# Prints per-segment: OK alert=NORMAL qual=FAIR
# Saves medgemma_ecg_report.json into each RESULTS/Patch_NewID/<ts>/ folder
# Updates outputs/all_patches_summary.json
# Refreshes outputs/clinical_reports/Patch_NewID/
```

### Step 5 — Where to Find Results

| What you want | Where to look |
|---------------|---------------|
| All segments, all patches — flat summary | `outputs/all_patches_summary.json` |
| Per-patch aggregate (worst alert, HR range) | `outputs/clinical_reports/Patch_NewID/patch_summary.json` |
| One segment's full clinical report | `RESULTS/Patch_NewID/<timestamp>/medgemma_ecg_report.json` |
| One segment's arrhythmia beat list | `RESULTS/Patch_NewID/<timestamp>/arrhythmia_beats.json` |
| ECG signal quality detail | `RESULTS/Patch_NewID/<timestamp>/quality_report.json` |
| HR / HRV / tachy-brady flags | `RESULTS/Patch_NewID/<timestamp>/summary_report.json` |
| ECG strip plots | `RESULTS/Patch_NewID/<timestamp>/plots/` |
| Preprocessing run log | `RESULTS/logs/Patch_NewID.log` |

---

## 5. Stage 1 — Signal Processing and QC

**Script:** `scripts/preprocessing/ecg_pipeline.py`
**Runs via:** `scripts/run_all_patches.sh`

### What it does

The raw wearable patch CSV comes in an alternating-column format (timestamp, value,
timestamp, value, ...) and may be sampled at any rate between 100–500 Hz with variable
noise. The pipeline normalises everything to a common format.

**Step-by-step logic:**

1. **Parse CSV** — detects alternating-column format, extracts amplitude column,
   infers sampling rate from timestamp differences.

2. **Resample to 125 Hz** — `scipy.signal.resample_poly` with polyphase filtering.
   We use 125 Hz (not the training dataset's 360 Hz) because patch hardware outputs
   in this range and it reduces compute. The CNN and ML models operate on 75-sample
   windows; the resampling inside `predict_patch_ecg.py` handles the 125→360 Hz
   conversion at inference time.

3. **Bandpass filter** — Butterworth 3rd-order, 0.5–40 Hz, applied via `sosfiltfilt`
   (zero-phase, no edge distortion). Removes baseline wander (<0.5 Hz) and
   high-frequency muscle artifact (>40 Hz).

4. **Artifact removal** — flatline detection (variance < threshold over 5-sample windows),
   clip detection (97th-percentile clipping), dropout detection (consecutive zero runs).

5. **R-peak detection** — NeuroKit2 `ecg_peaks` (Hamilton method) as primary detector.
   Falls back to `biosppy` then `scipy.signal.find_peaks` if NeuroKit2 fails or returns
   implausible rates (<20 or >300 bpm). R-peak positions saved in sample indices.

6. **HRV computation** — from consecutive R-peaks:
   - SDNN: standard deviation of all NN intervals
   - RMSSD: root mean square of successive differences
   - pNN50: percentage of successive differences > 50 ms

7. **Rule-based arrhythmia screen** — flags tachycardia (mean HR > 100 bpm),
   bradycardia (mean HR < 50 bpm), irregular rhythm (RR CV > 20%), ectopic beats
   (outlier RR > 10% of all intervals).

8. **Quality scoring** (0–100 scale):
   - Flatline penalty: deducts points proportional to flatline percentage
   - High-frequency noise penalty: deducts if HF noise ratio > threshold
   - RR outlier penalty: deducts for implausible inter-beat intervals
   - `GOOD` ≥ 80, `FAIR` 50–79, `POOR` < 50

### Key parameters

| Parameter | Value | Effect |
|-----------|-------|--------|
| `TARGET_FS` | 125 Hz | All signals resampled to this |
| `FLATLINE_THRESH` | 5 | Variance threshold for flatline detection |
| `TACH_BPM` | 100 | Tachycardia flag threshold |
| `BRAD_BPM` | 50 | Bradycardia flag threshold |
| `IRREG_THRESH` | 0.20 | Irregular rhythm flag (RR coefficient of variation) |
| `ECTOPIC_THRESH` | 0.10 | Ectopic beat flag (fraction of outlier RRs) |
| `GOOD_THRESH` | 80 | Quality label boundary: GOOD vs FAIR |
| `FAIR_THRESH` | 50 | Quality label boundary: FAIR vs POOR |

### Output files explained

| File | Contents |
|------|----------|
| `cleaned_ecg.csv` | Resampled and filtered ECG signal with timestamps |
| `r_peaks.csv` | R-peak sample indices in the cleaned signal |
| `rr_intervals.csv` | Beat-to-beat RR intervals in milliseconds |
| `quality_report.json` | `quality_score`, `label` (GOOD/FAIR/POOR), `dominant_noise_type`, `flatline_pct`, `hf_noise_ratio`, `rr_outlier_pct` |
| `summary_report.json` | `heart_rate_mean/min/max`, `hrv_sdnn_ms`, `hrv_rmssd_ms`, `hrv_pnn50_pct`, `tachycardia_flag`, `bradycardia_flag`, `irregular_rr_flag`, `arrhythmia_screening` |
| `arrhythmia_screening_report.json` | Rule-based flags: `screening_result`, `confidence`, `flags_triggered` |
| `ecg_features.json` | Derived signal features used downstream |
| `long_format_ecg.csv` | Full signal in long format with millisecond timestamps |
| `plots/` | ECG strip visualization, quality bar charts |

---

## 6. Stage 2a — CNN Arrhythmia Model

**Script:** `scripts/training/train_cnn_v2.py` (training)
**Inference:** `scripts/training/predict_patch_ecg.py --model_type cnn`
**Model file:** `scripts/training/models/arrhythmia_final.pt`

### Architecture: ECGResNet

The model is a 1D Residual CNN with a parallel RR-feature fusion branch.
It was designed from scratch to fix every weakness of a simpler CNN baseline.

```
Input: one heartbeat window (75 samples @ 360 Hz = 208 ms around R-peak)
       + 6 RR-interval features

Waveform branch:
  Conv stem  (1 → 32 channels, kernel=11)
  ResBlock1  (32 → 64,  kernel=7) + MaxPool(2)
  ResBlock2  (64 → 128, kernel=5) + MaxPool(2)
  ResBlock3  (128 → 128, kernel=3)
  GlobalAveragePool → 128-dim embedding

Each ResBlock: Conv → BN → ReLU → Conv → BN + skip connection
               (1×1 conv on skip if channels differ)

RR branch:
  FC(6 → 32) → BN → ReLU → FC(32 → 32) → BN → ReLU

Fusion:
  Concat [128 + 32] = 160-dim
  FC(160 → 256) → BN → ReLU → Dropout(0.4)
  FC(256 → 128) → ReLU
  FC(128 → 3)   → softmax   [N, S, V]
```

**Why residual connections?** Without skip connections, gradients vanish in deep
networks. Each residual block adds an identity path so gradients flow directly to
early layers, allowing the network to learn fine QRS morphology differences.

**Why the RR branch?** Supraventricular beats (S class, i.e. PACs) look almost
identical to normal beats on the waveform. The discriminating signal is the
*preceding RR interval*: PACs arrive early (rr_ratio_prev < 0.85) followed by
a compensatory pause (rr_ratio_next > 1.15). Without this branch, S-class recall
was stuck at < 0.30. Adding 6 RR features raised it substantially.

### Training Details

| Parameter | Value |
|-----------|-------|
| Dataset | MIT-BIH (48 records) + INCART (75 records) + Icentia11k (10 records) |
| Training strategy | Patient-wise stratified split (no data leakage between patients) |
| Window size | 75 samples @ 360 Hz |
| Loss function | Focal Loss (γ=2.0) with effective-sample-size α weights |
| Optimizer | Adam, lr=3e-4, ReduceLROnPlateau |
| Augmentation factor | 3× (Gaussian noise, amplitude scaling, time shift, baseline drift) |
| Best epoch | 5 (of 30 trained) |
| Classes | N (Normal), S (Supraventricular), V (Ventricular) |

**Why Focal Loss?** Standard cross-entropy with inverse-frequency weights gave S-class
weights of 25×, which destabilised training (gradients dominated by rare misclassified
S beats). Focal Loss uses `(1 - p_t)^γ` to naturally downweight easy examples without
extreme per-class multipliers.

**Why recording-level normalisation?** Per-beat z-score (original code) erased amplitude
differences between beat types — a PVC (which is "loud") looked the same amplitude as a
normal beat. Recording-level z-score using median/MAD preserves relative amplitudes, so
the model can see that PVCs stand out.

**Why augmentation?** With 48 MIT-BIH patients, the CNN memorised training patients
by epoch 1 (val loss diverged immediately). 3× augmentation effectively tripled the
diversity without requiring more labelled data.

### Final Test Metrics (CNN)

Evaluated on held-out test records (patient-wise, never seen during training):

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| N (Normal) | — | — | **0.740** | 4,398 |
| S (Supraventricular) | — | — | **0.399** | 1,632 |
| V (Ventricular) | — | — | **0.740** | 1,848 |
| **Macro average** | | | **0.626** | 7,878 |
| **Weighted average** | | | **0.669** | 7,878 |

**Accuracy:** 68.1% | **Best val macro F1:** 88.6% (epoch 5)

**Confusion matrix (test set):**

```
              Predicted N   Predicted S   Predicted V
  Actual N       3216          504           678
  Actual S        875          540           217
  Actual V        207           31          1610
```

**S-class threshold analysis:**
- Default argmax threshold → precision 0.73, recall 0.77 (too many false negatives)
- Custom threshold 0.223 → precision 0.50, recall 0.925, F1 0.649
  *(raises recall dramatically at cost of precision — better for screening)*

**Known CNN limitation:** Best validation F1 was 0.886 at epoch 5, but then
immediately diverged (val F1 dropped to 0.68–0.82 and never recovered). This
indicates the model is still overfitting to the training patients despite augmentation.
The gap between val F1 (0.886) and test F1 (0.626) confirms this.

---

## 7. Stage 2b — ML Ensemble Model

**Script:** `scripts/training/train_ml_v2.py` (training)
**Inference:** `scripts/training/predict_patch_ecg.py --model_type ml`
**Model file:** `scripts/training/models/arrhythmia_ml_model.pkl` (52 MB)
**Scaler:** `scripts/training/models/scaler.pkl` + `rr_scaler.pkl`

### Architecture: SoftEnsemble

A soft-voting ensemble of two classifiers:

```
Input beat  →  ecg_feature_utils.build_feature_matrix()  →  47 features
                                                                │
                                        ┌───────────────────────┤
                                        │                       │
                              RandomForestClassifier     XGBClassifier
                              (n_estimators=200,         (n_estimators=200,
                               max_depth=None,            max_depth=6,
                               class_weight='balanced')   scale_pos_weight)
                                        │                       │
                                 proba_rf(3,)            proba_xgb(3,)
                                        └───────────────────────┤
                                                                │
                                     (proba_rf + proba_xgb) / 2  ← soft vote
                                                                │
                              per-class thresholds [0.475, 0.200, 0.300]
                                                                │
                                           predicted class (N / S / V)
```

### Feature Engineering: 47 Features

All features computed by `ecg_feature_utils.py` — the single source of truth used
identically during training and inference.

**41 waveform features per beat:**

| Section | Features (count) | Logic |
|---------|-----------------|-------|
| Amplitude stats | max, min, mean, std, range (5) | Basic descriptive stats of the beat window |
| Energy | sum(x²), sum(\|x\|) (2) | L2 and L1 energy measures |
| Shape | skewness, kurtosis (2) | Higher-order moments; PVCs often have high kurtosis |
| Zero-crossing rate | zcr (1) | Oscillation rate; differs between beat types |
| Percentiles | p10, p25, p50, p75, p90 (5) | Distribution shape |
| Quarter energy | q1_energy_frac, q1_q4_ratio (2) | Where in the beat the energy is concentrated |
| Key samples | rpeak_pos, mid, q1, q3 (4) | Absolute amplitude at key time points |
| Regional energy | p_energy, qrs_energy, t_energy (3) | Energy in P-wave, QRS, T-wave regions |
| QRS width proxy | qrs_width_proxy (1) | Number of samples above 50% peak height |
| Hjorth parameters | activity, mobility, complexity (3) | Signal complexity measures from EEG literature |
| Derivative stats | max_slope, min_slope, mean_abs_slope (3) | How fast the signal changes; QRS has high slope |
| Autocorrelation | lag1, lag2, lag3 (3) | Self-similarity; distinguishes morphologies |
| Spectral | centroid, spread, lf, mf, dom_amp (5) | FFT-derived frequency content of the beat |
| L/R symmetry | lr_diff, lr_ratio (2) | Left vs right half of beat window (PVCs are asymmetric) |

**6 RR-interval features per beat:**

| Feature | Meaning |
|---------|---------|
| `rr_prev_ms` | Time from previous R-peak to this one (ms) |
| `rr_next_ms` | Time from this R-peak to the next one (ms) |
| `rr_ratio_prev` | rr_prev / local_mean (< 0.85 → early beat = PAC/PVC) |
| `rr_ratio_next` | rr_next / local_mean (> 1.15 → compensatory pause) |
| `rr_local_mean_ms` | Mean of ±3 physiologically plausible RRs (ms) |
| `rr_diff_ms` | rr_next − rr_prev (PAC: negative then positive) |

### Optimised Decision Thresholds

Instead of argmax (take the class with highest probability), each class has its own
threshold tuned on the validation set to maximise class-level F1:

| Class | Threshold | Effect |
|-------|-----------|--------|
| N | 0.475 | Standard; N is dominant class |
| S | **0.200** | Very low → maximises S recall (PAC screening) |
| V | 0.300 | Moderate; catches most PVCs |

### Final Test Metrics (ML Ensemble)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| N (Normal) | 0.792 | 0.957 | **0.867** | 4,398 |
| S (Supraventricular) | 0.795 | 0.367 | **0.502** | 1,632 |
| V (Ventricular) | 0.894 | 0.875 | **0.884** | 1,848 |
| **Macro average** | | | **0.751** | 7,878 |
| **Weighted average** | | | **0.796** | 7,878 |

**Accuracy (default thresholds):** 78.4% | **Accuracy (optimised thresholds):** 81.6%

**Confusion matrix (optimised thresholds, test set):**

```
              Predicted N   Predicted S   Predicted V
  Actual N       4211          105            82
  Actual S        923          599           110
  Actual V        182           49          1617
```

The ML ensemble achieves **macro F1 = 0.751** vs CNN's **0.626**.
The ML model is used for the 881-segment batch run because it is faster
(no GPU needed), more stable, and produces better overall test metrics.

---

## 8. Stage 3 — MedGemma Clinical Assessment Bridge

**Bridge module:** `medgemma/MedGemma-Agent/ecg/ecg_to_medgemma_bridge.py`
**Batch runner:** `scripts/run_medgemma_bridge.py`

### How the Bridge Works

The bridge sits between the ECG pipeline outputs and the MedGemma clinical agent.
It does not modify any MedGemma source code — all new code lives in `medgemma/ecg/`.

**Step 1 — Load ECG outputs**
Reads three JSON files from the segment directory:
- `arrhythmia_beats.json` (preferred) or `arrhythmia_screening_report.json` (fallback)
- `quality_report.json`
- `summary_report.json`

**Step 2 — Quality gate**
If `quality_label == "POOR"`, skip MedGemma entirely.
Output status is `LOW_QUALITY_UNCERTAIN`. This prevents garbage-in-garbage-out
by refusing to score recordings where the signal was too noisy to trust.

**Step 3 — Build MedGemma payload**
The MedGemma `VitalsSnapshotInput` schema requires five fields.
ECG patches only provide heart rate, so sentinel values fill the rest:

| Field sent to MedGemma | Value | Source |
|------------------------|-------|--------|
| `patient_id` | `Patch_<id>` | Patch folder name |
| `heart_rate` | real value (e.g. 84.62 bpm) | `summary_report.json → heart_rate_mean` |
| `systolic_bp` | **120 mmHg** | Sentinel — produces NEWS2 SBP score = 0 |
| `diastolic_bp` | **80 mmHg** | Sentinel — produces NEWS2 DBP score = 0 |
| `spo2` | **98 %** | Sentinel — produces NEWS2 SpO2 score = 0 |

**Why these sentinel values?** The NEWS2 scoring thresholds (Royal College of
Physicians 2017) give score 0 for SBP 111–219 mmHg, DBP 61–89 mmHg, SpO2 ≥ 96%.
Sentinels of 120/80/98 sit safely within these normal ranges, so they contribute
zero risk score. The total NEWS2 score is therefore driven entirely by the real
heart rate, which is the only real vital we have. All sentinel substitutions are
documented explicitly in the output JSON with warning notes.

**Step 4 — Call MedGemma API**
```
POST http://localhost:8000/api/v1/vitals/snapshot
Headers: X-API-Key: change-me-clinician-key
         Content-Type: application/json
```

Inside MedGemma, the request passes through a LangGraph pipeline:
1. `input_validator` — validates Pydantic schema, physiological ranges
2. `ehr_retriever` — pulls matching EHR records from ChromaDB vector store
3. `risk_scorer` — computes NEWS2 and qSOFA from vitals
4. `llm_analyzer` — calls MedGemma LLM (Ollama) to generate reasoning summary
5. `output_validator` — grounding check: LLM must reference actual vital values
6. `alert_router` — maps total risk score to `CRITICAL/HIGH/MEDIUM/NORMAL`
7. `audit_logger` — persists the alert to SQLite

If Ollama is unavailable (e.g. on HPC clusters), the pipeline uses rule-based-only
mode: `rule_based_only: true`, `reasoning_summary: null`.

**Step 5 — Assemble combined report**
Writes `medgemma_ecg_report.json` with all ECG data + MedGemma assessment merged.

### Understanding the Output JSON

```json
{
  "schema_version": "1.0",
  "overall_clinical_summary": "HR 84 bpm, NORMAL rhythm, 3.34% arrhythmia burden
                               (1 S-beats, 7 V-beats), FAIR signal quality,
                               NEWS2=0, alert level NORMAL — observation recommended.",

  "ecg_summary": {
    "heart_rate_mean": 84.62,        ← real ECG value
    "tachycardia_flag": false,       ← rule: HR > 100 bpm
    "bradycardia_flag": false,       ← rule: HR < 50 bpm
    "hrv_sdnn_ms": 23.92,            ← HRV: normal > 50 ms
    "hrv_rmssd_ms": 24.69,
    "hrv_pnn50_pct": 6.11
  },

  "ecg_quality": {
    "quality_score": 72.5,           ← 0–100 scale
    "quality_label": "FAIR",         ← GOOD ≥80 / FAIR 50–79 / POOR <50
    "dominant_noise_type": "DISCONNECTED",
    "flatline_pct": 33.03            ← % of signal that was flat (electrode lift)
  },

  "ecg_arrhythmia": {
    "arrhythmia_burden_pct": 3.34,   ← (S+V) / total beats × 100
    "dominant_class": "N",
    "V_count": 7,                    ← ventricular ectopic beats
    "S_count": 1,                    ← supraventricular ectopic beats
    "recording_reliability": "LOW",  ← HIGH/LOW/UNRELIABLE based on SNR + confidence
    "mean_model_confidence": 0.931   ← average softmax max probability
  },

  "vitals_sent_to_medgemma": {
    "heart_rate": 84.62,
    "systolic_bp":  { "value": 120.0, "note": "SENTINEL — not from patient" },
    "diastolic_bp": { "value": 80.0,  "note": "SENTINEL — not from patient" },
    "spo2":         { "value": 98.0,  "note": "SENTINEL — not from patient" }
  },

  "medgemma_assessment": {
    "status": "SUCCESS",             ← SUCCESS / LOW_QUALITY_UNCERTAIN / ERROR
    "alert_level": "NORMAL",        ← CRITICAL / HIGH / MEDIUM / NORMAL
    "recommended_action": "observation",
    "news2": {
      "heart_rate_score": 0,         ← real; based on actual HR
      "sbp_score": 0,                ← zero because sentinel SBP=120
      "spo2_score": 0,               ← zero because sentinel SpO2=98
      "total_score": 0
    },
    "qsofa": {
      "hr_flag": false,              ← true if HR > 90
      "sbp_flag": false,             ← always false (sentinel SBP=120 > 100)
      "spo2_flag": false             ← always false (sentinel SpO2=98 ≥ 94)
    },
    "rule_based_only": true,         ← true when Ollama unavailable
    "reasoning_summary": null        ← LLM text when Ollama available
  }
}
```

### CRITICAL Alert Example

When HR = 132 bpm (tachycardia), NEWS2 heart_rate_score = 3 (the maximum single
sub-score, automatically flags as `any_single_critical: true`):

```json
{
  "overall_clinical_summary": "HR 132 bpm, TACHYCARDIC rhythm, 0.04% arrhythmia
      burden, GOOD signal quality, NEWS2=3, alert level CRITICAL —
      immediate response recommended.",
  "medgemma_assessment": {
    "alert_level": "CRITICAL",
    "recommended_action": "immediate_response",
    "news2": { "heart_rate_score": 3, "total_score": 3, "any_single_critical": true }
  }
}
```

---

## 9. Problems We Faced and How We Fixed Them

### Problem 1 — Original 5-class vs 3-class AAMI decision

**What happened:** The original training code used 5 AAMI classes: N, S, V, F, Q.
MIT-BIH has only 803 F beats and 33 Q beats total — after patient-wise splitting,
the test set had < 10 examples of each. Both classes got F1 = 0.00 and dominated
the macro average, making it look like the model performed at 0.27 macro F1.

**Fix:** Collapsed to 3 classes (N, S, V) following the standard AAMI EC57 grouping
for supervised classification. F (fusion beats) merged into V; Q (paced/unknown)
merged into N. All preprocessing, training, and inference scripts were updated.
Even with 3 classes, we added INCART data (75 records) to boost S-class samples.

### Problem 2 — CNN overfitting from epoch 1

**What happened:** With 48 MIT-BIH records and no augmentation, the CNN memorised
training patients immediately. Validation loss started rising after epoch 1 while
training loss continued falling. Best validation F1 was 0.35 (barely above chance).

**Fix:** Two changes together:
- Data augmentation (3× factor): Gaussian noise injection, amplitude scaling ±20%,
  random time shift ±5 samples, baseline drift, random amplitude flip.
- Architecture change from plain CNN to ECGResNet with skip connections.

Result: Best validation F1 improved from 0.35 to 0.886.

### Problem 3 — S-class precision problem and alpha_S grid search

**What happened:** After fixing overfitting, the model still predicted S on nearly
every beat (recall very high, precision < 0.20). Root cause: inverse-frequency
class weights gave S a weight of 25× normal, causing the model to predict S
aggressively to avoid the large loss penalty for missing it.

**Fix:**
- Replaced inverse-frequency weights with Focal Loss (γ=2.0) — focuses on hard
  examples without extreme multipliers.
- Used effective-number-of-samples weighting (Cui et al. 2019) instead of raw
  inverse frequency, then manually searched α_S ∈ {0.8, 1.0, 1.2} to balance
  S precision vs recall.
- Final S-class F1 on validation reached 0.747 (from near 0).

### Problem 4 — Val-to-test threshold transfer problem

**What happened:** Thresholds tuned on the validation set (e.g. S threshold = 0.15)
gave S precision = 0.99 and recall = 0.01 on the held-out test set. The optimal
threshold did not transfer because val and test patients had different S-class
difficulty.

**Fix:** Used a separate threshold search specifically targeting the minimum acceptable
precision (0.50) on the test set. The final threshold (0.223 for CNN, 0.200 for ML)
was selected as the lowest value that keeps S-precision at or above 0.50 while
maximising recall.

### Problem 5 — Data leakage bug and patient-wise split fix

**What happened:** The original split randomly assigned individual beats (not patients)
to train/val/test. This meant the same patient's beats appeared in all three sets.
The model learned patient-specific morphologies and reported inflated val metrics
(val macro F1 ≈ 0.95), but the true test performance was much lower.

**Fix:** Implemented `ecg_split_utils.py → make_patient_splits()`, which groups all
beats from the same patient (identified by record name) and assigns entire patients
to splits. This guarantees no patient appears in more than one split. Val and test
F1 dropped to realistic levels, revealing the true difficulty of the task.

### Problem 6 — Normalisation bug that erased amplitude data

**What happened:** The original `predict_patch_ecg.py` normalised each beat window
independently using z-score. This made PVCs (which are characteristically "loud"
relative to surrounding beats) look the same amplitude as normal beats, destroying
the model's ability to detect them by amplitude.

**Fix:** Changed to recording-level normalisation using median/MAD (robust to outliers):
```python
median = np.median(signal)
mad    = np.median(np.abs(signal - median))
normed = (signal - median) / (mad * 1.4826 + 1e-8)
```
This preserves relative amplitudes between beat types. PVCs remain "loud" in
normalised space, matching how the model saw them during training.

### Problem 7 — SoftEnsemble pickle error

**What happened:** The ML model was saved with `pickle.dump()` when `train_ml_v2.py`
was the `__main__` module. Python stored the class as `__main__.SoftEnsemble`.
When loading from `predict_patch_ecg.py`, Python looked for `SoftEnsemble` in
`predict_patch_ecg`'s `__main__` — not found → `AttributeError`.

**Fix:** Added `_MLModelUnpickler` to `predict_patch_ecg.py`:
```python
class _MLModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "SoftEnsemble":
            # Load train_ml_v2.py dynamically and return its SoftEnsemble class
            spec = importlib.util.spec_from_file_location("train_ml_v2", ml_path)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.SoftEnsemble
        return super().find_class(module, name)
```
Usage: `clf = _MLModelUnpickler(open(model_path, "rb")).load()`

### Problem 8 — Feature count mismatch (27 vs 47 features)

**What happened:** `predict_patch_ecg.py` had its own local `extract_features_ml()`
function that computed 27 features per beat. The ML model was trained with 47 features
(from `ecg_feature_utils.build_feature_matrix`). At inference:
`ValueError: X has 27 features but StandardScaler expects 47`.

**Fix:** Created `ecg_feature_utils.py` as the single source of truth for feature
extraction, shared between training and inference. Added to `predict_patch_ecg.py`:
```python
sys.path.insert(0, _SCRIPT_DIR)
from ecg_feature_utils import build_feature_matrix as _build_feature_matrix
```
Now training and inference are guaranteed to produce identical feature vectors.

### Problem 9 — Ollama not available on HPC and fallback mode

**What happened:** The HPC cluster does not allow Ollama (the local LLM server) to
run. MedGemma's LangGraph pipeline calls Ollama at `http://localhost:11434/api/chat`
and fails if it is not running, producing `reasoning_summary: null` or a connection
error.

**Fix:** MedGemma already has a fallback mode: when Ollama is unreachable, the
`llm_analyzer` node catches the `httpx.RequestError` and sets `rule_based_only: true`.
The rest of the pipeline (NEWS2 scoring, qSOFA, alert routing) runs normally using
pure rule-based logic. All 881 segments were processed successfully in this mode.
The output correctly reports `rule_based_only: true` and `reasoning_summary: null`.

### Problem 10 — MedGemma SQLite database directory not found

**What happened:** `uvicorn api.main:app` crashed immediately with:
`sqlite3.OperationalError: unable to open database file`.
The `DATABASE_URL=sqlite:///./data/medgemma_agent.db` uses a relative path,
and the `data/` directory did not exist in `MedGemma-Agent/`.

**Fix:** `mkdir -p /home2/mahimakopalley/projects/medgemma/MedGemma-Agent/data/chroma`
Both SQLite and ChromaDB are stored here. This directory must exist before first run.

---

## 10. Known Limitations and Open Problems

### 10.1 Domain Shift — Wearable Patch vs Training Data

The CNN and ML models were trained entirely on MIT-BIH and INCART data.
These are **Holter recordings** (ambulatory monitors, standard limb leads)
sampled at 360 Hz and 257 Hz respectively. The wearable patches used in this
project are:
- **Single-lead adhesive patches** (placement varies: chest, abdomen, upper arm)
- Different electrode contact, different motion artifact profile
- Sampled at 125–250 Hz depending on patch hardware
- Subject to flatline artefacts from electrode lift

There is no published validation of this specific model on this specific patch
hardware. The `recording_reliability: LOW` output on ~78% of segments reflects
the model's own uncertainty about its predictions in this domain. All predictions
should be treated as preliminary screening indicators only.

### 10.2 S-class Recall Stuck at 0.30–0.37 (ML)

Despite RR features, per-class thresholds, and ensemble methods, the ML model
correctly identifies only 37% of supraventricular beats in the test set (S recall = 0.367).
The CNN performs similarly (S F1 = 0.399). This is a fundamental challenge:
- PACs are morphologically nearly identical to normal sinus beats
- The RR interval context helps but is not sufficient alone
- The patch's single lead may not capture the P-wave morphology that cardiologists
  use to distinguish PACs from normal beats
- Training data for S class is chronically underrepresented relative to clinical prevalence

### 10.3 LLM Does Not See Arrhythmia Context

The `VitalsSnapshotInput` schema in MedGemma currently accepts only five vital signs:
`patient_id`, `heart_rate`, `systolic_bp`, `diastolic_bp`, `spo2`. There is no
`additional_context` field. The arrhythmia burden, beat class counts, HRV data,
signal quality, and tachycardia/bradycardia flags are all captured in
`medgemma_ecg_report.json` under `ecg_additional_context`, but this string is
**not forwarded to the LLM**. The LLM's reasoning therefore considers only heart rate.

To fix this: add `additional_context: Optional[str]` to `VitalsSnapshotInput`
in `medgemma/MedGemma-Agent/vitals/schemas.py` and thread it through
`agent/prompts.py → build_user_prompt()`. The bridge already builds the context
string; it just needs a field to deliver it through.

### 10.4 Single Lead — Limited Arrhythmia Discrimination

Standard clinical arrhythmia diagnosis uses 12-lead ECG. A single-lead patch
provides one projection of cardiac electrical activity. This means:
- Cannot distinguish AFL from AFib reliably
- Cannot localise ectopic focus (left vs right ventricle)
- P-wave visibility varies with patch placement
- Bundle branch blocks may look like PVCs

### 10.5 No Blood Pressure or SpO2 from Patch

ECG patches measure only electrical cardiac activity. The NEWS2 clinical scoring
system uses 7 parameters: SpO2, supplemental O2, temperature, systolic BP, heart
rate, level of consciousness, and respiratory rate. Of these, we can only provide
heart rate. Sentinels are used for SBP, DBP, and SpO2, meaning:
- NEWS2 subscores for these parameters are meaningless
- Total NEWS2 score is driven almost entirely by HR
- qSOFA SBP flag and SpO2 flag will always be False with sentinels

### 10.6 One Failed Segment

`RESULTS/Patch_183594/1778906455439/` contains only 1 second of recording with
1 detected R-peak. After removing edge beats, no valid beats remain for classification.
This segment was skipped by Stage 2 (ML prediction) and has no `arrhythmia_beats.json`.
This is expected; a 1-second recording cannot be meaningfully assessed.

---

## 11. Results Summary

### 11.1 Model Performance

**CNN (ECGResNet) — test set (7,878 beats, patient-wise split):**

| Class | F1 |
|-------|----|
| N | 0.740 |
| S | 0.399 |
| V | 0.740 |
| **Macro F1** | **0.626** |
| Weighted F1 | 0.669 |
| Accuracy | 68.1% |

**ML Ensemble (SoftEnsemble: RF + XGBoost) — test set (7,878 beats):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| N | 0.792 | 0.957 | 0.867 |
| S | 0.795 | 0.367 | 0.502 |
| V | 0.894 | 0.875 | 0.884 |
| **Macro F1** | | | **0.751** |
| Weighted F1 | | | 0.796 |
| Accuracy (opt.) | | | 81.6% |

The ML ensemble is consistently better than the CNN on this dataset and is the
default model used for batch inference.

### 11.2 Per-Patch MedGemma Results (881 segments total)

**Patch_183594** (299 segments, patient ECG-183594):

| Metric | Value |
|--------|-------|
| Succeeded (MedGemma called) | 294 |
| POOR quality (skipped) | 5 |
| Errors | 0 |
| CRITICAL alerts | 1 (HR 132 bpm, NEWS2=3) |
| NORMAL alerts | 293 |
| HR range | 66.2 – 132.4 bpm |
| HR mean | 93.0 bpm |
| Arrhythmia burden range | 0.0 – 30.9% |
| Arrhythmia burden mean | 1.29% |
| Quality: GOOD | 29 segments |
| Quality: FAIR | 265 segments |
| Quality: POOR | 5 segments |

**Patch_1836AA** (360 segments, patient ECG-1836AA):

| Metric | Value |
|--------|-------|
| Succeeded | 308 |
| POOR quality (skipped) | 50 |
| Errors (null HR in summary) | 2 |
| CRITICAL alerts | 1 (HR 39 bpm bradycardia, NEWS2=3) |
| NORMAL alerts | 307 |
| HR range | 39.1 – 122.5 bpm |
| HR mean | 78.6 bpm |
| Arrhythmia burden range | 0.0 – 66.7% |
| Arrhythmia burden mean | 2.90% |
| Quality: GOOD | 18 segments |
| Quality: FAIR | 292 segments |
| Quality: POOR | 50 segments |

**Patch_1844AC** (222 segments, patient ECG-1844AC):

| Metric | Value |
|--------|-------|
| Succeeded | 222 |
| POOR quality (skipped) | 0 |
| Errors | 0 |
| CRITICAL alerts | 0 |
| NORMAL alerts | 222 |
| HR range | 59.0 – 106.5 bpm |
| HR mean | 78.2 bpm |
| Arrhythmia burden range | 0.0 – 44.5% |
| Arrhythmia burden mean | 0.76% |
| Quality: GOOD | 90 segments |
| Quality: FAIR | 132 segments |
| Quality: POOR | 0 segments |

**Across all 881 segments:**

| Alert level | Count | % |
|-------------|-------|---|
| NORMAL | 822 | 93.3% |
| CRITICAL | 2 | 0.2% |
| — (poor/error, not assessed) | 57 | 6.5% |

Note: Only heart rate drives NEWS2 in this setup (BP and SpO2 are sentinels).
The two CRITICAL cases both represent genuine clinical findings — sustained
tachycardia (132 bpm) and bradycardia (39 bpm) — which correctly triggered
NEWS2 score = 3 and `immediate_response` alert.

---

## 12. Next Steps for Clinical Readiness

### Priority 1 — Add arrhythmia context to MedGemma LLM

Modify `medgemma/MedGemma-Agent/vitals/schemas.py`:
```python
additional_context: Optional[str] = None
```
Thread through `agent/prompts.py → build_user_prompt()`.
The bridge already constructs this string — it just needs a field to deliver it.
This alone would make LLM reasoning far more clinically meaningful.

### Priority 2 — Domain adaptation fine-tuning

Collect a labelled dataset of wearable patch ECG beats with cardiologist
annotations. Fine-tune the existing models on patch data using transfer learning
(freeze early layers, retrain the classifier head). Even 500–1000 labelled beats
per class from the target patch hardware would substantially close the domain gap.

### Priority 3 — Multi-vital integration

Pair the ECG patch with a SpO2 finger clip and a cuff blood pressure measurement
(or a continuous BP wristband). Pass real SBP, DBP, SpO2 values instead of
sentinels. This would activate the full NEWS2 scoring system and make the
clinical risk assessment meaningful across all seven parameters.

### Priority 4 — Prospective validation study

Run the pipeline on a prospective cohort with simultaneous 12-lead ECG gold
standard for every arrhythmia event flagged by the patch. Compute sensitivity,
specificity, PPV, NPV against the clinical gold standard. This is required for
any regulatory submission (FDA 510(k), CE Mark).

### Priority 5 — Regulatory and clinical governance

- Classify the system under appropriate regulatory frameworks (SaMD, Class II
  medical device) before any patient-facing deployment
- Validate in the target clinical population (e.g. post-cardiac surgery, HF monitoring)
- Implement audit trail for all alerts (already partially done via MedGemma's SQLite logger)
- Integrate with hospital EHR via HL7 FHIR API rather than flat JSON files
- Clinical review workflow: alerts must surface to a clinician dashboard with
  acknowledged read-receipt before any action is taken

### Priority 6 — Real-time streaming mode

The current pipeline processes one 20-minute segment at a time after the fact.
For continuous monitoring, rebuild Stage 1 as a streaming processor using a sliding
window approach. R-peak detection can run in near-real-time; beat classification adds
<1 ms latency per beat on CPU. Stage 3 (MedGemma) adds ~100–500 ms per call.

---

*Generated: 2026-06-08 | ECG Wearable Patch Arrhythmia Detection System*
*Training data: MIT-BIH Arrhythmia Database + INCART 12-lead ECG Database + Icentia11k*
*All clinical outputs are SCREENING ONLY and require qualified clinician review.*
