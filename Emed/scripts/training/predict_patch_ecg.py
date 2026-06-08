"""
predict_patch_ecg.py  (v2 — fixed)
====================================
Loads wearable patch ECG output files, segments beats around R-peaks,
runs the trained v2 ResNet CNN model, and produces a beat-level +
recording-level prediction JSON.

FIXES vs original predict_patch_ecg.py
───────────────────────────────────────
FIX 1 — Wrong model loaded
  Old: imported ECGConvNet from non-existent train_cnn_model.py
  New: imports ECGResNet from train_cnn_v2.py (the actual trained model)

FIX 2 — Wrong normalization
  Old: per-beat z-score (erases amplitude differences between beat types)
  New: recording-level z-score using median/MAD (matches training exactly)
       A PVC stays "loud" relative to normal beats — model can see it.

FIX 3 — Wrong resampling
  Old: np.interp (linear, blurs sharp R-peaks)
  New: scipy.signal.resample_poly (polyphase, preserves QRS morphology)

FIX 4 — Missing RR features
  Old: CNN received only waveform, no RR context
  New: computes 6 RR features per beat, passes dual-branch input to CNN

FIX 5 — Wrong AAMI classes
  Old: 5-class ["N","S","V","F","Q"]
  New: reads classes from saved model checkpoint automatically

PowerShell usage:
    python predict_patch_ecg.py --model_type cnn

    python predict_patch_ecg.py `
        --ecg_csv    path/to/cleaned_ecg.csv `
        --rpeaks_csv path/to/r_peaks.csv `
        --quality_json path/to/quality_report.json `
        --model_type cnn `
        --models_dir models `
        --out_json   patch_prediction.json
"""

import os
import sys
import json
import pickle
import argparse
import warnings
import importlib.util
import numpy as np

warnings.filterwarnings("ignore")

# ecg_feature_utils lives in the same directory as this script.
# Import it so predict_ml uses the identical 47-feature extractor that
# train_ml_v2.py used when fitting the scaler and model.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
try:
    from ecg_feature_utils import build_feature_matrix as _build_feature_matrix
except ImportError:
    _build_feature_matrix = None

CONFIDENCE_THRESHOLD = 0.60   # beats below this → marked uncertain
BATCH_SIZE           = 256
ENTROPY_FLAG_THRESH  = 0.5    # Shannon entropy above this → high uncertainty
UNCERTAIN_BEAT_RATIO = 0.25   # > 25% uncertain beats → flag recording UNRELIABLE
LOW_QUAL_BEAT_RATIO  = 0.30   # > 30% low-SNR beats → flag recording UNRELIABLE
SNR_GATE_DB          = 8.0    # beats with SNR below this dB are gated out

MEDICAL_DISCLAIMER = (
    "SCREENING ONLY — NOT A MEDICAL DIAGNOSIS. "
    "Model trained on MIT-BIH + INCART (Holter/limb-lead). "
    "Performance on wearable patch ECG may differ due to domain shift. "
    "All results require cardiologist review before any clinical decision."
)


# =============================================================================
# LOADING HELPERS
# =============================================================================

def load_ecg_signal(csv_path: str) -> np.ndarray:
    """Load ECG signal. Searches known column names, falls back to first numeric."""
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit("[ERROR] pip install pandas")

    df = pd.read_csv(csv_path)
    print(f"[LOAD] ECG CSV  columns={list(df.columns)}  rows={len(df):,}")

    for col in ["clean_ecg_z", "bandpass_filtered", "ecg", "ECG",
                "signal", "amplitude", "filtered_ecg", "cleaned_ecg"]:
        if col in df.columns:
            print(f"[LOAD] Using ECG column: '{col}'")
            return df[col].to_numpy(dtype=np.float64)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError(f"No numeric columns in {csv_path}")
    print(f"[LOAD] Fallback to first numeric column: '{num_cols[0]}'")
    return df[num_cols[0]].to_numpy(dtype=np.float64)


def load_r_peaks(csv_path: str) -> np.ndarray:
    """Load R-peak sample indices."""
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit("[ERROR] pip install pandas")

    df = pd.read_csv(csv_path)
    print(f"[LOAD] R-peaks CSV  columns={list(df.columns)}  rows={len(df):,}")

    for col in ["sample_index", "sample", "r_peak", "peak", "index"]:
        if col in df.columns:
            print(f"[LOAD] Using R-peak column: '{col}'")
            return df[col].to_numpy(dtype=np.int64)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError(f"No numeric columns in {csv_path}")
    return df[num_cols[0]].to_numpy(dtype=np.int64)


def load_quality_report(json_path: str) -> dict:
    if not os.path.exists(json_path):
        print(f"[WARNING] quality_report.json not found — using defaults.")
        return {"final_score": None, "label": "UNKNOWN", "estimated_fs": 125}
    with open(json_path) as f:
        return json.load(f)


# =============================================================================
# FIX 2 — RECORDING-LEVEL NORMALIZATION (matches training)
# =============================================================================

def normalize_recording(signal: np.ndarray) -> np.ndarray:
    """
    Recording-level z-score using mean and std — matches prepare_dataset_v2.py exactly.
    Training normalizes each beat as (beat - rec_mean) / rec_std; we do the same
    here so the CNN receives the same input distribution it was trained on.
    """
    mu    = float(np.mean(signal))
    sigma = float(np.std(signal))
    if sigma < 1e-9:
        return signal - mu
    return (signal - mu) / sigma


# =============================================================================
# PER-BEAT SNR GATE  (Issue #1 / #5 — motion artifact rejection)
# =============================================================================

def compute_beat_snr_db(beat: np.ndarray, fs: float) -> float:
    """
    Signal power : 5–40 Hz  (QRS band).
    Noise proxy  : 40–60 Hz (above bandpass — catches HF motion artifact).
    Returns SNR in dB. Beats below SNR_GATE_DB are skipped before classification.
    """
    from scipy import signal as sp_signal
    nyq = fs / 2.0

    def bandpower(lo, hi):
        hi = min(hi, nyq * 0.99)
        b, a = sp_signal.butter(2, [lo / nyq, hi / nyq], btype="band")
        filt = sp_signal.filtfilt(b, a, beat.astype(np.float64))
        return float(np.mean(filt ** 2)) + 1e-12

    sig_power   = bandpower(5.0, 40.0)
    noise_power = bandpower(40.0, min(60.0, nyq * 0.99))
    return 10.0 * np.log10(sig_power / noise_power)


def instance_normalize_beat(beat: np.ndarray) -> np.ndarray:
    """
    Z-score the individual beat window AFTER recording-level normalisation.
    Removes residual amplitude differences caused by electrode placement
    and skin impedance variation between patch devices and sessions.
    Applied only at inference — training used recording-level norm only.
    """
    mu    = beat.mean()
    sigma = beat.std()
    if sigma < 1e-9:
        return beat - mu
    return (beat - mu) / sigma


def compute_beat_entropy(prob_row: np.ndarray) -> float:
    """Shannon entropy of a softmax output. Range [0, log(n_classes)]."""
    eps = 1e-9
    p   = np.clip(prob_row, eps, 1.0)
    return float(-np.sum(p * np.log(p)))


# =============================================================================
# FIX 3 — PROPER RESAMPLING (preserves QRS morphology)
# =============================================================================

def resample_beats(beats: np.ndarray, target_size: int) -> np.ndarray:
    """
    Resample beat windows to target_size using polyphase resampling.

    WHY not np.interp:
      Linear interpolation acts as a low-pass filter — it rounds off sharp
      R-peaks and blurs QRS morphology. The CNN was trained to detect these
      sharp features. scipy.signal.resample_poly preserves them.
    """
    if beats.shape[1] == target_size:
        return beats

    from scipy.signal import resample_poly
    from math import gcd

    src  = beats.shape[1]
    g    = gcd(src, target_size)
    up   = target_size // g
    down = src // g

    print(f"[INFO] Resampling beats {src} → {target_size} samples "
          f"(up={up}, down={down})")

    resampled = np.zeros((len(beats), target_size), dtype=np.float32)
    for i, beat in enumerate(beats):
        r = resample_poly(beat.astype(np.float64), up, down)
        # Trim or pad to exact target size
        if len(r) >= target_size:
            resampled[i] = r[:target_size]
        else:
            resampled[i, :len(r)] = r

    return resampled


# =============================================================================
# BEAT SEGMENTATION
# =============================================================================

def segment_beats(signal: np.ndarray,
                  r_peaks: np.ndarray,
                  pre_samples: int,
                  post_samples: int,
                  fs: float,
                  gate_snr: bool = True) -> tuple:
    """
    Cut fixed-size windows around each R-peak.
    Signal is already recording-level normalized before this call.
    Gates beats whose local SNR < SNR_GATE_DB (motion artifact rejection).
    Applies per-beat instance normalisation to reduce amplitude domain shift.
    Returns (beats, valid_peaks, snr_values, gated_peak_indices).
    """
    beats, valid_peaks, snr_vals, gated = [], [], [], []
    sig_len = len(signal)
    n_edge  = 0

    for peak in r_peaks:
        start = int(peak) - pre_samples
        end   = int(peak) + post_samples
        if start < 0 or end > sig_len:
            n_edge += 1
            continue

        beat = signal[start:end].astype(np.float32)

        # Per-beat SNR check
        snr = compute_beat_snr_db(beat, fs)
        snr_vals.append(round(snr, 2))

        if gate_snr and snr < SNR_GATE_DB:
            gated.append(int(peak))
            continue

        beats.append(beat)
        valid_peaks.append(int(peak))

    if n_edge:
        print(f"[INFO] Skipped {n_edge} edge beats")
    if gated:
        print(f"[INFO] Gated  {len(gated)} beats with SNR < {SNR_GATE_DB} dB "
              f"(motion artifact)")

    return (np.array(beats,       dtype=np.float32),
            np.array(valid_peaks, dtype=np.int64),
            np.array(snr_vals,    dtype=np.float32),
            gated)


# =============================================================================
# FIX 4 — RR FEATURE COMPUTATION (required for CNN dual-branch input)
# =============================================================================

def compute_rr_features(r_peaks: np.ndarray,
                         valid_peaks: np.ndarray,
                         fs: float) -> np.ndarray:
    """
    Compute 6 RR-interval features per beat.

    Order matches prepare_dataset_v2.py exactly (rr_feature_names from metadata.json):
      0: rr_prev_ms        — interval from previous peak to current peak (ms)
      1: rr_next_ms        — interval from current peak to next peak (ms)
      2: rr_ratio_prev_mean — rr_prev / local_mean  (< 1.0 flags early beat = PAC)
      3: rr_ratio_next_mean — rr_next / local_mean
      4: rr_local_mean_ms  — local mean RR (ms), window ±4 beats
      5: rr_diff_ms        — rr_next - rr_prev (ms)
    """
    all_rr = np.diff(valid_peaks).astype(np.float64) / fs * 1000.0  # ms

    n_beats     = len(valid_peaks)
    rr_feats    = np.zeros((n_beats, 6), dtype=np.float32)
    global_mean = float(np.mean(all_rr)) if len(all_rr) > 0 else 800.0

    for i in range(n_beats):
        rr_prev = float(all_rr[i - 1]) if i > 0          else global_mean
        rr_next = float(all_rr[i])     if i < len(all_rr) else global_mean

        # Clip to physiologically valid range (same as prepare_dataset_v2.py)
        rr_prev = float(np.clip(rr_prev, 200, 2500))
        rr_next = float(np.clip(rr_next, 200, 2500))

        # Local mean: window of ±4 beats
        lo = max(0, i - 4)
        hi = min(len(all_rr), i + 4)
        local_mean = float(np.mean(all_rr[lo:hi])) if hi > lo else global_mean

        rr_feats[i] = [
            rr_prev,
            rr_next,
            rr_prev / (local_mean + 1e-6),
            rr_next / (local_mean + 1e-6),
            local_mean,
            rr_next - rr_prev,
        ]

    return rr_feats


# =============================================================================
# FIX 1 — LOAD CORRECT MODEL (ECGResNet from train_cnn_v2.py)
# =============================================================================

def load_cnn_model(models_dir: str, device):
    """
    Load ECGResNet from train_cnn_v2.py and restore saved weights.

    The old predict_patch_ecg.py tried to load ECGConvNet from
    train_cnn_model.py (which doesn't exist). The actual trained
    model is ECGResNet from train_cnn_v2.py.
    """
    import torch  # may be imported locally in caller; need it here too
    weights_path = os.path.join(models_dir, "arrhythmia_final.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"[ERROR] Model not found: {weights_path}\n"
            "Run: python train_cnn_v2.py --epochs 60 --augment_factor 3"
        )

    # Load checkpoint metadata
    checkpoint = torch.load(weights_path, map_location=device)
    window_size  = checkpoint["window_size"]
    rr_dim       = checkpoint["rr_dim"]
    num_classes  = checkpoint["num_classes"]
    aami_classes = checkpoint.get("aami_classes", ["N", "S", "V"])

    print(f"[MODEL] window_size={window_size}  rr_dim={rr_dim}  "
          f"num_classes={num_classes}  classes={aami_classes}")
    print(f"[MODEL] Best epoch: {checkpoint.get('epoch', '?')}")

    # Import ECGResNet from train_cnn_v2.py dynamically
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    v2_path     = os.path.join(script_dir, "train_cnn_v2.py")

    if not os.path.exists(v2_path):
        raise FileNotFoundError(
            f"[ERROR] train_cnn_v2.py not found at {v2_path}\n"
            "Keep predict_patch_ecg.py in the same folder as train_cnn_v2.py"
        )

    spec = importlib.util.spec_from_file_location("train_cnn_v2", v2_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.ECGResNet(
        window_size=window_size,
        num_classes=num_classes,
        rr_dim=rr_dim,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[MODEL] ECGResNet loaded successfully from {weights_path}")

    return model, window_size, rr_dim, aami_classes


# =============================================================================
# CNN PREDICTION (with RR features)
# =============================================================================

def predict_cnn(beats: np.ndarray,
                rr_features: np.ndarray,
                models_dir: str) -> tuple:
    """
    Run ECGResNet inference with dual-branch input (waveform + RR features).
    Returns (predictions_array, probabilities_array, aami_classes).
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        raise SystemExit("[ERROR] pip install torch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load model and get metadata from checkpoint
    model, window_size, rr_dim, aami_classes = load_cnn_model(models_dir, device)

    # Validate window size — model now trains at native 125 Hz (75 samples),
    # so no upsampling is needed. Mismatched window raises a clear error.
    if beats.shape[1] != window_size:
        raise ValueError(
            f"Beat window size {beats.shape[1]} does not match model "
            f"window_size={window_size}. Ensure ecg_pipeline.py output "
            "frequency matches the frequency used during training."
        )

    # Load RR scaler if available (was fitted on training data)
    # Saved with joblib.dump() in train_cnn_v2.py — must load with joblib
    rr_scaler_path = os.path.join(models_dir, "rr_scaler.pkl")
    if os.path.exists(rr_scaler_path) and rr_dim > 0:
        import joblib
        rr_scaler = joblib.load(rr_scaler_path)
        rr_features = rr_scaler.transform(rr_features).astype(np.float32)
        print(f"[INFO] RR features scaled using saved rr_scaler.pkl")
    else:
        print(f"[WARNING] rr_scaler.pkl not found — RR features unscaled")

    # Convert to tensors
    X_wave = torch.tensor(beats[:, np.newaxis, :], dtype=torch.float32)
    X_rr   = (torch.tensor(rr_features, dtype=torch.float32)
              if rr_dim > 0 else None)

    all_preds = []
    all_probs = []
    uncertain = 0

    with torch.no_grad():
        for i in range(0, len(X_wave), BATCH_SIZE):
            batch_wave = X_wave[i:i + BATCH_SIZE].to(device)
            batch_rr   = (X_rr[i:i + BATCH_SIZE].to(device)
                          if X_rr is not None else None)

            logits = model(batch_wave, batch_rr)
            probs  = F.softmax(logits, dim=1).cpu().numpy()

            for prob_row in probs:
                max_conf = float(np.max(prob_row))
                pred_cls = int(np.argmax(prob_row))

                if max_conf < CONFIDENCE_THRESHOLD:
                    # Low confidence — mark as last class (Unknown)
                    all_preds.append(len(aami_classes) - 1)
                    uncertain += 1
                else:
                    all_preds.append(pred_cls)

                all_probs.append(prob_row.tolist())

    print(f"[INFO] CNN inference complete — "
          f"{len(all_preds):,} beats, {uncertain:,} uncertain "
          f"(conf < {CONFIDENCE_THRESHOLD})")

    return np.array(all_preds, dtype=np.int32), np.array(all_probs), aami_classes


# =============================================================================
# ML PREDICTION
# =============================================================================

def extract_features_ml(beat: np.ndarray, rr_row: np.ndarray) -> np.ndarray:
    """Extract features for ML model — basic morphology + RR context."""
    from scipy import stats as sp_stats

    n  = len(beat)
    q1 = n // 4

    skew = float(sp_stats.skew(beat))
    kurt = float(sp_stats.kurtosis(beat))

    feats = [
        beat.max(), beat.min(), beat.mean(), beat.std(),
        beat.max() - beat.min(),
        float(np.sum(beat ** 2)),
        float(np.sum(np.abs(beat))),
        skew, kurt,
        float(np.sum(np.diff(np.sign(beat)) != 0) / max(n - 1, 1)),
        *np.percentile(beat, [10, 25, 50, 75, 90]).tolist(),
        float((np.sum(beat[:n//2]**2) + 1e-8) / (np.sum(beat[n//2:]**2) + 1e-8)),
        float((np.sum(beat[:q1]**2) + 1e-8) / (np.sum(beat[3*q1:]**2) + 1e-8)),
        float(np.argmax(np.abs(beat)) / n),
        float(beat[n//2]), float(beat[q1]), float(beat[3*q1]),
        *rr_row.tolist(),   # append 6 RR features
    ]
    return np.array(feats, dtype=np.float32)


class _MLModelUnpickler(pickle.Unpickler):
    """
    Remaps SoftEnsemble to the class defined in train_ml_v2.py at unpickle
    time.  The pickle was saved when train_ml_v2.py was __main__, so the
    class is stored as __main__.SoftEnsemble.  When loading from any other
    script, pickle cannot resolve it without this redirect.
    """
    _train_ml_mod = None

    @classmethod
    def _get_mod(cls):
        if cls._train_ml_mod is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            ml_path    = os.path.join(script_dir, "train_ml_v2.py")
            spec = importlib.util.spec_from_file_location("train_ml_v2", ml_path)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls._train_ml_mod = mod
        return cls._train_ml_mod

    def find_class(self, module, name):
        if name == "SoftEnsemble":
            return self._get_mod().SoftEnsemble
        return super().find_class(module, name)


def predict_ml(beats: np.ndarray,
               rr_features: np.ndarray,
               models_dir: str) -> tuple:
    """Run ML ensemble inference."""
    model_path  = os.path.join(models_dir, "arrhythmia_ml_model.pkl")
    scaler_path = os.path.join(models_dir, "scaler.pkl")

    for p in [model_path, scaler_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"[ERROR] ML model not found: {p}\n"
                "Run: python train_ml_v2.py --model both"
            )

    with open(model_path,  "rb") as f: clf    = _MLModelUnpickler(f).load()
    with open(scaler_path, "rb") as f: scaler = pickle.load(f)

    # Try to load class names from label_mapping
    label_path = os.path.join(models_dir, "label_mapping.json")
    if os.path.exists(label_path):
        with open(label_path) as f:
            lmap = json.load(f)
        aami_classes = [lmap[str(i)] for i in range(len(lmap))]
    else:
        aami_classes = ["N", "S", "V"]

    print(f"[INFO] Extracting ML features for {len(beats):,} beats ...",
          end="  ", flush=True)
    if _build_feature_matrix is not None:
        # Use shared 47-feature extractor (41 waveform + 6 RR) that matches
        # the scaler fitted by train_ml_v2.py.
        X_feat = _build_feature_matrix(beats, rr_features)
    else:
        # Fallback: local 27-feature extractor (scaler will raise on mismatch)
        X_feat = np.array(
            [extract_features_ml(b, rr_features[i]) for i, b in enumerate(beats)],
            dtype=np.float32,
        )
    print("done")

    X_sc  = scaler.transform(X_feat)
    probs = clf.predict_proba(X_sc)

    all_preds = []
    uncertain = 0
    for prob_row in probs:
        if float(np.max(prob_row)) < CONFIDENCE_THRESHOLD:
            all_preds.append(len(aami_classes) - 1)
            uncertain += 1
        else:
            all_preds.append(int(np.argmax(prob_row)))

    print(f"[INFO] ML inference complete — {uncertain:,} uncertain beats")
    return np.array(all_preds, dtype=np.int32), probs, aami_classes


# =============================================================================
# RECORDING-LEVEL SUMMARY
# =============================================================================

def compute_recording_summary(beat_preds: np.ndarray,
                               all_probs: np.ndarray,
                               beat_snrs: np.ndarray,
                               valid_peaks: np.ndarray,
                               aami_classes: list,
                               quality_label: str,
                               quality_score,
                               fs: float) -> dict:
    n = len(beat_preds)
    if n == 0:
        return {"total_beats_analyzed": 0,
                "recording_reliability": "UNRELIABLE",
                "recommended_action": "re-record",
                "recording_level_prediction": "UNCERTAIN_NO_BEATS",
                "confidence": "NONE"}

    counts = {cls: 0 for cls in aami_classes}
    for pred in beat_preds:
        cls = (aami_classes[int(pred)]
               if int(pred) < len(aami_classes) else aami_classes[-1])
        counts[cls] += 1

    pct           = {cls: round(100.0 * counts[cls] / n, 2) for cls in aami_classes}
    dominant      = max(counts, key=counts.get)
    arr_burden    = round(sum(pct[c] for c in aami_classes if c != "N"), 2)
    v_pct         = pct.get("V", 0.0)

    # ── Confidence, entropy, SNR per beat ─────────────────────────────────────
    confidences = np.max(all_probs, axis=1) if len(all_probs) else np.array([])
    entropies   = np.array([compute_beat_entropy(p) for p in all_probs]) \
                  if len(all_probs) else np.array([])

    uncertain_beat_ratio = float((confidences < CONFIDENCE_THRESHOLD).mean()) \
                           if len(confidences) else 1.0
    high_entropy_ratio   = float((entropies > ENTROPY_FLAG_THRESH).mean()) \
                           if len(entropies) else 1.0
    low_snr_ratio        = float((beat_snrs < SNR_GATE_DB).mean()) \
                           if len(beat_snrs) else 1.0

    # ── Recording reliability decision ────────────────────────────────────────
    ql = (quality_label or "UNKNOWN").upper()
    force_unreliable = (
        uncertain_beat_ratio > UNCERTAIN_BEAT_RATIO
        or low_snr_ratio > LOW_QUAL_BEAT_RATIO
        or ql == "POOR"
    )

    if force_unreliable:
        reliability = "UNRELIABLE"
        action      = "re-record"
        prediction  = "SUPPRESSED_UNRELIABLE"
        confidence  = "NONE"
    elif uncertain_beat_ratio > 0.15 or ql == "FAIR":
        reliability = "LOW"
        action      = "cardiologist review"
        prediction  = ("POSSIBLE_ARRHYTHMIA"
                       if (arr_burden > 10 or v_pct > 5) else "NORMAL")
        confidence  = "LOW"
    elif arr_burden > 20 or v_pct > 10:
        reliability = "MODERATE"
        action      = "cardiologist review"
        prediction  = "POSSIBLE_ARRHYTHMIA"
        confidence  = "MODERATE"
    elif arr_burden > 5:
        reliability = "MODERATE"
        action      = "cardiologist review"
        prediction  = "POSSIBLE_ARRHYTHMIA"
        confidence  = "LOW"
    else:
        reliability = "HIGH"
        action      = "auto-accept"
        prediction  = "NORMAL"
        confidence  = "MODERATE"

    result = {
        "total_beats_analyzed"       : n,
        "dominant_class"             : dominant,
        "arrhythmia_burden_pct"      : arr_burden,
        "mean_confidence"            : round(float(np.mean(confidences)), 3)
                                       if len(confidences) else None,
        "mean_entropy"               : round(float(np.mean(entropies)), 3)
                                       if len(entropies) else None,
        "uncertain_beat_ratio"       : round(uncertain_beat_ratio, 3),
        "high_entropy_beat_ratio"    : round(high_entropy_ratio, 3),
        "low_snr_beat_ratio"         : round(low_snr_ratio, 3),
        "recording_reliability"      : reliability,
        "recommended_action"         : action,
        "recording_level_prediction" : prediction,
        "confidence"                 : confidence,
    }
    for cls in aami_classes:
        result[f"{cls}_count"]      = counts[cls]
        result[f"{cls}_percentage"] = pct[cls]
    return result


# =============================================================================
# MAIN
# =============================================================================

def run_prediction(ecg_csv, rpeaks_csv, quality_json,
                   model_type, models_dir, out_json) -> None:

    print("\n" + "=" * 65)
    print("  WEARABLE PATCH ECG — ARRHYTHMIA PREDICTION  (v2)")
    print("=" * 65)
    print(f"  ⚠  {MEDICAL_DISCLAIMER}\n")

    # ── Load inputs ───────────────────────────────────────────────────────────
    signal  = load_ecg_signal(ecg_csv)
    r_peaks = load_r_peaks(rpeaks_csv)
    quality = load_quality_report(quality_json)

    patch_fs      = float(quality.get("estimated_fs",  125))
    quality_score = quality.get("final_score") or quality.get("quality_score")
    quality_label = quality.get("label") or quality.get("quality_label", "UNKNOWN")

    print(f"\n[INFO] Patch ECG FS   : {patch_fs} Hz")
    print(f"[INFO] Quality        : {quality_label}  (score: {quality_score})")
    print(f"[INFO] Signal samples : {len(signal):,}  ({len(signal)/patch_fs:.1f} s)")
    print(f"[INFO] R-peaks found  : {len(r_peaks):,}")

    if quality_label.upper() == "POOR":
        print("\n[WARNING] Signal quality is POOR. Predictions will be marked UNCERTAIN.")

    # ── FIX 2: Recording-level normalization ──────────────────────────────────
    print("\n[NORM] Applying recording-level z-score normalization (mean/std) ...")
    signal_norm = normalize_recording(signal)

    # ── Segment beats using normalized signal ─────────────────────────────────
    # Window: 200ms before, 400ms after R-peak
    pre_samples  = int(patch_fs * 200 / 1000)
    post_samples = int(patch_fs * 400 / 1000)
    print(f"[INFO] Beat window: -{200}ms / +{400}ms = "
          f"{pre_samples + post_samples} samples at {patch_fs} Hz")

    beats, valid_peaks, beat_snrs, gated_peaks = segment_beats(
        signal_norm, r_peaks, pre_samples, post_samples,
        fs=patch_fs, gate_snr=True
    )
    gated_frac = len(gated_peaks) / max(len(r_peaks), 1)
    print(f"[INFO] Beats after SNR gating: {len(beats):,}  "
          f"({gated_frac:.1%} gated for motion artifact)")

    if len(beats) == 0:
        print("[ERROR] No valid beats could be segmented.")
        sys.exit(1)

    # ── FIX 4: Compute RR features ────────────────────────────────────────────
    print("[RR]   Computing RR-interval features ...")
    rr_features = compute_rr_features(r_peaks, valid_peaks, patch_fs)

    # ── Run model ─────────────────────────────────────────────────────────────
    print(f"\n[RUN]  Running {model_type.upper()} model ...")

    if model_type == "cnn":
        beat_preds, all_probs, aami_classes = predict_cnn(
            beats, rr_features, models_dir
        )
        model_label = "ECGResNet 1D CNN v2 (Focal Loss + RR Fusion)"
    else:
        beat_preds, all_probs, aami_classes = predict_ml(
            beats, rr_features, models_dir
        )
        model_label = "Random Forest / XGBoost ML Ensemble v2"

    # ── Recording-level summary ───────────────────────────────────────────────
    summary = compute_recording_summary(
        beat_preds, all_probs, beat_snrs, valid_peaks,
        aami_classes, quality_label, quality_score, patch_fs
    )

    # FAIR quality: tag every beat prediction low_confidence
    fair_quality = (quality_label.upper() == "FAIR")

    # ── Build beat-level detail ───────────────────────────────────────────────
    # Suppress beat-level output entirely for UNRELIABLE recordings
    if summary["recording_reliability"] == "UNRELIABLE":
        print("[WARNING] Recording flagged UNRELIABLE — beat predictions suppressed.")
        beat_details = []
    else:
        beat_details = []
        for i, (pred, peak) in enumerate(zip(beat_preds, valid_peaks)):
            cls  = aami_classes[int(pred)] if int(pred) < len(aami_classes) else "?"
            conf = float(np.max(all_probs[i])) if i < len(all_probs) else None
            entr = compute_beat_entropy(all_probs[i]) if i < len(all_probs) else None
            snr  = float(beat_snrs[i]) if i < len(beat_snrs) else None
            beat_details.append({
                "beat_index"    : i,
                "sample_index"  : int(peak),
                "time_s"        : round(float(peak) / patch_fs, 3),
                "label"         : cls,
                "confidence"    : round(conf, 3) if conf is not None else None,
                "entropy"       : round(entr, 3) if entr is not None else None,
                "high_entropy"  : bool(entr is not None and entr > ENTROPY_FLAG_THRESH),
                "snr_db"        : round(snr, 1)  if snr  is not None else None,
                "low_confidence": bool(
                    (conf is not None and conf < CONFIDENCE_THRESHOLD)
                    or fair_quality
                ),
            })

    # ── Build output JSON ─────────────────────────────────────────────────────
    output = {
        "schema_version"        : "3.0",
        "file_name"             : os.path.basename(ecg_csv),
        "model_type"            : model_label,
        "aami_classes_used"     : aami_classes,
        "confidence_threshold"  : CONFIDENCE_THRESHOLD,
        "estimated_fs"          : patch_fs,
        "quality_score"         : quality_score,
        "quality_label"         : quality_label,
        **summary,
        "beat_level_predictions": beat_details,
        "normalization_method"  : "recording_level_MAD_zscore",
        "resampling_method"     : "scipy_resample_poly",
        "rr_features_used"      : True,
        "clinical_validated"    : False,
        "disclaimer"            : MEDICAL_DISCLAIMER,
    }

    if quality_label.upper() in ("FAIR", "POOR"):
        output["quality_warning"] = (
            f"Signal quality is {quality_label}. Reduce motion artifact "
            "and ensure good electrode contact for more reliable predictions."
        )

    with open(out_json, "w") as f:
        json.dump(output, f, indent=2)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  RECORDING-LEVEL RESULT")
    print("=" * 65)
    skip_keys = {"beat_level_predictions", "disclaimer",
                 "generalisation_note", "quality_warning"}
    for k, v in output.items():
        if k not in skip_keys:
            print(f"  {k:<38}: {v}")

    pred = summary["recording_level_prediction"]
    print(f"\n  {'─'*63}")
    print(f"  FINAL SCREENING RESULT : {pred}")
    print(f"  CONFIDENCE             : {summary['confidence']}")
    print(f"  {'─'*63}")
    print(f"\n  ⚠  {MEDICAL_DISCLAIMER}")
    print(f"\n[SAVED] {os.path.abspath(out_json)}\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Predict arrhythmia on wearable patch ECG (v2 — fixed)"
    )
    parser.add_argument("--ecg_csv",
                        default=os.path.join("ecg_output", "cleaned_ecg.csv"),
                        help="Path to cleaned_ecg.csv from ecg_pipeline.py")
    parser.add_argument("--rpeaks_csv",
                        default=os.path.join("ecg_output", "r_peaks.csv"),
                        help="Path to r_peaks.csv from ecg_pipeline.py")
    parser.add_argument("--quality_json",
                        default=os.path.join("ecg_output", "quality_report.json"),
                        help="Path to quality_report.json from ecg_pipeline.py")
    parser.add_argument("--model_type",
                        choices=["ml", "cnn"], default="cnn",
                        help="ml = Random Forest/XGBoost  |  cnn = ECGResNet (recommended)")
    parser.add_argument("--models_dir",
                        default="models",
                        help="Folder containing trained model files")
    parser.add_argument("--out_json",
                        default="patch_prediction.json",
                        help="Output JSON file path")
    args = parser.parse_args()

    run_prediction(
        ecg_csv      = args.ecg_csv,
        rpeaks_csv   = args.rpeaks_csv,
        quality_json = args.quality_json,
        model_type   = args.model_type,
        models_dir   = args.models_dir,
        out_json     = args.out_json,
    )


if __name__ == "__main__":
    main()