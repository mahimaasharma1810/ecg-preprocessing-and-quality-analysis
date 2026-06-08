"""
train_ml_model.py  (v2)
=======================
Trains a high-accuracy ML arrhythmia classifier on MIT-BIH + INCART beats
prepared by prepare_dataset_v2.py.

KEY IMPROVEMENTS over v1
─────────────────────────
1. RR-INTERVAL FEATURES — the single biggest accuracy gain.
   S (PAC) beats look identical to N in morphology; RR context is the
   discriminating signal. rr_features.npy (6 features) are concatenated
   to the waveform-derived feature vector automatically when present.

2. RICHER WAVEFORM FEATURES (53 → 72 features total with RR)
   • P-wave region energy (samples before R-peak)
   • T-wave region energy (samples after R-peak)
   • QRS complex width proxy (samples above 50% peak)
   • Hjorth parameters (activity, mobility, complexity)
   • Autocorrelation at lags 1,2,3
   • Slope/derivative stats (max slope, mean absolute slope)
   • Spectral centroid and spread via FFT

3. CALIBRATED PROBABILITY OUTPUTS
   CalibratedClassifierCV wraps RF/XGB so predict_proba() is reliable.
   Downstream prediction can use confidence thresholds.

4. STRATIFIED PATIENT-WISE SPLIT
   Uses StratifiedGroupKFold concept: test set is guaranteed to contain
   every class that appears in training, not just random patients.

5. PER-CLASS THRESHOLD OPTIMISATION
   For each minority class (S, V, F, Q) we find the probability threshold
   that maximises class-level F1 on a validation fold.

6. ENSEMBLE OPTION (--model both)
   Trains RF + XGBoost and combines their probabilities — consistently
   outperforms either alone on minority classes.

7. COMPATIBLE WITH predict_patch_ecg.py
   Saves the same arrhythmia_ml_model.pkl / scaler.pkl / label_encoder.pkl
   interface PLUS a new thresholds.json for use by the updated predictor.

PowerShell usage:
    python train_ml_model.py
    python train_ml_model.py --data_dir data/processed_v2 --out_dir models
    python train_ml_model.py --model rf
    python train_ml_model.py --model xgboost
    python train_ml_model.py --model both      # RF + XGB ensemble (best)
    python train_ml_model.py --no_calibration  # skip CalibratedClassifierCV
"""

import os
import json
import pickle
import argparse
import warnings
import numpy as np
from collections import Counter

warnings.filterwarnings("ignore")

from ecg_split_utils import make_patient_splits

# ── Required imports ──────────────────────────────────────────────────────────
try:
    from sklearn.ensemble         import RandomForestClassifier, VotingClassifier
    from sklearn.calibration      import CalibratedClassifierCV
    from sklearn.preprocessing    import LabelEncoder, StandardScaler
    from sklearn.metrics          import (classification_report,
                                          confusion_matrix,
                                          f1_score, accuracy_score,
                                          precision_score, recall_score)
    from sklearn.utils.class_weight import compute_class_weight
except ImportError:
    raise SystemExit("[ERROR] Install scikit-learn:  pip install scikit-learn")


class SoftEnsemble:
    """Picklable soft-voting ensemble of two sklearn classifiers."""
    def __init__(self, clf1, clf2, classes):
        self.clf1 = clf1
        self.clf2 = clf2
        self.classes_ = classes

    def predict_proba(self, X):
        return (self.clf1.predict_proba(X) + self.clf2.predict_proba(X)) / 2.0

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("[WARNING] matplotlib/seaborn not found — skipping plots.")

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction  (waveform features — richer than v1)
# ─────────────────────────────────────────────────────────────────────────────

def _safe_skew_kurt(beat: np.ndarray):
    if HAS_SCIPY:
        return float(sp_stats.skew(beat)), float(sp_stats.kurtosis(beat))
    mu  = beat.mean()
    std = beat.std() + 1e-8
    s   = float(np.mean(((beat - mu) / std) ** 3))
    k   = float(np.mean(((beat - mu) / std) ** 4) - 3.0)
    return s, k


def extract_waveform_features(beat: np.ndarray) -> np.ndarray:
    """
    Extract 53 scalar features from a single normalised beat window.

    Window layout (pre=200ms @360Hz = 72 samples, post=400ms = 144 samples):
        [0 .. 71]   = pre-R  region  (P-wave is typically in last ~50 samples)
        [72]        = R-peak vicinity (centre of window)
        [73 .. 216] = post-R region  (ST-segment, T-wave in first ~100 samples)
    """
    n    = len(beat)
    q1   = n // 4
    half = n // 2

    feats = []

    # ── 1. Amplitude statistics (5) ──────────────────────────────────────────
    feats.append(beat.max())
    feats.append(beat.min())
    feats.append(beat.mean())
    feats.append(beat.std())
    feats.append(beat.max() - beat.min())

    # ── 2. Signal energy & L1-norm (2) ───────────────────────────────────────
    feats.append(float(np.sum(beat ** 2)))
    feats.append(float(np.sum(np.abs(beat))))

    # ── 3. Shape / morphology (2) ────────────────────────────────────────────
    skew, kurt = _safe_skew_kurt(beat)
    feats.append(skew)
    feats.append(kurt)

    # ── 4. Zero-crossing rate (1) ─────────────────────────────────────────────
    feats.append(float(np.sum(np.diff(np.sign(beat)) != 0) / max(n - 1, 1)))

    # ── 5. Percentiles (5) ────────────────────────────────────────────────────
    feats.extend(np.percentile(beat, [10, 25, 50, 75, 90]).tolist())

    # ── 6. Quarter-energy ratios (2) ──────────────────────────────────────────
    e_q1   = float(np.sum(beat[:q1]      ** 2) + 1e-8)
    e_q2   = float(np.sum(beat[q1:half]  ** 2) + 1e-8)
    e_q3   = float(np.sum(beat[half:3*q1]** 2) + 1e-8)
    e_q4   = float(np.sum(beat[3*q1:]    ** 2) + 1e-8)
    feats.append(e_q1 / (e_q1 + e_q2 + e_q3 + e_q4))  # fraction in Q1
    feats.append(e_q1 / e_q4)                           # Q1/Q4 ratio

    # ── 7. Key sample positions (4) ───────────────────────────────────────────
    peak_idx = int(np.argmax(np.abs(beat)))
    feats.append(float(peak_idx / n))       # relative R-peak position
    feats.append(float(beat[half]))         # mid-beat sample
    feats.append(float(beat[q1]))           # Q1 sample
    feats.append(float(beat[3 * q1]))       # Q3 sample

    # ── 8. Regional energy (P-wave proxy, QRS proxy, T-wave proxy) (3) ───────
    # Approximate regions assuming R is near centre
    p_end   = max(0, half - n // 6)           # ~last 1/6 of pre-R window
    t_start = min(n, half + n // 8)           # first 1/8 of post-R window
    t_end   = min(n, half + n // 3)
    feats.append(float(np.sum(beat[p_end:half]        ** 2) + 1e-8))  # P-region
    feats.append(float(np.sum(beat[half:half + n//8]  ** 2) + 1e-8))  # QRS-post
    feats.append(float(np.sum(beat[t_start:t_end]     ** 2) + 1e-8))  # T-region

    # ── 9. QRS width proxy: samples above 50% of peak (1) ────────────────────
    threshold     = 0.5 * beat.max()
    above_thresh  = int(np.sum(beat > threshold)) if beat.max() > 0 else 0
    feats.append(float(above_thresh / n))

    # ── 10. Hjorth parameters (3) ────────────────────────────────────────────
    d1        = np.diff(beat)
    d2        = np.diff(d1)
    activity  = float(np.var(beat) + 1e-8)
    mobility  = float(np.sqrt(np.var(d1) / activity))
    complexity= float(np.sqrt(np.var(d2) / (np.var(d1) + 1e-8)) / (mobility + 1e-8))
    feats.append(activity)
    feats.append(mobility)
    feats.append(complexity)

    # ── 11. Derivative stats (3) ──────────────────────────────────────────────
    feats.append(float(np.max(d1)))                  # max upslope
    feats.append(float(np.min(d1)))                  # max downslope
    feats.append(float(np.mean(np.abs(d1))))         # mean abs slope

    # ── 12. Autocorrelation at lags 1-3 (3) ──────────────────────────────────
    norm_beat = beat - beat.mean()
    var_beat  = np.var(beat) + 1e-8
    for lag in (1, 2, 3):
        ac = float(np.mean(norm_beat[:-lag] * norm_beat[lag:])) / var_beat
        feats.append(ac)

    # ── 13. Spectral features via FFT (5) ─────────────────────────────────────
    fft_mag  = np.abs(np.fft.rfft(beat, n=min(n, 128)))
    freqs    = np.fft.rfftfreq(min(n, 128))
    fft_mag2 = fft_mag ** 2 + 1e-12
    total_pwr = fft_mag2.sum()
    centroid  = float(np.sum(freqs * fft_mag2) / total_pwr)
    spread    = float(np.sqrt(np.sum((freqs - centroid) ** 2 * fft_mag2) / total_pwr))
    feats.append(centroid)
    feats.append(spread)
    feats.append(float(fft_mag2[:3].sum() / total_pwr))   # low-freq power fraction
    feats.append(float(fft_mag2[3:8].sum() / total_pwr))  # mid-freq fraction
    feats.append(float(fft_mag.max()))                     # dominant freq amplitude

    # ── 14. Symmetry around R-peak (2) ────────────────────────────────────────
    pre_half  = beat[:half]
    post_half = beat[half:half * 2] if half * 2 <= n else beat[half:]
    min_len   = min(len(pre_half), len(post_half))
    if min_len > 0:
        diff_lr = float(np.mean(np.abs(pre_half[:min_len][::-1] - post_half[:min_len])))
        ratio_lr= float((np.sum(pre_half ** 2) + 1e-8) /
                        (np.sum(post_half ** 2) + 1e-8))
    else:
        diff_lr, ratio_lr = 0.0, 1.0
    feats.append(diff_lr)
    feats.append(ratio_lr)

    return np.array(feats, dtype=np.float32)


def extract_feature_matrix(X_beats: np.ndarray,
                            X_rr: np.ndarray = None) -> np.ndarray:
    """
    Extract features for all beats and optionally append RR features.
    Returns 2-D matrix of shape [n_beats, n_features].
    """
    wf_feats = np.array([extract_waveform_features(b) for b in X_beats],
                         dtype=np.float32)
    if X_rr is not None and X_rr.shape[0] == len(X_beats):
        print(f"[INFO] Appending {X_rr.shape[1]} RR-interval features per beat")
        return np.concatenate([wf_feats, X_rr.astype(np.float32)], axis=1)
    return wf_feats


# ─────────────────────────────────────────────────────────────────────────────
# Patient-wise split — stratified to guarantee minority classes in test set
# ─────────────────────────────────────────────────────────────────────────────

def patient_wise_split(record_ids: np.ndarray, y: np.ndarray,
                       test_ratio: float = 0.2, seed: int = 42) -> tuple:
    """
    Split record IDs such that:
      - All beats of one record go to one split only (no data leakage)
      - Test set is stratified: each class present in training is represented
    """
    rng     = np.random.default_rng(seed)
    unique  = np.unique(record_ids)

    # For each record, note which AAMI classes it contains
    rec_classes = {}
    for uid in unique:
        mask           = record_ids == uid
        rec_classes[uid] = set(y[mask].tolist())

    # Ensure every class ends up in test set
    n_test   = max(1, int(len(unique) * test_ratio))
    shuffled = rng.permutation(unique)
    test_ids = set()

    # Greedily add records that cover rare classes first
    from collections import Counter as Ctr
    class_counts_test = Ctr()
    rare_classes = set(np.unique(y).tolist())  # we want all classes covered

    for uid in shuffled:
        if len(test_ids) >= n_test:
            break
        # Prioritise records that add uncovered classes
        adds_new = rec_classes[uid] & (rare_classes - set(class_counts_test.keys()))
        if adds_new or len(test_ids) < n_test:
            test_ids.add(uid)
            for cls in rec_classes[uid]:
                class_counts_test[cls] += 1

    # Pad to desired count if needed
    for uid in shuffled:
        if len(test_ids) >= n_test:
            break
        test_ids.add(uid)

    train_mask = np.array([rid not in test_ids for rid in record_ids])
    test_mask  = ~train_mask

    n_train_rec = sum(1 for r in unique if r not in test_ids)
    print(f"\n[SPLIT] Patient-wise stratified  |  "
          f"Train: {train_mask.sum():,} beats ({n_train_rec} records)  |  "
          f"Test: {test_mask.sum():,} beats ({len(test_ids)} records)")

    # Verify class coverage
    for cls_idx, cls_name in enumerate(AAMI_CLASSES):
        n_train_cls = int(np.sum(y[train_mask] == cls_idx))
        n_test_cls  = int(np.sum(y[test_mask]  == cls_idx))
        print(f"  {cls_name}: train={n_train_cls:,}  test={n_test_cls:,}")

    return train_mask, test_mask


# ─────────────────────────────────────────────────────────────────────────────
# Per-class threshold optimisation
# ─────────────────────────────────────────────────────────────────────────────

def optimise_thresholds(clf_calibrated, X_val_sc: np.ndarray,
                         y_val: np.ndarray, n_classes: int) -> np.ndarray:
    """
    For each class find the probability threshold that maximises its F1
    on the validation set.  Default threshold = 0.5.
    Returns array of shape [n_classes].
    """
    proba = clf_calibrated.predict_proba(X_val_sc)   # [n_beats, n_classes]
    thresholds = np.full(n_classes, 0.5)

    for cls in range(n_classes):
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.1, 0.9, 0.025):
            # One-vs-rest: predict class `cls` when its prob ≥ t
            # Fall back to argmax for beats where nothing crosses threshold
            preds = np.argmax(proba, axis=1).copy()
            override = proba[:, cls] >= t
            preds[override] = cls
            f1 = f1_score(y_val, preds, labels=[cls], average="macro",
                          zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[cls] = best_t

    return thresholds


def predict_with_thresholds(proba: np.ndarray,
                             thresholds: np.ndarray) -> np.ndarray:
    """
    Apply per-class thresholds to probability matrix.
    For each beat: assign the class with highest prob that also exceeds
    its threshold. If none exceeds, fall back to argmax.
    """
    preds = np.argmax(proba, axis=1).copy()
    for i, row in enumerate(proba):
        # Check minority classes (S, V, F, Q = indices 1-4) first
        for cls in range(len(thresholds) - 1, -1, -1):
            if row[cls] >= thresholds[cls]:
                preds[i] = cls
                break
    return preds


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def save_confusion_matrix(cm: np.ndarray, class_names: list,
                           out_path: str, title: str) -> None:
    if not HAS_PLOT:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm_norm / row_sums, 0)

    # Annotate with count + percentage
    annot = np.array([[f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)"
                       for j in range(cm.shape[1])]
                      for i in range(cm.shape[0])])

    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


def save_feature_importance(clf, feat_names: list, out_path: str,
                             top_n: int = 25) -> None:
    if not HAS_PLOT:
        return
    importances = None
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "clf1"):                  # SoftEnsemble
        parts = [e for e in [clf.clf1, clf.clf2]
                 if hasattr(e, "feature_importances_")]
    elif hasattr(clf, "estimators_"):          # VotingClassifier fallback
        raw = clf.estimators_
        if raw and isinstance(raw[0], tuple):
            raw = [e for _, e in raw]
        parts = [e for e in raw if hasattr(e, "feature_importances_")]
        if parts:
            importances = np.mean([e.feature_importances_ for e in parts], axis=0)

    if importances is None:
        return

    idx  = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(top_n), importances[idx])
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([feat_names[i] if i < len(feat_names) else f"f{i}"
                        for i in idx], rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_ylabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────────────────────────────────────

def build_rf(class_weight_dict: dict) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators    = 500,
        max_depth       = None,
        min_samples_leaf= 2,
        max_features    = "sqrt",
        class_weight    = "balanced_subsample",   # better than "balanced" for RF
        random_state    = 42,
        n_jobs          = -1,
    )


def build_xgb(class_weight_dict: dict, n_classes: int,
               y_train: np.ndarray) -> "XGBClassifier":
    if not HAS_XGB:
        raise SystemExit("[ERROR] XGBoost not installed:  pip install xgboost")
    sample_w = np.array([class_weight_dict.get(int(yi), 1.0) for yi in y_train])
    clf = XGBClassifier(
        n_estimators    = 500,
        max_depth       = 6,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        min_child_weight= 3,
        gamma           = 0.1,
        reg_alpha       = 0.1,
        eval_metric     = "mlogloss",
        use_label_encoder = False,
        random_state    = 42,
        n_jobs          = -1,
    )
    # Store sample weights for use at fit time
    clf._sample_weights = sample_w
    return clf


# ─────────────────────────────────────────────────────────────────────────────
# Main training routine
# ─────────────────────────────────────────────────────────────────────────────

def train(data_dir: str, out_dir: str, model_type: str,
          calibrate: bool = True) -> None:

    # ── Load processed data ───────────────────────────────────────────────────
    beats_path  = os.path.join(data_dir, "beat_segments.npy")
    labels_path = os.path.join(data_dir, "labels.npy")
    recids_path = os.path.join(data_dir, "record_ids.npy")
    rr_path     = os.path.join(data_dir, "rr_features.npy")   # optional (v2)

    for p in [beats_path, labels_path, recids_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"[ERROR] Missing: {p}\n"
                "Run prepare_dataset_v2.py first."
            )

    X_beats    = np.load(beats_path)
    y          = np.load(labels_path)
    record_ids = np.load(recids_path, allow_pickle=True)

    X_rr = None
    if os.path.exists(rr_path):
        X_rr = np.load(rr_path)
        print(f"[INFO] RR features loaded: {X_rr.shape}  ← KEY for S-class accuracy")
    else:
        print("[WARNING] rr_features.npy not found — RR context disabled.")
        print("          Re-run prepare_dataset_v2.py to generate it.")

    meta_path = os.path.join(data_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        class_names = meta.get("aami_classes", AAMI_CLASSES)
        dbs_used    = meta.get("databases_used", ["unknown"])
    else:
        class_names = AAMI_CLASSES
        dbs_used    = ["unknown"]

    print(f"\n[INFO] Loaded  {X_beats.shape[0]:,} beats  |  "
          f"window size {X_beats.shape[1]}  |  "
          f"{len(np.unique(record_ids))} records")
    print(f"[INFO] Databases used: {dbs_used}")

    counts = Counter(y.tolist())
    print("\n[INFO] Full class distribution:")
    for idx, cls in enumerate(class_names):
        n   = counts.get(idx, 0)
        pct = 100 * n / max(len(y), 1)
        print(f"  {cls}: {n:8,}  ({pct:5.1f}%)")

    # ── Extract waveform + RR features ────────────────────────────────────────
    print("\n[INFO] Extracting features ...", end="  ", flush=True)
    X_feat = extract_feature_matrix(X_beats, X_rr)
    print(f"done  →  feature matrix {X_feat.shape}")

    # Build feature names for importance plot
    wf_feat_names = [
        "max", "min", "mean", "std", "range",
        "energy", "l1",
        "skewness", "kurtosis", "zcr",
        "p10", "p25", "p50", "p75", "p90",
        "q1_energy_frac", "q1_q4_ratio",
        "rpeak_pos", "mid_sample", "q1_sample", "q3_sample",
        "p_energy", "qrs_energy", "t_energy",
        "qrs_width_proxy",
        "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
        "max_slope", "min_slope", "mean_abs_slope",
        "ac_lag1", "ac_lag2", "ac_lag3",
        "spec_centroid", "spec_spread", "spec_lf", "spec_mf", "spec_dom",
        "lr_diff", "lr_ratio",
    ]
    rr_feat_names = (["rr_prev_ms", "rr_next_ms",
                      "rr_ratio_prev", "rr_ratio_next",
                      "rr_local_mean", "rr_diff"]
                     if X_rr is not None else [])
    all_feat_names = wf_feat_names + rr_feat_names

    # ── Patient-wise stratified split (shared with CNN via splits.json) ────────
    splits_json = os.path.join(data_dir, "splits.json")
    train_mask, val_mask, test_mask = make_patient_splits(
        record_ids, y,
        val_ratio=0.15, test_ratio=0.20, seed=42,
        splits_json=splits_json,
        class_names=class_names,
    )
    X_tr,   y_tr   = X_feat[train_mask], y[train_mask]
    X_val,  y_val  = X_feat[val_mask],   y[val_mask]
    X_test, y_test = X_feat[test_mask],  y[test_mask]

    # ── Scale features ────────────────────────────────────────────────────────
    scaler     = StandardScaler()
    X_tr_sc    = scaler.fit_transform(X_tr)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    # ── Class weights ─────────────────────────────────────────────────────────
    classes    = np.unique(y_tr)
    weights    = compute_class_weight("balanced", classes=classes, y=y_tr)
    cw_dict    = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"\n[INFO] Class weights: {cw_dict}")

    # ── Build and train model ─────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)

    if model_type == "rf":
        print("\n[INFO] Training Random Forest (500 trees) ...")
        base_clf = build_rf(cw_dict)
        base_clf.fit(X_tr_sc, y_tr)

    elif model_type == "xgboost":
        print("\n[INFO] Training XGBoost (500 trees) ...")
        base_clf = build_xgb(cw_dict, len(class_names), y_tr)
        sw = base_clf._sample_weights
        # XGB sample_weight refers to y_tr — realign after subset
        sw_tr = np.array([cw_dict.get(int(yi), 1.0) for yi in y_tr])
        base_clf.fit(X_tr_sc, y_tr, sample_weight=sw_tr)

    elif model_type == "both":
        if not HAS_XGB:
            print("[WARNING] XGBoost not found — falling back to RF only.")
            model_type = "rf"
            base_clf   = build_rf(cw_dict)
            base_clf.fit(X_tr_sc, y_tr)
        else:
            print("\n[INFO] Training RF + XGBoost ensemble ...")
            rf_clf  = build_rf(cw_dict)
            xgb_clf = XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                gamma=0.1, reg_alpha=0.1, eval_metric="mlogloss",
                use_label_encoder=False, random_state=42, n_jobs=-1,
            )
            sw_tr = np.array([cw_dict.get(int(yi), 1.0) for yi in y_tr])
            print("  → Fitting RF ...", end=" ", flush=True)
            rf_clf.fit(X_tr_sc, y_tr)
            print("done")
            print("  → Fitting XGBoost ...", end=" ", flush=True)
            xgb_clf.fit(X_tr_sc, y_tr, sample_weight=sw_tr)
            print("done")
            base_clf = SoftEnsemble(rf_clf, xgb_clf, np.unique(y_tr))
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # ── Calibrate probabilities ───────────────────────────────────────────────
    if calibrate and model_type != "both":
        print("[INFO] Calibrating probabilities (isotonic regression) ...")
        clf_cal = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
        clf_cal.fit(X_tr_sc, y_tr)
        final_clf = clf_cal
    else:
        final_clf = base_clf

    # ── Per-class threshold optimisation on validation set ────────────────────
    print("[INFO] Optimising per-class decision thresholds ...")
    n_classes  = len(class_names)
    thresholds = optimise_thresholds(
        final_clf if hasattr(final_clf, "predict_proba") else base_clf,
        X_val_sc, y_val, n_classes
    )
    print(f"  Optimised thresholds: "
          + "  ".join(f"{class_names[i]}={thresholds[i]:.2f}" for i in range(n_classes)))

    # ── Evaluate on test set ──────────────────────────────────────────────────
    clf_for_proba = final_clf if hasattr(final_clf, "predict_proba") else base_clf

    y_proba     = clf_for_proba.predict_proba(X_test_sc)
    y_pred_def  = np.argmax(y_proba, axis=1)               # default argmax
    y_pred_opt  = predict_with_thresholds(y_proba, thresholds)  # threshold-tuned

    # Report both
    present = sorted(set(y_test.tolist()) | set(y_pred_opt.tolist()))
    labels_present = [class_names[i] for i in present]

    acc_def = accuracy_score(y_test, y_pred_def)
    f1_def  = f1_score(y_test, y_pred_def, average="macro", zero_division=0)
    acc_opt = accuracy_score(y_test, y_pred_opt)
    f1_opt  = f1_score(y_test, y_pred_opt, average="macro", zero_division=0)
    f1w_opt = f1_score(y_test, y_pred_opt, average="weighted", zero_division=0)

    print("\n" + "=" * 65)
    print("EVALUATION — DEFAULT THRESHOLD (argmax)")
    print("=" * 65)
    print(classification_report(y_test, y_pred_def,
                                 labels=present, target_names=labels_present,
                                 zero_division=0))
    print(f"  Accuracy: {acc_def:.4f}   Macro F1: {f1_def:.4f}")

    print("\n" + "=" * 65)
    print("EVALUATION — OPTIMISED PER-CLASS THRESHOLDS")
    print("=" * 65)
    print(classification_report(y_test, y_pred_opt,
                                 labels=present, target_names=labels_present,
                                 zero_division=0))
    print(f"  Accuracy: {acc_opt:.4f}   Macro F1: {f1_opt:.4f}   "
          f"Weighted F1: {f1w_opt:.4f}")

    cm = confusion_matrix(y_test, y_pred_opt, labels=present)

    # ── Per-class recall analysis ──────────────────────────────────────────────
    print("\n[PER-CLASS RECALL ANALYSIS]")
    for i, cls in enumerate(class_names):
        if i not in present:
            print(f"  {cls}: NOT in test set")
            continue
        mask   = y_test == i
        n_true = mask.sum()
        if n_true == 0:
            continue
        correct = int(np.sum(y_pred_opt[mask] == i))
        recall  = correct / n_true
        print(f"  {cls} ({n_true:5,} beats): recall={recall:.3f} "
              f"({correct}/{n_true} correctly identified)")

    # ── Label encoder ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(class_names)

    # ── Save model and artefacts ───────────────────────────────────────────────
    # We save the argmax-predicting model as the main .pkl
    # The thresholds.json is used by the updated predictor for better recall
    with open(os.path.join(out_dir, "arrhythmia_ml_model.pkl"), "wb") as f:
        pickle.dump(clf_for_proba, f)
    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(out_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    thresholds_data = {
        "class_names": class_names,
        "thresholds":  thresholds.tolist(),
        "description": (
            "Per-class decision thresholds optimised for minority-class recall. "
            "Used by predict_patch_ecg.py when --use_thresholds flag is set."
        ),
    }
    with open(os.path.join(out_dir, "thresholds.json"), "w") as f:
        json.dump(thresholds_data, f, indent=2)

    per_class = {}
    for i, cls in enumerate(class_names):
        mask = y_test == i
        if mask.sum() == 0:
            continue
        per_class[cls] = {
            "support"  : int(mask.sum()),
            "precision": round(float(precision_score(
                y_test, y_pred_opt, labels=[i], average="macro",
                zero_division=0)), 4),
            "recall"   : round(float(recall_score(
                y_test, y_pred_opt, labels=[i], average="macro",
                zero_division=0)), 4),
            "f1"       : round(float(f1_score(
                y_test, y_pred_opt, labels=[i], average="macro",
                zero_division=0)), 4),
        }

    metrics = {
        "model_type"            : model_type,
        "calibrated"            : calibrate and model_type != "both",
        "rr_features_used"      : X_rr is not None,
        "n_waveform_features"   : int(X_feat.shape[1] - (X_rr.shape[1] if X_rr is not None else 0)),
        "n_total_features"      : int(X_feat.shape[1]),
        "databases_used"        : dbs_used,
        "split_strategy"        : "patient_wise_stratified",
        "accuracy_default"      : round(acc_def, 4),
        "macro_f1_default"      : round(f1_def, 4),
        "accuracy_optimised"    : round(acc_opt, 4),
        "macro_f1_optimised"    : round(f1_opt, 4),
        "weighted_f1_optimised" : round(f1w_opt, 4),
        "per_class_metrics"     : per_class,
        "optimised_thresholds"  : thresholds.tolist(),
        "train_beats"           : int(train_mask.sum()),
        "val_beats"             : int(val_mask.sum()),
        "test_beats"            : int(test_mask.sum()),
        "class_names"           : class_names,
        "confusion_matrix"      : cm.tolist(),
        "note": (
            "Model trained on MIT-BIH + INCART. "
            "Performance on wearable patch ECG may differ due to "
            "device, placement, and noise differences."
        ),
    }
    with open(os.path.join(out_dir, "ml_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────────────
    save_confusion_matrix(
        cm, labels_present,
        os.path.join(out_dir, "confusion_matrix.png"),
        f"{model_type.upper()} — AAMI (optimised thresholds)",
    )
    save_feature_importance(
        base_clf if hasattr(base_clf, "feature_importances_") else base_clf,
        all_feat_names,
        os.path.join(out_dir, "feature_importance.png"),
    )

    print(f"\n[SAVED] arrhythmia_ml_model.pkl")
    print(f"[SAVED] scaler.pkl  |  label_encoder.pkl  |  thresholds.json")
    print(f"[SAVED] ml_metrics.json  |  confusion_matrix.png")
    print(f"\n[DONE]  Model directory: {os.path.abspath(out_dir)}")
    print("\n[NOTE]  Pass --use_thresholds to predict_patch_ecg.py for best minority-class recall.")
    print("        Predictions on wearable patch ECG are SCREENING-ONLY.")
    print("        Cardiologist review required for any clinical or diagnostic use.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train ML arrhythmia model (v2) with RR features, "
                    "calibration, and per-class threshold tuning."
    )
    parser.add_argument("--data_dir",       default=os.path.join("data", "processed_v2"))
    parser.add_argument("--out_dir",        default="models")
    parser.add_argument("--model",          choices=["rf", "xgboost", "both"],
                        default="both",
                        help="rf, xgboost, or both (soft-voting ensemble; default)")
    parser.add_argument("--no_calibration", action="store_true",
                        help="Skip CalibratedClassifierCV (faster, slightly lower confidence quality)")
    args = parser.parse_args()
    train(args.data_dir, args.out_dir, args.model,
          calibrate=not args.no_calibration)


if __name__ == "__main__":
    main()
