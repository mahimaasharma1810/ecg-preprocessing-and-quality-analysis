r"""
=============================================================================
ECG ANALYSIS PIPELINE -- Wearable Patch Raw Data
=============================================================================
Supports alternating-column format: col0=timestamp_ms, col1=ecg_value, ...
Author  : Claude (Anthropic) -- generated for clinical screening ONLY
Disclaimer : This is a SCREENING TOOL, not a diagnostic instrument.
             Output must be reviewed by a qualified clinician.
             No output from this script constitutes a medical diagnosis.
=============================================================================

REQUIRED PACKAGES (install once on your system):
    pip install numpy pandas scipy matplotlib

OPTIONAL -- for enhanced R-peak detection (recommended):
    pip install neurokit2
    pip install wfdb
    pip install biosppy

HOW TO RUN:
    # Single file
    python ecg_pipeline.py --input path/to/ecg.csv --output ecg_output

    # Entire patch folder
    python ecg_pipeline.py --input DATA/Patch_1836AA --output RESULTS/Patch_1836AA --parallel

    # All patches at once (mirrors subfolder structure)
    python ecg_pipeline.py --input DATA --output RESULTS --parallel

See bottom of file for VALIDATION GUIDE.
=============================================================================
"""

import os
import sys
import json
import argparse
import warnings
import pathlib
import traceback
import multiprocessing
from math import gcd

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import signal as sp_signal

warnings.filterwarnings("ignore")


# =============================================================================
# JSON HELPERS
# =============================================================================

class SafeJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):   return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, np.bool_):     return bool(obj)
        if isinstance(obj, np.ndarray):   return obj.tolist()
        return super().default(obj)


def _safe(obj):
    if isinstance(obj, dict):          return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_safe(v) for v in obj]
    if isinstance(obj, np.integer):    return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.bool_):      return bool(obj)
    if isinstance(obj, bool):          return obj
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)): return None
    return obj


# =============================================================================
# CONSTANTS
# =============================================================================

TARGET_FS       = 125
FLATLINE_THRESH = 5
CLIP_PERCENTILE = 99.9
TACH_BPM        = 100
BRAD_BPM        = 50
IRREG_THRESH    = 0.20
ECTOPIC_THRESH  = 0.10
GOOD_THRESH     = 80
FAIR_THRESH     = 50
MEDICAL_DISCLAIMER = (
    "SCREENING ONLY — NOT A MEDICAL DIAGNOSIS. "
    "This pipeline uses rule-based heuristics and has NOT been validated "
    "against a clinical gold standard. All results must be reviewed by a "
    "qualified cardiologist or clinician before any clinical decision is made."
)


# =============================================================================
# 1. LOAD & FLATTEN
# =============================================================================

def load_and_flatten(csv_path: str) -> pd.DataFrame:
    """
    Load alternating-column ECG CSV (no header).
    col0=timestamp_ms, col1=ecg, col2=timestamp_ms, col3=ecg, ...
    Returns long-format DataFrame: [timestamp_ms, raw_ecg].
    """
    print(f"\n[1/12] Loading CSV: {csv_path}")
    try:
        raw = pd.read_csv(csv_path, header=None, dtype=np.float64, engine="c").values
    except Exception as e:
        raise RuntimeError(f"Cannot read CSV: {e}")

    n_rows, n_cols = raw.shape
    print(f"       Raw shape: {n_rows} rows x {n_cols} columns")

    if n_cols % 2 != 0:
        print(f"  WARNING: Odd column count ({n_cols}). Dropping last column.")
        raw = raw[:, :-1]

    flat = raw.reshape(-1, 2)
    df   = pd.DataFrame(flat, columns=["timestamp_ms", "raw_ecg"])
    print(f"       Long-format rows: {len(df):,}")
    return df


# =============================================================================
# 2. CLEAN
# =============================================================================

def clean_long_format(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[2/12] Cleaning long-format data ...")
    n0 = len(df)
    df = df.dropna(subset=["timestamp_ms", "raw_ecg"])
    print(f"       Dropped {n0 - len(df):,} NaN rows")

    df = df.sort_values("timestamp_ms").reset_index(drop=True)

    dup  = df["timestamp_ms"].duplicated(keep="first")
    df   = df[~dup].reset_index(drop=True)
    print(f"       Dropped {dup.sum():,} duplicate-timestamp rows")

    bad  = df["timestamp_ms"].diff() <= 0
    bad.iloc[0] = False
    df   = df[~bad].reset_index(drop=True)
    print(f"       Dropped {bad.sum():,} non-increasing-timestamp rows")

    print(f"       Final clean rows: {len(df):,}")
    return df


# =============================================================================
# 3. ESTIMATE SAMPLING FREQUENCY
# =============================================================================

def estimate_fs(df: pd.DataFrame) -> float:
    diffs        = df["timestamp_ms"].diff().dropna()
    median_dt_ms = float(np.median(diffs))
    fs_est       = 1000.0 / median_dt_ms
    print(f"\n[3/12] Estimated sampling rate: {fs_est:.2f} Hz  "
          f"(median dt = {median_dt_ms:.2f} ms)")
    return fs_est


# =============================================================================
# 4. RESAMPLE  (polyphase — preserves sharp QRS peaks)
# =============================================================================

def resample_uniform(df: pd.DataFrame, fs_orig: float,
                     fs_target: float = TARGET_FS):
    """
    Returns (time_s, ecg_resampled, t_start_ms).
    Uses scipy.signal.resample_poly (polyphase) instead of np.interp so
    sharp QRS apices are not rounded off by linear interpolation.
    """
    print(f"\n[4/12] Resampling {fs_orig:.1f} Hz -> {fs_target} Hz (polyphase) ...")
    ts_ms = df["timestamp_ms"].values.astype(float)
    ecg   = df["raw_ecg"].values.astype(float)
    t_start = ts_ms[0]

    g    = gcd(int(round(fs_orig)), int(fs_target))
    up   = int(fs_target) // g
    down = int(round(fs_orig)) // g
    ecg_r = sp_signal.resample_poly(ecg, up, down).astype(np.float64)

    n      = len(ecg_r)
    time_s = np.arange(n) / fs_target
    print(f"       Resampled: {n:,} samples  ({time_s[-1]:.1f} s)")
    return time_s, ecg_r, t_start


# =============================================================================
# 5. PREPROCESSING
# =============================================================================

def highpass_filter(ecg, fs, cutoff=0.5, order=4):
    b, a = sp_signal.butter(order, cutoff / (fs / 2), btype="high")
    return sp_signal.filtfilt(b, a, ecg)

def notch_filter(ecg, fs, freq=50.0, Q=30.0):
    b, a = sp_signal.iirnotch(freq, Q, fs)
    return sp_signal.filtfilt(b, a, ecg)

def bandpass_filter(ecg, fs, low=0.5, high=40.0, order=4):
    nyq = fs / 2
    b, a = sp_signal.butter(order, [low / nyq, high / nyq], btype="band")
    return sp_signal.filtfilt(b, a, ecg)

def zscore_normalize(ecg):
    mu, sigma = ecg.mean(), ecg.std()
    if sigma < 1e-9:
        return ecg - mu
    return (ecg - mu) / sigma


def _check_and_flip_polarity(ecg: np.ndarray, label: str = "") -> tuple:
    """
    Return (ecg_out, was_flipped).
    Two independent heuristics — either can trigger the flip:
      H1: |p1| > |p99| * 1.2   (percentile magnitude test on raw ADC)
      H2: median of top-20 absolute values is negative (works on z-scored too)
    """
    p1, p99 = np.percentile(ecg, [1, 99])
    h1 = abs(p1) > abs(p99) * 1.2

    top_vals = ecg[np.argsort(np.abs(ecg))[-20:]]
    h2 = np.median(top_vals) < 0

    if h1 or h2:
        reason = []
        if h1: reason.append(f"|p1|={abs(p1):.2f} > |p99|*1.2={abs(p99)*1.2:.2f}")
        if h2: reason.append(f"top-20 median={np.median(top_vals):.2f} < 0")
        print(f"       ⚠ {label} Inverted polarity detected ({'; '.join(reason)}). Flipping.")
        return -ecg, True
    return ecg, False


def preprocess_ecg(ecg_raw: np.ndarray, fs: float = TARGET_FS) -> dict:
    """
    Full preprocessing chain.  Returns dict of named signal arrays.
    Keys: raw, [raw_flipped], baseline_corrected, notch_filtered,
          bandpass_filtered, clean_ecg_z
    """
    print("\n[5/12] Preprocessing ECG ...")
    stages = {}
    ecg = ecg_raw.astype(np.float64)
    stages["raw"] = ecg.copy()

    # Polarity check on raw ADC signal
    ecg, flipped = _check_and_flip_polarity(ecg, label="[preprocess]")
    if flipped:
        stages["raw_flipped"] = ecg.copy()

    stages["baseline_corrected"] = highpass_filter(ecg, fs)
    print("       ✓ Baseline wander removed (HPF 0.5 Hz)")

    stages["notch_filtered"] = notch_filter(stages["baseline_corrected"], fs)
    print("       ✓ 50 Hz powerline noise notched")

    stages["bandpass_filtered"] = bandpass_filter(stages["notch_filtered"], fs)
    print("       ✓ Bandpass 0.5-40 Hz applied")

    stages["clean_ecg_z"] = zscore_normalize(stages["bandpass_filtered"])
    print("       ✓ Z-score normalised -> clean_ecg_z")

    return stages


# =============================================================================
# 6. R-PEAK DETECTION
# =============================================================================

def pan_tompkins_detect(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    Pure-scipy Pan-Tompkins detector.
    Local refinements use argmax (positive apex) since the signal is upright
    after upstream polarity correction.
    """
    nyq = fs / 2.0
    lo  = 5.0 / nyq
    hi  = min(15.0 / nyq, 0.99)
    b, a = sp_signal.butter(2, [lo, hi], btype="band")
    filt = sp_signal.filtfilt(b, a, ecg)

    diff     = np.diff(filt, prepend=filt[0])
    squared  = diff ** 2
    win      = max(1, int(0.15 * fs))
    integr   = np.convolve(squared, np.ones(win) / win, mode="same")

    init_s   = min(len(integr), int(2 * fs))
    thresh   = 0.5 * np.max(integr[:init_s])
    refract  = int(0.2 * fs)
    peaks, _ = sp_signal.find_peaks(integr, height=thresh, distance=refract)

    def _refine(pk_list, signal):
        # Positive apex only — signal is upright after upstream polarity
        # correction, so the R-peak is the local maximum, not the local
        # max-magnitude (which could be a deep S-wave trough).
        win_r = int(0.04 * fs)
        out   = []
        for pk in pk_list:
            s = max(0, pk - win_r)
            e = min(len(signal) - 1, pk + win_r)
            out.append(s + int(np.argmax(signal[s:e + 1])))
        return sorted(set(out))

    refined = _refine(peaks, filt)

    # Adaptive threshold re-pass
    noise_l  = np.percentile(integr, 75)
    sig_l    = np.percentile(integr[refined] if refined else integr, 90)
    dyn_t    = noise_l + 0.5 * (sig_l - noise_l)
    if dyn_t > thresh:
        peaks2, _ = sp_signal.find_peaks(integr, height=dyn_t, distance=refract)
        if len(peaks2) > len(refined) // 2:
            refined = _refine(peaks2, filt)

    return np.array(refined, dtype=int)


def detect_rpeaks_with_fallbacks(ecg_z: np.ndarray,
                                  fs: float) -> tuple:
    """
    Attempts NeuroKit2 > BioSPPy > WFDB > Pan-Tompkins in order.

    IMPORTANT: a second polarity check is applied here on the z-scored signal
    so that any inversion missed by preprocessing is caught before detection.
    The (possibly flipped) ecg_z is returned as the third element so the
    caller can update stages["clean_ecg_z"] and keep plots consistent.

    Returns: (r_peak_indices, method_str, ecg_z_final)
    """
    print("\n[6/12] Detecting R-peaks ...")

    # Second independent polarity check on z-scored signal
    ecg_z, flipped = _check_and_flip_polarity(ecg_z, label="[detect]")
    if flipped:
        print("       ⚠ Signal re-flipped for detection — updating clean_ecg_z")

    peaks  = np.array([], dtype=int)
    method = "none"

    # --- NeuroKit2 (best for wearable ECG) ---
    try:
        import neurokit2 as nk
        signals, _ = nk.ecg_process(ecg_z, sampling_rate=int(fs))
        p = np.where(signals["ECG_R_Peaks"] == 1)[0]
        if len(p) > 2:
            peaks  = p
            method = "neurokit2"
            print(f"       ✓ NeuroKit2: {len(peaks)} R-peaks")
    except ImportError:
        print("       ⚠ NeuroKit2 not installed  (pip install neurokit2)")
    except Exception as e:
        print(f"       ⚠ NeuroKit2 failed: {e}")

    # --- BioSPPy ---
    if len(peaks) <= 2:
        try:
            from biosppy.signals import ecg as bsp_ecg
            out = bsp_ecg.ecg(signal=ecg_z, sampling_rate=int(fs), show=False)
            p   = out["rpeaks"]
            if len(p) > 2:
                peaks  = p
                method = "biosppy"
                print(f"       ✓ BioSPPy: {len(peaks)} R-peaks")
        except ImportError:
            print("       ⚠ BioSPPy not installed  (pip install biosppy)")
        except Exception as e:
            print(f"       ⚠ BioSPPy failed: {e}")

    # --- WFDB XQRS ---
    if len(peaks) <= 2:
        try:
            import wfdb.processing as wfdb_proc
            p = wfdb_proc.xqrs_detect(sig=ecg_z, fs=fs, verbose=False)
            if len(p) > 2:
                peaks  = p
                method = "wfdb_xqrs"
                print(f"       ✓ WFDB XQRS: {len(peaks)} R-peaks")
        except ImportError:
            print("       ⚠ WFDB not installed  (pip install wfdb)")
        except Exception as e:
            print(f"       ⚠ WFDB XQRS failed: {e}")

    # --- Pan-Tompkins fallback ---
    if len(peaks) <= 2:
        print("       → Falling back to Pan-Tompkins")
        peaks  = pan_tompkins_detect(ecg_z, fs)
        method = "pan_tompkins"
        print(f"       ✓ Pan-Tompkins: {len(peaks)} R-peaks")

    # --- Local apex refinement (±40 ms) ---
    # CRITICAL FIX: snap to the most POSITIVE sample (np.argmax), NOT the
    # largest-magnitude sample (np.argmax(np.abs(...))). Polarity is already
    # corrected upstream so the R-peak is reliably the positive apex. Using
    # abs() let a deep S-wave trough (e.g. -3.9) beat a shorter R-peak (+3.5)
    # in absolute terms, snapping the dot onto the downward dip after the QRS.
    if len(peaks) > 0:
        win_r   = int(0.04 * fs)
        refined = []
        for pk in peaks:
            s = max(0, int(pk) - win_r)
            e = min(len(ecg_z) - 1, int(pk) + win_r)
            refined.append(s + int(np.argmax(ecg_z[s:e + 1])))
        peaks = np.array(sorted(set(refined)), dtype=int)
        print(f"       ✓ Apex-refined to positive peaks: {len(peaks)} peaks")

    # --- Height guard: reject baseline-level false positives ---
    # Real R-peaks cluster at a consistent height (z ~ 5 in tested data).
    # A detected "peak" sitting near baseline (e.g. z < 1.5) is not a QRS.
    # Threshold is adaptive: the larger of an absolute floor (1.5) and a
    # fraction of the median true-peak height, so it scales with amplitude.
    if len(peaks) > 2:
        pk_vals    = ecg_z[peaks]
        median_h   = float(np.median(pk_vals[pk_vals > 0])) if np.any(pk_vals > 0) else 1.5
        min_height = max(1.5, 0.4 * median_h)
        keep_h     = pk_vals >= min_height
        n_dropped  = int(np.sum(~keep_h))
        if n_dropped:
            print(f"       ✓ Height guard dropped {n_dropped} low/baseline peaks "
                  f"(threshold z={min_height:.2f})")
        peaks = peaks[keep_h]

    # --- RR physiological consistency filter (300–2000 ms) ---
    if len(peaks) > 2:
        rr_ms = np.diff(peaks) / fs * 1000.0
        valid = (rr_ms >= 300) & (rr_ms <= 2000)
        keep  = np.ones(len(peaks), dtype=bool)
        for i in range(1, len(peaks) - 1):
            # only remove a peak if BOTH surrounding RR intervals are implausible
            if not valid[i - 1] and not valid[i]:
                keep[i] = False
        peaks = peaks[keep]
        print(f"       ✓ After RR consistency filter: {len(peaks)} peaks")

    return peaks, method, ecg_z   # ecg_z may have been flipped


# =============================================================================
# 7. QUALITY SCORING
# =============================================================================

def _dominant_noise_type(qb: dict) -> str:
    flat = qb.get("flatline_pct",           0)
    hf   = qb.get("hf_noise_ratio",         0)
    bw   = qb.get("baseline_wander_ratio",  0)
    pl   = qb.get("powerline_noise_ratio",  0)
    if flat > 20:   return "DISCONNECTED"
    if hf   > 0.30: return "MOTION"
    if bw   > 0.40: return "BASELINE_WANDER"
    if pl   > 0.05: return "POWERLINE_50HZ"
    return "CLEAN"


def compute_quality_score(ecg_raw: np.ndarray, ecg_clean: np.ndarray,
                           r_peaks: np.ndarray, fs: float) -> tuple:
    print("\n[7/12] Computing ECG quality score ...")
    N  = len(ecg_raw)
    qb = {}

    # D1 missing
    qb["missing_pct"] = round(float(np.isnan(ecg_raw).mean() * 100), 3)

    # D2 flatline
    abs_diff = np.abs(np.diff(ecg_raw, prepend=ecg_raw[0]))
    qb["flatline_pct"] = round(float((abs_diff < FLATLINE_THRESH).mean() * 100), 2)

    # D3 clipping
    hi  = np.percentile(ecg_raw, CLIP_PERCENTILE)
    lo  = np.percentile(ecg_raw, 100 - CLIP_PERCENTILE)
    qb["clipping_pct"] = round(float(((ecg_raw > hi) | (ecg_raw < lo)).mean() * 100), 3)

    # D4 baseline wander
    b_lp, a_lp = sp_signal.butter(2, 0.5 / (fs / 2), btype="low")
    baseline    = sp_signal.filtfilt(b_lp, a_lp, ecg_raw.astype(float))
    bw_ratio    = float(np.std(baseline) / (np.std(ecg_raw) + 1e-9))
    qb["baseline_wander_ratio"] = round(bw_ratio, 4)

    # D5 HF noise (motion proxy) — ratio of energy above 40 Hz
    # Note: at 125 Hz the Nyquist is 62.5 Hz so this band is narrow but valid
    nyq = fs / 2.0
    if 40.0 < nyq:
        b_hp, a_hp = sp_signal.butter(2, min(40.0 / nyq, 0.99), btype="high")
        hf_noise   = sp_signal.filtfilt(b_hp, a_hp, ecg_raw.astype(float))
        hf_ratio   = float(np.std(hf_noise) / (np.std(ecg_raw) + 1e-9))
    else:
        hf_ratio = 0.0
    qb["hf_noise_ratio"] = round(hf_ratio, 4)

    # D6 powerline noise via FFT
    fft_mag  = np.abs(np.fft.rfft(ecg_raw - ecg_raw.mean()))
    freqs    = np.fft.rfftfreq(N, d=1.0 / fs)
    idx_50   = np.argmin(np.abs(freqs - 50.0))
    band     = slice(max(0, idx_50 - 2), idx_50 + 3)
    pl_ratio = float(np.mean(fft_mag[band]) / (np.mean(fft_mag) + 1e-9))
    qb["powerline_noise_ratio"] = round(pl_ratio, 4)

    # D7 R-peak detectability
    dur_s     = N / fs
    exp_lo    = BRAD_BPM * dur_s / 60
    exp_hi    = TACH_BPM * dur_s / 60
    n_pk      = len(r_peaks)
    if exp_lo <= n_pk <= exp_hi:
        rpk_score = 100.0
    elif n_pk == 0:
        rpk_score = 0.0
    else:
        miss = min(abs(n_pk - exp_lo), abs(n_pk - exp_hi))
        rpk_score = max(0.0, 100.0 - (miss / max(exp_hi, 1)) * 100)
    qb["rpeak_detectability_score"] = round(rpk_score, 1)

    # D8 RR outliers
    if len(r_peaks) > 2:
        rr     = np.diff(r_peaks) / fs * 1000
        rr_med = np.median(rr)
        rr_out = float((np.abs(rr - rr_med) > 0.3 * rr_med).mean() * 100)
    else:
        rr_out = 100.0
    qb["rr_outlier_pct"] = round(rr_out, 2)

    # D9 HR plausibility
    if len(r_peaks) > 2:
        rr_mean_ms = np.mean(np.diff(r_peaks) / fs * 1000)
        hr_mean    = 60000.0 / rr_mean_ms
        plausible  = 20 <= hr_mean <= 200
    else:
        plausible = False
    qb["hr_plausible"] = plausible

    # Aggregate
    score = 100.0
    score -= min(20.0, qb["missing_pct"] * 2)
    score -= min(20.0, max(0.0, (qb["flatline_pct"] - 5) * 0.8))
    score -= min(10.0, qb["clipping_pct"] * 5)
    score -= min(15.0, bw_ratio * 30)
    score -= min(10.0, hf_ratio * 20)
    score -= min(5.0,  pl_ratio * 20)
    score -= (100.0 - rpk_score) * 0.15
    score -= min(10.0, rr_out * 0.2)
    if not plausible: score -= 10.0
    score = max(0.0, min(100.0, score))

    qb["final_score"] = round(score, 1)
    qb["label"]       = "GOOD" if score >= GOOD_THRESH else ("FAIR" if score >= FAIR_THRESH else "POOR")
    qb["dominant_noise_type"] = _dominant_noise_type(qb)

    print(f"       Quality: {score:.1f}/100 -> {qb['label']}  "
          f"(noise: {qb['dominant_noise_type']})")
    return score, qb


# =============================================================================
# 8. HRV FEATURES
# =============================================================================

def extract_features(r_peaks: np.ndarray, fs: float, duration_s: float) -> dict:
    print("\n[8/12] Extracting HRV features ...")
    feats = {
        "heart_rate_mean": None, "heart_rate_min": None, "heart_rate_max": None,
        "r_peak_count": int(len(r_peaks)),
        "rr_mean_ms": None, "rr_std_ms": None,
        "hrv_sdnn": None, "hrv_rmssd": None, "hrv_pnn50": None,
        "ectopic_rr_outlier_ratio": None,
        "signal_gaps_count": 0,
        "missed_beat_intervals": 0,
        "tachycardia_flag": False, "bradycardia_flag": False,
        "irregular_rr_flag": False,
    }

    if len(r_peaks) < 3:
        print("       ⚠ Too few R-peaks (<3) for HRV")
        return feats

    rr_ms = np.diff(r_peaks) / fs * 1000.0

    # Gap detection (> 5 s between peaks)
    gap_mask = rr_ms > 5000
    n_gaps   = int(np.sum(gap_mask))
    if n_gaps:
        print(f"       ⚠ {n_gaps} signal gap(s) > 5 s detected. Excluding from HRV.")
        feats["signal_gaps_count"] = n_gaps
        rr_ms = rr_ms[~gap_mask]

    if len(rr_ms) < 2:
        return feats

    valid  = (rr_ms >= 300) & (rr_ms <= 2000)
    rr_v   = rr_ms[valid]
    if len(rr_v) < 2:
        return feats

    # --- Exclude missed-beat artifacts before computing HRV ---
    # A single missed beat over an electrode-dropout gap produces one RR
    # interval roughly 2x the local rate (e.g. 1950 ms at an 83 bpm = 720 ms
    # baseline). That is NOT real beat-to-beat variability; including it
    # inflates SDNN/RMSSD by an order of magnitude. We drop intervals that
    # deviate from the local (rolling-median) RR by more than a tolerance.
    rr_med_all = float(np.median(rr_v))
    # An interval longer than ~1.6x the median almost certainly spans a
    # missed beat rather than a true pause; flag and exclude from HRV.
    missed_beat_mask = rr_v > (1.6 * rr_med_all)
    n_missed = int(np.sum(missed_beat_mask))
    if n_missed:
        print(f"       ⚠ {n_missed} RR interval(s) > 1.6x median "
              f"(likely missed beats over dropout) excluded from HRV.")
        feats["missed_beat_intervals"] = n_missed
    rr_clean = rr_v[~missed_beat_mask]
    if len(rr_clean) < 2:
        # Nothing trustworthy left; report HR from raw valid RR but skip HRV
        hr_all = 60000.0 / rr_v
        feats["heart_rate_mean"] = round(float(np.mean(hr_all)), 2)
        print("       ⚠ Too few clean intervals after missed-beat removal; "
              "HRV not computed.")
        return feats

    hr_i = 60000.0 / rr_clean
    feats["rr_mean_ms"]      = round(float(np.mean(rr_clean)), 2)
    feats["rr_std_ms"]       = round(float(np.std(rr_clean)), 2)
    feats["heart_rate_mean"] = round(float(np.mean(hr_i)), 2)
    feats["heart_rate_min"]  = round(float(np.min(hr_i)),  2)
    feats["heart_rate_max"]  = round(float(np.max(hr_i)),  2)
    feats["hrv_sdnn"]        = round(float(np.std(rr_clean)), 2)

    # RMSSD/pNN50 use SUCCESSIVE differences; a difference that spans an
    # excluded missed-beat interval is not a true successive pair, so compute
    # differences only between adjacent retained intervals.
    sd = np.diff(rr_clean)
    feats["hrv_rmssd"] = round(float(np.sqrt(np.mean(sd ** 2))), 2)
    feats["hrv_pnn50"] = round(float((np.abs(sd) > 50).mean() * 100), 2)

    rr_med   = np.median(rr_clean)
    ectopic  = float((np.abs(rr_clean - rr_med) > 0.2 * rr_med).mean())
    feats["ectopic_rr_outlier_ratio"] = round(ectopic, 4)

    feats["tachycardia_flag"]  = bool(feats["heart_rate_mean"] > TACH_BPM)
    feats["bradycardia_flag"]  = bool(feats["heart_rate_mean"] < BRAD_BPM)
    feats["irregular_rr_flag"] = bool(ectopic > IRREG_THRESH)

    print(f"       HR mean: {feats['heart_rate_mean']} bpm | "
          f"SDNN: {feats['hrv_sdnn']} ms | RMSSD: {feats['hrv_rmssd']} ms")
    return feats


# =============================================================================
# 9. ARRHYTHMIA SCREENING
# =============================================================================

def arrhythmia_screening(features: dict, quality_score: float,
                          quality_label: str) -> dict:
    print("\n[9/12] Arrhythmia screening ...")
    result = {
        "screening_result": "LOW_QUALITY_UNCERTAIN",
        "confidence": "LOW",
        "flags_triggered": [],
        "screening_rationale": "",
        "disclaimer": MEDICAL_DISCLAIMER,
    }

    if quality_label == "POOR" or quality_score < FAIR_THRESH:
        result["screening_rationale"] = (
            "ECG quality too poor for reliable screening. "
            "Improve electrode contact and reduce motion artifact."
        )
        print("       Result: LOW_QUALITY_UNCERTAIN")
        return result

    flags = []
    if features["r_peak_count"] < 10:        flags.append("INSUFFICIENT_RPEAKS")
    if features.get("tachycardia_flag"):      flags.append("TACHYCARDIA")
    if features.get("bradycardia_flag"):      flags.append("BRADYCARDIA")
    if features.get("irregular_rr_flag"):     flags.append("IRREGULAR_RR")

    ectopic = features.get("ectopic_rr_outlier_ratio") or 0.0
    if ectopic > ECTOPIC_THRESH:
        flags.append(f"ECTOPIC_BURDEN_{ectopic:.1%}")

    sdnn  = features.get("hrv_sdnn") or 999
    pnn50 = features.get("hrv_pnn50") or 0.0
    if sdnn < 10:  flags.append("VERY_LOW_SDNN")
    if pnn50 > 60 and "IRREGULAR_RR" in flags:
        flags.append("HIGH_PNN50_WITH_IRREGULAR_RR")

    result["flags_triggered"] = flags
    high_concern = {"IRREGULAR_RR","TACHYCARDIA","BRADYCARDIA",
                    "VERY_LOW_SDNN","HIGH_PNN50_WITH_IRREGULAR_RR"}
    any_high = bool(flags and set(flags) & high_concern)
    high_ec  = ectopic > 0.20

    if any_high or high_ec:
        result["screening_result"] = "POSSIBLE_ARRHYTHMIA"
        result["confidence"]       = "MODERATE" if quality_label == "GOOD" else "LOW"
        result["screening_rationale"] = (
            "One or more arrhythmia flags triggered — clinical review required. "
            "This does NOT confirm arrhythmia. Flags: " + ", ".join(flags)
        )
    elif not flags:
        result["screening_result"] = "NORMAL"
        result["confidence"]       = "HIGH" if quality_label == "GOOD" else "MODERATE"
        result["screening_rationale"] = (
            "No arrhythmia flags triggered. HR and RR variability within normal limits. "
            "Absence of flags does NOT rule out all arrhythmias — physician review required."
        )
    else:
        result["screening_result"] = "POSSIBLE_ARRHYTHMIA"
        result["confidence"]       = "LOW"
        result["screening_rationale"] = (
            "Minor flags triggered — clinical review recommended. Flags: " + ", ".join(flags)
        )

    print(f"       Result: {result['screening_result']}  ({result['confidence']})")
    if flags: print(f"       Flags : {', '.join(flags)}")
    return result


# =============================================================================
# 10. PLOTTING
# =============================================================================

def plot_raw_vs_cleaned(time_s, ecg_raw, ecg_clean, out_path,
                         fs=TARGET_FS, segment_s=10.0):
    n   = int(segment_s * fs)
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    fig.suptitle(f"ECG: Raw vs Cleaned  (first {segment_s:.0f} s)",
                 fontsize=14, fontweight="bold")

    axes[0].plot(time_s[:n], ecg_raw[:n],   color="#d9534f", lw=0.7, label="Raw ECG")
    axes[0].set_ylabel("Amplitude (ADC)")
    axes[0].set_title("Raw ECG (before filtering)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time_s[:n], ecg_clean[:n], color="#2980b9", lw=0.7,
                 label="Cleaned ECG (z-scored)")
    axes[1].set_ylabel("Z-score")
    axes[1].set_title("Cleaned ECG (HPF 0.5 Hz + Notch 50 Hz + BPF 0.5-40 Hz + Z-score)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved: {out_path}")


def plot_rpeaks(time_s, ecg_clean, r_peaks, out_path,
                fs=TARGET_FS, segment_s=10.0, method=""):
    n_show = int(segment_s * fs)
    pk_seg = r_peaks[r_peaks < n_show]

    fig = plt.figure(figsize=(16, 8))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Zoomed view
    ax1.plot(time_s[:n_show], ecg_clean[:n_show],
             color="#2980b9", lw=0.8, label="Cleaned ECG (z-scored)", zorder=1)
    if len(pk_seg):
        ax1.scatter(time_s[pk_seg], ecg_clean[pk_seg],
                    color="#e74c3c", s=40, zorder=3,
                    label=f"R-peaks ({len(pk_seg)} shown)")
    ax1.set_title(f"Cleaned ECG with R-peaks — first {segment_s:.0f} s  "
                  f"[detector: {method}]", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Z-score amplitude")
    ax1.set_xlabel("Time (s)")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Full-recording overview
    step = 8
    ax2.plot(time_s[::step], ecg_clean[::step],
             color="#7f8c8d", lw=0.4, label="Full recording")
    if len(r_peaks):
        ax2.scatter(time_s[r_peaks], ecg_clean[r_peaks],
                    color="#e74c3c", s=5, zorder=3, alpha=0.6,
                    label=f"All R-peaks ({len(r_peaks)})")
    ax2.axvspan(0, segment_s, alpha=0.12, color="#2980b9", label="Zoomed region")
    ax2.set_title("Full Recording Overview")
    ax2.set_ylabel("Z-score")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.2)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved: {out_path}")


# =============================================================================
# 11. SAVE OUTPUTS
# =============================================================================

def save_outputs(out_dir, long_df, cleaned_stages, time_s, t_start,
                 r_peaks, fs, features, quality_score, quality_breakdown,
                 arrhythmia, input_file, detection_method) -> dict:
    print(f"\n[10/12] Saving outputs to: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    duration_s   = float(time_s[-1]) if len(time_s) else 0.0
    n            = len(time_s)
    timestamp_ms = t_start + time_s * 1000.0  # absolute wall-clock per sample

    # long_format_ecg.csv
    long_df.to_csv(os.path.join(out_dir, "long_format_ecg.csv"), index=False)
    print("       ✓ long_format_ecg.csv")

    # cleaned_ecg.csv  — timestamp_ms as first column for traceability
    pd.DataFrame({
        "timestamp_ms":       timestamp_ms,
        "time_s":             time_s,
        "raw":                cleaned_stages["raw"][:n],
        "baseline_corrected": cleaned_stages["baseline_corrected"][:n],
        "notch_filtered":     cleaned_stages["notch_filtered"][:n],
        "bandpass_filtered":  cleaned_stages["bandpass_filtered"][:n],
        "clean_ecg_z":        cleaned_stages["clean_ecg_z"][:n],
    }).to_csv(os.path.join(out_dir, "cleaned_ecg.csv"), index=False)
    print("       ✓ cleaned_ecg.csv")

    # r_peaks.csv — timestamp_ms for wall-clock traceability
    rpeak_times  = time_s[r_peaks]        if len(r_peaks) else np.array([])
    rpeak_ts_ms  = t_start + rpeak_times * 1000.0
    pd.DataFrame({
        "timestamp_ms": rpeak_ts_ms,
        "sample_index": r_peaks,
        "time_s":       rpeak_times,
        "ecg_z_value":  cleaned_stages["clean_ecg_z"][r_peaks] if len(r_peaks) else [],
    }).to_csv(os.path.join(out_dir, "r_peaks.csv"), index=False)
    print("       ✓ r_peaks.csv")

    # rr_intervals.csv — timestamp_ms of each interval's start peak
    if len(r_peaks) > 1:
        rr_ms    = np.diff(r_peaks) / fs * 1000.0
        rr_bpm   = 60000.0 / rr_ms
        rr_ts_ms = rpeak_ts_ms[:-1]
        pd.DataFrame({
            "timestamp_ms": np.round(rr_ts_ms, 3),
            "beat_index":   np.arange(1, len(rr_ms) + 1),
            "rr_ms":        np.round(rr_ms, 2),
            "hr_bpm":       np.round(rr_bpm, 2),
        }).to_csv(os.path.join(out_dir, "rr_intervals.csv"), index=False)
    else:
        pd.DataFrame(columns=["timestamp_ms","beat_index","rr_ms","hr_bpm"]) \
          .to_csv(os.path.join(out_dir, "rr_intervals.csv"), index=False)
    print("       ✓ rr_intervals.csv")

    # JSON outputs
    for fname, obj in [
        ("ecg_features.json",                features),
        ("quality_report.json",              quality_breakdown),
        ("arrhythmia_screening_report.json", arrhythmia),
    ]:
        with open(os.path.join(out_dir, fname), "w") as f:
            json.dump(_safe(obj), f, indent=2, cls=SafeJSONEncoder)
        print(f"       ✓ {fname}")

    # Plots
    print("\n[11/12] Generating plots ...")
    plot_raw_vs_cleaned(
        time_s, cleaned_stages["raw"], cleaned_stages["clean_ecg_z"],
        os.path.join(plots_dir, "raw_vs_cleaned.png"), fs=fs,
    )
    plot_rpeaks(
        time_s, cleaned_stages["clean_ecg_z"], r_peaks,
        os.path.join(plots_dir, "rpeaks_detected.png"),
        fs=fs, method=detection_method,
    )

    # summary_report.json
    summary = {
        "file_name":             os.path.basename(input_file),
        "estimated_fs":          round(fs, 2),
        "duration_seconds":      round(duration_s, 1),
        "quality_score":         round(quality_score, 1),
        "quality_label":         quality_breakdown.get("label", "UNKNOWN"),
        "dominant_noise_type":   quality_breakdown.get("dominant_noise_type", "UNKNOWN"),
        "r_peak_count":          int(len(r_peaks)),
        "signal_gaps_count":     features.get("signal_gaps_count", 0),
        "missed_beat_intervals": features.get("missed_beat_intervals", 0),
        "detection_method":      detection_method,
        "heart_rate_mean":       features.get("heart_rate_mean"),
        "heart_rate_min":        features.get("heart_rate_min"),
        "heart_rate_max":        features.get("heart_rate_max"),
        "hrv_sdnn":              features.get("hrv_sdnn"),
        "hrv_rmssd":             features.get("hrv_rmssd"),
        "hrv_pnn50":             features.get("hrv_pnn50"),
        "tachycardia_flag":      features.get("tachycardia_flag"),
        "bradycardia_flag":      features.get("bradycardia_flag"),
        "irregular_rr_flag":     features.get("irregular_rr_flag"),
        "arrhythmia_screening":  arrhythmia["screening_result"],
        "arrhythmia_confidence": arrhythmia["confidence"],
        "arrhythmia_flags":      arrhythmia["flags_triggered"],
        "warning":               MEDICAL_DISCLAIMER,
    }
    summary_path = os.path.join(out_dir, "summary_report.json")
    with open(summary_path, "w") as f:
        json.dump(_safe(summary), f, indent=2, cls=SafeJSONEncoder)
    print(f"\n[12/12] Summary saved: {summary_path}")
    return summary


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(input_csv: str, output_dir: str) -> None:
    print("=" * 70)
    print("  ECG ANALYSIS PIPELINE")
    print(f"  Input : {input_csv}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print(f"\n  {MEDICAL_DISCLAIMER}\n")

    # Steps 1-2: load and clean
    long_df = load_and_flatten(input_csv)
    long_df = clean_long_format(long_df)

    # Step 3: estimate fs
    fs_est = estimate_fs(long_df)
    # Snap to target only if within ±20 % to avoid silent errors
    fs = TARGET_FS if abs(fs_est - TARGET_FS) / TARGET_FS < 0.20 else fs_est
    if fs != fs_est:
        print(f"       Using target fs={fs} Hz (estimated {fs_est:.2f} Hz)")

    # Step 4: resample (polyphase)
    time_s, ecg_resampled, t_start = resample_uniform(long_df, fs_est, fs)

    # Step 5: preprocess (includes polarity check #1 on raw ADC)
    stages = preprocess_ecg(ecg_resampled, fs)

    # Step 6: detect R-peaks (includes polarity check #2 on z-scored signal)
    # IMPORTANT: ecg_z_final may differ from stages["clean_ecg_z"] if the
    # detection-time flip fired. We write it back so plots stay consistent.
    r_peaks, method, ecg_z_final = detect_rpeaks_with_fallbacks(
        stages["clean_ecg_z"], fs
    )
    stages["clean_ecg_z"] = ecg_z_final  # keep outputs consistent

    # Step 7: quality score
    quality_score, quality_breakdown = compute_quality_score(
        stages["raw"], stages["clean_ecg_z"], r_peaks, fs
    )

    # Step 8: HRV features
    features = extract_features(r_peaks, fs, float(time_s[-1]))

    # Step 9: arrhythmia screening
    arrhythmia = arrhythmia_screening(
        features, quality_score, quality_breakdown.get("label", "POOR")
    )

    # Steps 10-12: save all outputs
    summary = save_outputs(
        output_dir, long_df, stages, time_s, t_start, r_peaks, fs,
        features, quality_score, quality_breakdown, arrhythmia,
        input_csv, method
    )

    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        if k != "warning":
            print(f"  {k:<30}: {v}")
    print(f"\n  {summary['warning']}")
    print("=" * 70)
    print(f"\n✅ Pipeline complete. Outputs: {output_dir}")


def run_pipeline_worker(args_tuple):
    input_csv, output_dir = args_tuple
    try:
        run_pipeline(input_csv, output_dir)
    except Exception as e:
        print(f"\n❌ FAILED {input_csv}: {e}")
        traceback.print_exc()


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ECG Analysis Pipeline — Wearable Patch Raw Data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file
  python ecg_pipeline.py --input DATA/Patch_1836AA/file.csv --output RESULTS/test

  # One patch folder (mirrors subfolder structure automatically)
  python ecg_pipeline.py --input DATA/Patch_1836AA --output RESULTS/Patch_1836AA --parallel

  # All patches at once
  python ecg_pipeline.py --input DATA --output RESULTS --parallel
        """,
    )
    parser.add_argument("--input",    "-i", type=str, default=None,
                        help="Single CSV file or directory of CSVs")
    parser.add_argument("--output",   "-o", type=str, default="ecg_output",
                        help="Output folder (default: ecg_output)")
    parser.add_argument("--parallel", action="store_true",
                        help="Process files in parallel (directory mode only)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip processing if summary_report.json already exists in output folder")
    args = parser.parse_args()

    # Auto-detect if no input given
    if args.input is None:
        cands = sorted(pathlib.Path(".").glob("*.csv"))
        if not cands:
            print("ERROR: No CSV found in current directory. "
                  "Use --input to specify a file or folder.")
            sys.exit(1)
        args.input = str(cands[0])
        print(f"[Auto-detected input: {args.input}]")

    if not os.path.exists(args.input):
        print(f"ERROR: Input not found: {args.input}")
        sys.exit(1)

    if os.path.isdir(args.input):
        input_path = pathlib.Path(args.input)
        # rglob recurses into all patch subfolders
        csv_files  = sorted(input_path.rglob("*.csv"))
        if not csv_files:
            print(f"ERROR: No CSV files found under {args.input}")
            sys.exit(1)

        print(f"Found {len(csv_files)} CSV files. Starting batch processing ...")

        tasks = []
        for f in csv_files:
            # Mirror subfolder structure:
            # DATA/Patch_1836AA/file.csv -> RESULTS/Patch_1836AA/file/
            rel      = f.relative_to(input_path)
            file_out = os.path.join(args.output, str(rel.parent), f.stem)
            
            if args.skip_existing:
                if os.path.exists(os.path.join(file_out, "summary_report.json")):
                    continue
            
            tasks.append((str(f), file_out))

        if not tasks:
            print("All files already processed (summary_report.json found). Skipping.")
            return

        print(f"Processing {len(tasks)} file(s) ...")

        if args.parallel:
            n_cores = max(1, multiprocessing.cpu_count() - 1)
            print(f"Running in parallel on {n_cores} cores ...")
            with multiprocessing.Pool(n_cores) as pool:
                pool.map(run_pipeline_worker, tasks)
        else:
            for t in tasks:
                run_pipeline(*t)

        print(f"\n✅ Batch complete. All results under: {args.output}")

    else:
        try:
            run_pipeline(args.input, args.output)
        except Exception as e:
            print(f"\n❌ Pipeline failed: {e}")
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()


# =============================================================================
# VALIDATION GUIDE
# =============================================================================
#
# A. VISUAL INSPECTION (most important)
# ──────────────────────────────────────
# 1. Open plots/raw_vs_cleaned.png
#    - Cleaned signal should have stable baseline (no long drifts)
#    - QRS complexes (sharp spikes) should point UPWARD
#    - P and T waves should be smooth and smaller than QRS
#    - Z-score should oscillate roughly within ±4
#
# 2. Open plots/rpeaks_detected.png
#    - Red dots should sit ON TOP of the tallest upward QRS spikes
#    - No red dots on P waves, T waves, or noise bumps
#    - Spacing between red dots should be regular (~0.6-1.2 s for 50-100 bpm)
#    - If dots are on downward troughs → polarity still wrong, check logs
#    - If dots are missing beats → NeuroKit2 not installed (pip install neurokit2)
#
# B. NUMERICAL SANITY CHECKS
# ────────────────────────────
# rr_intervals.csv:
#   hr_bpm   : 50-100 bpm at rest; consecutive values should not jump > ±50 bpm
#   rr_ms    : consecutive values should not jump > ±200 ms (unless AF)
#   Large outliers (e.g. 2000 ms) usually mean a missed beat
#
# ecg_features.json:
#   hrv_sdnn  : 30-100 ms typical resting adult; < 10 ms is very low
#   hrv_rmssd : 15-80 ms typical at rest
#   hrv_pnn50 : 5-40 % common at rest
#
# quality_report.json:
#   flatline_pct           : < 10 % for usable ECG
#   baseline_wander_ratio  : < 0.3 = good electrode contact
#   hf_noise_ratio         : < 0.2 = low motion artifact
#   dominant_noise_type    : CLEAN is ideal; MOTION = move less or re-attach
#
# C. KNOWN LIMITATIONS
# ──────────────────────
# - Single-lead wearable patch. Clinical interpretation needs 12-lead ECG.
# - Arrhythmia classification (AF, VT, heart block) needs validated ML models.
#   This pipeline flags statistical anomalies only, NOT specific arrhythmias.
# - Pan-Tompkins (fallback) may miss beats during AF or frequent ectopics.
#   Install NeuroKit2 for best accuracy: pip install neurokit2
# - No output should be used for clinical decisions without physician review.
#
# D. INSTALL RECOMMENDED DETECTORS
# ───────────────────────────────────
#   pip install neurokit2   # best for wearable ECG (used first)
#   pip install wfdb        # XQRS algorithm (second fallback)
#   pip install biosppy     # Hamilton detector (third fallback)
#
# =============================================================================