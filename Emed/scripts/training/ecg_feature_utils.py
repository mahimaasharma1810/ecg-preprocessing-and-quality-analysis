"""
ecg_feature_utils.py
====================
Single source of truth for ML feature extraction.

Imported by train_ml_v2.py (training) and predict_patch_ecg.py (inference).
Feature count / order / semantics are identical in both paths; the scaler
fitted during training will therefore never see a shape mismatch at inference.

Waveform feature inventory (41 scalars)
----------------------------------------
Section  1 — Amplitude stats      (5)  max min mean std range
Section  2 — Energy / L1          (2)  sum(x²) sum(|x|)
Section  3 — Shape                (2)  skewness kurtosis
Section  4 — Zero-crossing rate   (1)
Section  5 — Percentiles          (5)  p10 p25 p50 p75 p90
Section  6 — Quarter-energy       (2)  q1_frac q1_q4_ratio
Section  7 — Key samples          (4)  rpeak_pos mid q1 q3
Section  8 — Regional energy      (3)  p_region qrs_post t_region
Section  9 — QRS width proxy      (1)
Section 10 — Hjorth parameters    (3)  activity mobility complexity
Section 11 — Derivative stats     (3)  max_slope min_slope mean_abs_slope
Section 12 — Autocorrelation      (3)  lag1 lag2 lag3
Section 13 — Spectral             (5)  centroid spread lf mf dom_amp
Section 14 — L/R symmetry         (2)  diff ratio
Total                             41

RR-interval features (6 scalars, matching prepare_dataset_v2.py exactly)
--------------------------------------------------------------------------
  0  rr_prev_ms       — interval from previous R-peak to this one (ms)
  1  rr_next_ms       — interval from this R-peak to the next one (ms)
  2  rr_ratio_prev    — rr_prev / local_mean  (< 0.85 → early beat = PAC/PVC)
  3  rr_ratio_next    — rr_next / local_mean  (> 1.15 → compensatory pause)
  4  rr_local_mean_ms — mean of ±3 physiologically plausible RRs (ms)
  5  rr_diff_ms       — rr_next − rr_prev     (PAC: negative, then positive)

Feature names
-------------
WAVEFORM_FEATURE_NAMES  — 41-element list
RR_FEATURE_NAMES        — 6-element list
ALL_FEATURE_NAMES       — 47-element list (waveform + RR)
"""

import numpy as np

try:
    from scipy import stats as _sp_stats
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Public feature-name lists
# ---------------------------------------------------------------------------

WAVEFORM_FEATURE_NAMES = [
    # 1 — Amplitude (5)
    "max", "min", "mean", "std", "range",
    # 2 — Energy (2)
    "energy", "l1",
    # 3 — Shape (2)
    "skewness", "kurtosis",
    # 4 — ZCR (1)
    "zcr",
    # 5 — Percentiles (5)
    "p10", "p25", "p50", "p75", "p90",
    # 6 — Quarter energy (2)
    "q1_energy_frac", "q1_q4_ratio",
    # 7 — Key samples (4)
    "rpeak_pos", "mid_sample", "q1_sample", "q3_sample",
    # 8 — Regional energy (3)
    "p_energy", "qrs_energy", "t_energy",
    # 9 — QRS width proxy (1)
    "qrs_width_proxy",
    # 10 — Hjorth (3)
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
    # 11 — Derivative (3)
    "max_slope", "min_slope", "mean_abs_slope",
    # 12 — Autocorrelation (3)
    "ac_lag1", "ac_lag2", "ac_lag3",
    # 13 — Spectral (5)
    "spec_centroid", "spec_spread", "spec_lf", "spec_mf", "spec_dom_amp",
    # 14 — Symmetry (2)
    "lr_diff", "lr_ratio",
]  # 41 names

RR_FEATURE_NAMES = [
    "rr_prev_ms", "rr_next_ms",
    "rr_ratio_prev", "rr_ratio_next",
    "rr_local_mean_ms", "rr_diff_ms",
]  # 6 names — must match prepare_dataset_v2.py order

ALL_FEATURE_NAMES = WAVEFORM_FEATURE_NAMES + RR_FEATURE_NAMES  # 47

N_WAVEFORM_FEATURES = len(WAVEFORM_FEATURE_NAMES)   # 41
N_RR_FEATURES       = len(RR_FEATURE_NAMES)          #  6
N_TOTAL_FEATURES    = len(ALL_FEATURE_NAMES)          # 47


# ---------------------------------------------------------------------------
# Waveform feature extraction (41 scalars per beat)
# ---------------------------------------------------------------------------

def _safe_skew_kurt(beat: np.ndarray):
    if _HAS_SCIPY:
        return float(_sp_stats.skew(beat)), float(_sp_stats.kurtosis(beat))
    mu  = beat.mean()
    std = beat.std() + 1e-8
    s   = float(np.mean(((beat - mu) / std) ** 3))
    k   = float(np.mean(((beat - mu) / std) ** 4) - 3.0)
    return s, k


def extract_waveform_features(beat: np.ndarray) -> np.ndarray:
    """
    Extract 41 scalar features from a single normalised beat window.

    Window layout (for a 216-sample window at 360 Hz — adapt as needed):
        [0 .. 71]   pre-R  region  (P-wave typically in last ~50 samples)
        [72]        R-peak vicinity
        [73 .. 215] post-R region  (ST, T-wave in first ~100 samples)
    """
    n    = len(beat)
    q1   = n // 4
    half = n // 2

    feats = []

    # 1 — Amplitude stats (5)
    feats.append(beat.max())
    feats.append(beat.min())
    feats.append(beat.mean())
    feats.append(beat.std())
    feats.append(beat.max() - beat.min())

    # 2 — Energy & L1 (2)
    feats.append(float(np.sum(beat ** 2)))
    feats.append(float(np.sum(np.abs(beat))))

    # 3 — Skewness & kurtosis (2)
    skew, kurt = _safe_skew_kurt(beat)
    feats.append(skew)
    feats.append(kurt)

    # 4 — Zero-crossing rate (1)
    feats.append(float(np.sum(np.diff(np.sign(beat)) != 0) / max(n - 1, 1)))

    # 5 — Percentiles (5)
    feats.extend(np.percentile(beat, [10, 25, 50, 75, 90]).tolist())

    # 6 — Quarter-energy ratios (2)
    e_q1 = float(np.sum(beat[:q1]       ** 2) + 1e-8)
    e_q2 = float(np.sum(beat[q1:half]   ** 2) + 1e-8)
    e_q3 = float(np.sum(beat[half:3*q1] ** 2) + 1e-8)
    e_q4 = float(np.sum(beat[3*q1:]     ** 2) + 1e-8)
    feats.append(e_q1 / (e_q1 + e_q2 + e_q3 + e_q4))
    feats.append(e_q1 / e_q4)

    # 7 — Key sample positions (4)
    peak_idx = int(np.argmax(np.abs(beat)))
    feats.append(float(peak_idx / n))
    feats.append(float(beat[half]))
    feats.append(float(beat[q1]))
    feats.append(float(beat[3 * q1]))

    # 8 — Regional energy: P-proxy, QRS-post, T-proxy (3)
    p_end   = max(0,  half - n // 6)
    t_start = min(n,  half + n // 8)
    t_end   = min(n,  half + n // 3)
    feats.append(float(np.sum(beat[p_end:half]       ** 2) + 1e-8))
    feats.append(float(np.sum(beat[half:half + n//8] ** 2) + 1e-8))
    feats.append(float(np.sum(beat[t_start:t_end]    ** 2) + 1e-8))

    # 9 — QRS width proxy (1)
    threshold    = 0.5 * beat.max()
    above_thresh = int(np.sum(beat > threshold)) if beat.max() > 0 else 0
    feats.append(float(above_thresh / n))

    # 10 — Hjorth parameters (3)
    d1         = np.diff(beat)
    d2         = np.diff(d1)
    activity   = float(np.var(beat)  + 1e-8)
    mobility   = float(np.sqrt(np.var(d1) / activity))
    complexity = float(np.sqrt(np.var(d2) / (np.var(d1) + 1e-8))
                       / (mobility + 1e-8))
    feats.append(activity)
    feats.append(mobility)
    feats.append(complexity)

    # 11 — Derivative stats (3)
    feats.append(float(np.max(d1)))
    feats.append(float(np.min(d1)))
    feats.append(float(np.mean(np.abs(d1))))

    # 12 — Autocorrelation at lags 1–3 (3)
    norm_beat = beat - beat.mean()
    var_beat  = np.var(beat) + 1e-8
    for lag in (1, 2, 3):
        ac = float(np.mean(norm_beat[:-lag] * norm_beat[lag:])) / var_beat
        feats.append(ac)

    # 13 — Spectral features (5)
    fft_mag   = np.abs(np.fft.rfft(beat, n=min(n, 128)))
    freqs     = np.fft.rfftfreq(min(n, 128))
    fft_mag2  = fft_mag ** 2 + 1e-12
    total_pwr = fft_mag2.sum()
    centroid  = float(np.sum(freqs * fft_mag2) / total_pwr)
    spread    = float(np.sqrt(np.sum((freqs - centroid) ** 2 * fft_mag2)
                              / total_pwr))
    feats.append(centroid)
    feats.append(spread)
    feats.append(float(fft_mag2[:3].sum()  / total_pwr))
    feats.append(float(fft_mag2[3:8].sum() / total_pwr))
    feats.append(float(fft_mag.max()))

    # 14 — Left/right symmetry around R-peak (2)
    pre_half  = beat[:half]
    post_half = beat[half:half * 2] if half * 2 <= n else beat[half:]
    min_len   = min(len(pre_half), len(post_half))
    if min_len > 0:
        diff_lr  = float(np.mean(
            np.abs(pre_half[:min_len][::-1] - post_half[:min_len])))
        ratio_lr = float((np.sum(pre_half  ** 2) + 1e-8)
                         / (np.sum(post_half ** 2) + 1e-8))
    else:
        diff_lr, ratio_lr = 0.0, 1.0
    feats.append(diff_lr)
    feats.append(ratio_lr)

    assert len(feats) == N_WAVEFORM_FEATURES, \
        f"BUG: expected {N_WAVEFORM_FEATURES} waveform features, got {len(feats)}"
    return np.array(feats, dtype=np.float32)


def build_feature_matrix(X_beats: np.ndarray,
                          X_rr: np.ndarray = None) -> np.ndarray:
    """
    Extract features for all beats and optionally append RR features.

    Parameters
    ----------
    X_beats : (n_beats, window_size)
    X_rr    : (n_beats, 6) or None — pre-computed RR features from
              prepare_dataset_v2.py or compute_rr_features_inference().

    Returns
    -------
    (n_beats, n_features)  where n_features is 41 (no RR) or 47 (with RR).
    """
    wf = np.array([extract_waveform_features(b) for b in X_beats],
                  dtype=np.float32)
    if X_rr is not None and X_rr.shape[0] == len(X_beats) and X_rr.shape[1] > 0:
        print(f"[INFO] Appending {X_rr.shape[1]} RR-interval features per beat")
        return np.concatenate([wf, X_rr.astype(np.float32)], axis=1)
    return wf


# ---------------------------------------------------------------------------
# RR feature computation for inference
# Matches prepare_dataset_v2.py compute_rr_features() exactly.
# Feature order: [rr_prev, rr_next, ratio_prev, ratio_next, local_mean, diff]
# ---------------------------------------------------------------------------

def compute_rr_features_inference(r_peaks: np.ndarray,
                                   valid_peaks: np.ndarray,
                                   fs: float) -> np.ndarray:
    """
    Compute 6 RR-interval features per beat for use at inference time.

    Feature order matches prepare_dataset_v2.py so the rr_scaler.pkl fitted
    during training can be applied directly:

      0  rr_prev_ms       interval from previous R-peak to this one (ms)
      1  rr_next_ms       interval from this R-peak to the next (ms)
      2  rr_ratio_prev    rr_prev / local_mean  (PAC → < 0.85)
      3  rr_ratio_next    rr_next / local_mean  (compensatory pause → > 1.15)
      4  rr_local_mean_ms mean of ±3 physiologically plausible RRs (ms)
      5  rr_diff_ms       rr_next − rr_prev     (PAC: negative then positive)

    Parameters
    ----------
    r_peaks     : all detected R-peak sample indices (may include gated peaks).
    valid_peaks : R-peak indices that survived SNR gating (subset of r_peaks).
    fs          : sampling frequency in Hz.
    """
    ms_per_sample = 1000.0 / fs
    n             = len(valid_peaks)
    feats         = np.zeros((n, N_RR_FEATURES), dtype=np.float32)

    for i in range(n):
        # rr_prev: from previous valid peak to this one
        if i > 0:
            rr_prev = (valid_peaks[i] - valid_peaks[i - 1]) * ms_per_sample
        else:
            rr_prev = 800.0

        # rr_next: from this valid peak to the next one
        if i < n - 1:
            rr_next = (valid_peaks[i + 1] - valid_peaks[i]) * ms_per_sample
        else:
            rr_next = 800.0

        # Local mean: ±3 beats, excluding physiologically implausible RRs
        lo = max(0, i - 3)
        hi = min(n - 1, i + 3)
        local_rrs = []
        for k in range(lo, hi):
            rr = (valid_peaks[k + 1] - valid_peaks[k]) * ms_per_sample
            if 300.0 <= rr <= 2000.0:
                local_rrs.append(rr)
        rr_mean = float(np.mean(local_rrs)) if local_rrs else 800.0

        # Clamp to physiological range (matches prepare_dataset_v2.py)
        rr_prev = float(np.clip(rr_prev, 200.0, 2500.0))
        rr_next = float(np.clip(rr_next, 200.0, 2500.0))

        feats[i] = [
            rr_prev,
            rr_next,
            rr_prev / max(rr_mean, 1.0),   # ratio_prev
            rr_next / max(rr_mean, 1.0),   # ratio_next
            rr_mean,
            rr_next - rr_prev,             # diff
        ]

    return feats
