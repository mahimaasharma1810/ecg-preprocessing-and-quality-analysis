"""
prepare_dataset_v2.py
=====================
Improved dataset preparation that fixes the core problems in prepare_dataset.py:

FIX 1 — Add RR interval context as a SEPARATE feature alongside the waveform.
  S beats look almost identical to N beats in morphology.
  The key discriminator is the RR interval: PACs (S class) have a SHORT
  preceding RR and a compensatory long following RR.
  Without RR context, the CNN cannot reliably detect S class.
  → We save a separate rr_features.npy with 4 RR features per beat.
  → train_cnn_v2.py will use BOTH waveform + RR features.

FIX 2 — Multi-database support: MIT-BIH + INCART + Icentia11k.
  MIT-BIH:    48 records, 360 Hz — mostly N and some S/V
  INCART:     75 records, 257 Hz — resampled to 360 Hz
  Icentia11k: ~11,000 patients, 250 Hz — massive wearable dataset
  Combined:   Expanding the training diversity significantly.

FIX 3 — Better per-beat normalisation.
  Instead of z-scoring each beat independently (which removes amplitude info),
  we z-score relative to the RECORDING mean/std. This preserves relative
  amplitude differences between beat types.

FIX 4 — F and Q class handling.
  With INCART added, F and Q have enough samples.
  We cap maximum N beats per record to prevent extreme imbalance.

PowerShell usage:
    python prepare_dataset_v2.py                                  # uses both databases
    python prepare_dataset_v2.py --only_mitbih                    # MIT-BIH only
    python prepare_dataset_v2.py --mitbih_dir data/mitbih --incart_dir data/incart
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
from collections import Counter

warnings.filterwarnings("ignore")

try:
    import wfdb
    from scipy import signal as sp_signal
except ImportError:
    raise SystemExit("[ERROR] Install: pip install wfdb scipy")

# ─────────────────────────────────────────────────────────────────────────────
# AAMI label mapping (Simplified 3-class system)
# ─────────────────────────────────────────────────────────────────────────────
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # Normal
    "A": "S", "a": "S", "J": "S", "S": "S",               # Supraventricular
    "V": "V", "E": "V",                                    # Ventricular
    "F": "V",                                              # Fusion -> Ventricular (merge)
    "/": "N", "f": "N", "Q": "N",                         # Unknown/paced -> Normal (merge)
}
AAMI_CLASSES   = ["N", "S", "V"]
AAMI_CLASS_IDX = {c: i for i, c in enumerate(AAMI_CLASSES)}

# Target sampling rate — MIT-BIH native rate, INCART will be resampled to this
TARGET_FS = 360


def resample_signal_and_peaks(signal: np.ndarray, r_samples: np.ndarray,
                               fs_orig: float, fs_target: float):
    """Resample signal and scale R-peak positions accordingly."""
    if abs(fs_orig - fs_target) < 0.5:
        return signal, r_samples

    from math import gcd
    fs_orig_i  = int(round(fs_orig))
    fs_tgt_i   = int(round(fs_target))
    g          = gcd(fs_orig_i, fs_tgt_i)
    up, down   = fs_tgt_i // g, fs_orig_i // g
    resampled  = sp_signal.resample_poly(signal, up, down).astype(np.float32)

    scale         = fs_target / fs_orig
    r_resampled   = np.round(r_samples * scale).astype(int)
    r_resampled   = np.clip(r_resampled, 0, len(resampled) - 1)

    return resampled, r_resampled


def normalise_beat_recording_level(beat: np.ndarray,
                                    rec_mean: float,
                                    rec_std: float) -> np.ndarray:
    """
    Normalise beat relative to the RECORDING mean/std.
    This preserves relative amplitude between beat types (unlike per-beat z-score).
    PACs/PVCs often have different amplitudes from normal beats — we want that preserved.
    """
    if rec_std < 1e-8:
        return np.zeros_like(beat, dtype=np.float32)
    return ((beat - rec_mean) / rec_std).astype(np.float32)


def compute_rr_features(r_samples: np.ndarray, beat_idx: int,
                         fs: float) -> np.ndarray:
    """
    Compute 6 RR-interval features for a single beat at beat_idx.
    These are the KEY features for distinguishing S from N.

    Features:
      0: RR_prev (ms)           — interval from previous beat
      1: RR_next (ms)           — interval to next beat
      2: RR_ratio_prev_mean     — RR_prev / local mean RR  (< 0.8 = early beat = PAC/PVC)
      3: RR_ratio_next_mean     — RR_next / local mean RR  (> 1.2 = compensatory pause)
      4: RR_local_mean (ms)     — mean of surrounding 5 RR intervals
      5: RR_diff (ms)           — RR_next - RR_prev  (PAC: negative = early, then positive)
    """
    n = len(r_samples)
    ms_per_sample = 1000.0 / fs

    # Previous RR
    if beat_idx > 0:
        rr_prev = (r_samples[beat_idx] - r_samples[beat_idx - 1]) * ms_per_sample
    else:
        rr_prev = 800.0   # default normal RR

    # Next RR
    if beat_idx < n - 1:
        rr_next = (r_samples[beat_idx + 1] - r_samples[beat_idx]) * ms_per_sample
    else:
        rr_next = 800.0

    # Local mean (5 surrounding RRs, excluding extremes)
    lo = max(0, beat_idx - 3)
    hi = min(n - 1, beat_idx + 3)
    local_rrs = []
    for k in range(lo, hi):
        rr = (r_samples[k + 1] - r_samples[k]) * ms_per_sample
        # Only include physiologically plausible RRs (300–2000 ms)
        if 300 <= rr <= 2000:
            local_rrs.append(rr)
    rr_mean = float(np.mean(local_rrs)) if local_rrs else 800.0

    # Clamp to physiological range
    rr_prev = np.clip(rr_prev, 200, 2500)
    rr_next = np.clip(rr_next, 200, 2500)

    rr_ratio_prev = rr_prev / max(rr_mean, 1)
    rr_ratio_next = rr_next / max(rr_mean, 1)
    rr_diff       = rr_next - rr_prev

    return np.array([
        rr_prev, rr_next, rr_ratio_prev, rr_ratio_next, rr_mean, rr_diff
    ], dtype=np.float32)


def process_record(record_id: str, data_dir: str,
                   fs_native: float,
                   pre_ms: int, post_ms: int,
                   use_channel: int = 0,
                   max_normal_beats: int = None) -> dict:
    """
    Process a single record: load, resample if needed, segment beats,
    compute RR features, return dict of arrays.

    max_normal_beats: if set, randomly subsample N class beats to this limit
    (prevents MIT-BIH from drowning out rare classes)
    """
    record_path = os.path.join(data_dir, record_id)

    try:
        record = wfdb.rdrecord(record_path)
        ann    = wfdb.rdann(record_path, "atr")
    except Exception as e:
        return {"error": str(e)}

    # Pick channel (MLII for MIT-BIH ch0, Lead II for INCART ch1)
    n_channels = record.p_signal.shape[1]
    ch = min(use_channel, n_channels - 1)
    signal_raw = record.p_signal[:, ch].astype(np.float64)
    fs_rec     = float(record.fs)

    # Replace NaN with interpolation
    nan_mask = np.isnan(signal_raw)
    if nan_mask.any():
        signal_raw[nan_mask] = np.interp(
            np.where(nan_mask)[0],
            np.where(~nan_mask)[0],
            signal_raw[~nan_mask]
        )

    r_samples_orig = ann.sample.copy()

    # Resample to TARGET_FS if needed
    signal, r_samples = resample_signal_and_peaks(
        signal_raw, r_samples_orig, fs_rec, TARGET_FS
    )
    fs = TARGET_FS

    # Recording-level statistics for normalisation (FIX 3)
    rec_mean = float(np.mean(signal))
    rec_std  = float(np.std(signal))

    pre_samp  = int(round(pre_ms  / 1000.0 * fs))
    post_samp = int(round(post_ms / 1000.0 * fs))
    win_len   = pre_samp + post_samp

    beats, rr_feats, labels, kept_indices = [], [], [], []

    for beat_i, (peak, sym) in enumerate(zip(r_samples, ann.symbol)):
        aami = AAMI_MAP.get(sym)
        if aami is None:
            continue

        start = peak - pre_samp
        end   = peak + post_samp
        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != win_len:
            continue
        if not np.isfinite(beat).all():
            continue

        beat_norm  = normalise_beat_recording_level(beat, rec_mean, rec_std)
        rr_context = compute_rr_features(r_samples, beat_i, fs)

        beats.append(beat_norm)
        rr_feats.append(rr_context)
        labels.append(AAMI_CLASS_IDX[aami])
        kept_indices.append(beat_i)

    if not beats:
        return {"error": "no valid beats"}

    beats    = np.array(beats,    dtype=np.float32)
    rr_feats = np.array(rr_feats, dtype=np.float32)
    labels   = np.array(labels,   dtype=np.int32)

    # Optionally subsample Normal class (FIX 4)
    if max_normal_beats is not None:
        n_mask = labels == AAMI_CLASS_IDX["N"]
        n_count = int(n_mask.sum())
        if n_count > max_normal_beats:
            n_indices     = np.where(n_mask)[0]
            keep_n        = np.random.choice(n_indices, max_normal_beats, replace=False)
            non_n_indices = np.where(~n_mask)[0]
            keep_all      = np.sort(np.concatenate([keep_n, non_n_indices]))
            beats         = beats[keep_all]
            rr_feats      = rr_feats[keep_all]
            labels         = labels[keep_all]

    return {
        "beats":    beats,
        "rr_feats": rr_feats,
        "labels":   labels,
        "n_beats":  len(beats),
        "rec_id":   record_id,
    }


def load_record_ids(data_dir: str, recursive: bool = False) -> list:
    """
    Search for record IDs (.hea + .atr) in data_dir.
    If recursive=True, walks subdirectories (needed for Icentia11k).
    """
    ids = []
    if recursive:
        for root, dirs, files in os.walk(data_dir):
            for fname in sorted(files):
                if fname.endswith(".hea"):
                    rec_id = fname[:-4]
                    if os.path.exists(os.path.join(root, f"{rec_id}.atr")):
                        # Return path relative to data_dir for process_record's join
                        full_path = os.path.join(root, rec_id)
                        rel_path  = os.path.relpath(full_path, data_dir)
                        ids.append(rel_path.replace("\\", "/"))
    else:
        for fname in sorted(os.listdir(data_dir)):
            if fname.endswith(".hea"):
                rec_id = fname[:-4]
                if os.path.exists(os.path.join(data_dir, f"{rec_id}.atr")):
                    ids.append(rec_id)
    return ids


def build_dataset(mitbih_dir: str, incart_dir: str, icentia_dir: str,
                  out_dir: str, pre_ms: int, post_ms: int,
                  max_normal_per_record: int) -> None:

    os.makedirs(out_dir, exist_ok=True)

    # Collect records from each database
    sources = []
    if os.path.isdir(mitbih_dir):
        for rid in load_record_ids(mitbih_dir):
            sources.append(("mitbih", rid, mitbih_dir, 360, 0))
        print(f"[INFO] MIT-BIH records found: {len([s for s in sources if s[0]=='mitbih'])}")

    if os.path.isdir(incart_dir):
        for rid in load_record_ids(incart_dir):
            # INCART: use channel 1 (Lead II equivalent)
            sources.append(("incart", rid, incart_dir, 257, 1))
        print(f"[INFO] INCART records found: {len([s for s in sources if s[0]=='incart'])}")

    if os.path.isdir(icentia_dir):
        # Icentia11k: recursive search, 250 Hz, single channel
        icentia_ids = load_record_ids(icentia_dir, recursive=True)
        for rid in icentia_ids:
            sources.append(("icentia", rid, icentia_dir, 250, 0))
        print(f"[INFO] Icentia11k records found: {len(icentia_ids)}")
    else:
        print(f"[WARN] Icentia11k directory not found: {icentia_dir}")

    if not sources:
        raise FileNotFoundError("No records found in any database directory.")

    print(f"\n[INFO] Total records to process : {len(sources)}")
    print(f"[INFO] Target sampling rate      : {TARGET_FS} Hz")
    print(f"[INFO] Beat window               : -{pre_ms} ms / +{post_ms} ms")
    print(f"[INFO] Max Normal beats/record   : {max_normal_per_record}\n")

    all_beats, all_rr, all_labels, all_rec_ids, all_sources = [], [], [], [], []

    for i, (src, rid, data_dir, fs_native, channel) in enumerate(sources, 1):
        tag = f"[{i:03d}/{len(sources)}] [{src.upper():6s}] {rid}"
        print(f"  {tag} ...", end="  ")

        np.random.seed(42)   # reproducible subsampling
        result = process_record(
            rid, data_dir, fs_native, pre_ms, post_ms,
            use_channel=channel,
            max_normal_beats=max_normal_per_record,
        )

        if "error" in result:
            print(f"ERROR — {result['error']}")
            continue

        all_beats.append(result["beats"])
        all_rr.append(result["rr_feats"])
        all_labels.append(result["labels"])
        all_rec_ids.extend([f"{src}_{rid}"] * result["n_beats"])
        all_sources.extend([src] * result["n_beats"])

        # Per-record class distribution (brief)
        cnt = Counter(result["labels"].tolist())
        dist = " | ".join(f"{AAMI_CLASSES[k]}={cnt.get(k,0)}" for k in range(len(AAMI_CLASSES)))
        print(f"{result['n_beats']:5d} beats  [{dist}]")

    if not all_beats:
        raise RuntimeError("No beats extracted from any record.")

    # Stack everything
    X        = np.concatenate(all_beats,  axis=0)
    RR       = np.concatenate(all_rr,     axis=0)
    y        = np.concatenate(all_labels, axis=0)
    rec_ids  = np.array(all_rec_ids,      dtype=str)
    src_ids  = np.array(all_sources,      dtype=str)

    # Class distribution report
    counts = Counter(y.tolist())
    print(f"\n{'='*60}")
    print("COMBINED CLASS DISTRIBUTION")
    print(f"{'='*60}")
    total = len(y)
    for idx, cls in enumerate(AAMI_CLASSES):
        n   = counts.get(idx, 0)
        pct = n / total * 100
        bar = "█" * min(40, max(1, int(40 * n / max(counts.values(), default=1))))
        print(f"  {cls}  {n:8,}  ({pct:5.1f}%)  {bar}")
    print(f"\n  Total beats : {total:,}")
    print(f"  Beat window : {X.shape[1]} samples")
    print(f"  RR features : {RR.shape[1]} per beat")

    # Save
    np.save(os.path.join(out_dir, "beat_segments.npy"), X)
    np.save(os.path.join(out_dir, "rr_features.npy"),   RR)
    np.save(os.path.join(out_dir, "labels.npy"),         y)
    np.save(os.path.join(out_dir, "record_ids.npy"),     rec_ids)
    np.save(os.path.join(out_dir, "source_ids.npy"),     src_ids)

    metadata = {
        "databases_used":     list(set(all_sources)),
        "sampling_rate_hz":   TARGET_FS,
        "pre_ms":             pre_ms,
        "post_ms":            post_ms,
        "window_samples":     int(X.shape[1]),
        "rr_feature_count":   int(RR.shape[1]),
        "rr_feature_names":   ["rr_prev_ms", "rr_next_ms", "rr_ratio_prev_mean",
                               "rr_ratio_next_mean", "rr_local_mean_ms", "rr_diff_ms"],
        "total_beats":        int(total),
        "total_records":      len(sources),
        "aami_classes":       AAMI_CLASSES,
        "class_distribution": {AAMI_CLASSES[k]: int(v) for k, v in sorted(counts.items())},
        "normalisation":      "recording-level z-score (preserves relative amplitude)",
        "max_normal_per_record": max_normal_per_record,
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[SAVED] beat_segments.npy  → {X.shape}")
    print(f"[SAVED] rr_features.npy    → {RR.shape}")
    print(f"[SAVED] labels.npy         → {y.shape}")
    print(f"[SAVED] record_ids.npy     → {rec_ids.shape}")
    print(f"[SAVED] metadata.json")
    print(f"\n[DONE] Output: {os.path.abspath(out_dir)}")
    print("\nNext step: python train_cnn_v2.py")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare MIT-BIH + INCART + Icentia11k dataset for arrhythmia training (v2)"
    )
    parser.add_argument("--mitbih_dir",  default=os.path.join("data", "mitbih"))
    parser.add_argument("--incart_dir",  default=os.path.join("data", "incart"))
    parser.add_argument("--icentia_dir", default=os.path.join("data", "icentia11k"))
    parser.add_argument("--out_dir",     default=os.path.join("data", "processed_v2"))
    parser.add_argument("--pre_ms",      type=int, default=200)
    parser.add_argument("--post_ms",     type=int, default=400)
    parser.add_argument(
        "--max_normal_per_record", type=int, default=400,
        help="Max N beats to keep per record (prevents class imbalance). Default: 400"
    )
    parser.add_argument(
        "--only_mitbih", action="store_true",
        help="Only use MIT-BIH (disables INCART and Icentia11k)"
    )
    args = parser.parse_args()

    if args.only_mitbih:
        args.incart_dir  = "__disabled__"
        args.icentia_dir = "__disabled__"

    build_dataset(
        args.mitbih_dir, args.incart_dir, args.icentia_dir,
        args.out_dir, args.pre_ms, args.post_ms,
        args.max_normal_per_record,
    )


if __name__ == "__main__":
    main()
