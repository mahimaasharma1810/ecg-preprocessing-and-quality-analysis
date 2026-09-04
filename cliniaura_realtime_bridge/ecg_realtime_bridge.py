"""
Real-time ECG preprocessing bridge.

Polls the central vitals DB (via the Mac-mini sqlite proxy) for each tracked
device's latest raw ECG burst, dedupes duplicate-timestamp samples, resamples
from ProRhythm's native rate onto the pipeline's TARGET_FS via
to_target_rate(), runs it through the real validated pipeline's
apply_filter_chain() (ECG_PIPELINE/ecg_pipeline/ecg_pipeline_core.py --
median-baseline removal -> highpass -> 50Hz notch -> 0.5-40Hz bandpass ->
EMG-suppression Kalman), and writes the filtered signal into a small
dedicated table that server.js reads for the live dashboard chart.

See Task 1 validation report (2026-08-15, ecg_validation_task1.png) for why
the resample/dedupe steps are required -- filtering raw ProRhythm samples
directly at an assumed fs=125 (this file's original behavior) produced
implausible HR/RR values; the fix here was validated against the same real
captured segment (Patient 1 / edge id 1806) before this file was changed.

This does NOT touch the raw `vitals.ecg_data` column or any other existing
table -- additive only, same convention as nano_distributor.py's routing log.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent / "ECG_PIPELINE" / "ecg_pipeline"))
from ecg_pipeline_core import apply_filter_chain, to_target_rate  # noqa: E402

PROXY_URL = "http://100.88.14.55:5001"
FS = 125.0  # TARGET_FS the filter chain expects -- a resample target, NOT ProRhythm's own rate
# ProRhythm's native rate, per ecg_pipeline_core.py's own device-command parser
# (_prorhythm_fs_from_command, default_fs=100.0) and its Stage-3 comments
# ("ProRhythm's 100Hz -> Nyquist 50Hz"). Confirmed empirically in the Task 1
# validation report: batch-implied rate ~89Hz, far closer to 100Hz than 125Hz.
# Filtering raw ProRhythm samples directly at FS=125 (skipping this resample)
# was the root cause of the implausible HR/RR results found in that report.
PRORHYTHM_NATIVE_FS = 100.0
POLL_INTERVAL_S = 1.0

# Raw edge device ids currently tracked (kept in sync with server.js's
# EDGE_TO_DB_ID_MAP by hand -- see FINDINGS.md F6 on why that's a known risk).
TRACKED_RAW_IDS = ["1806", "1791", "1805", "1049", "1789", "1795"]

_last_seen_id = {}  # raw_id -> last vitals.id already processed, skip re-filtering unchanged rows


def db_run(query, params=None):
    r = requests.post(f"{PROXY_URL}/run", json={"query": query, "params": params or []}, timeout=10)
    r.raise_for_status()
    return r.json()


def db_get(query, params=None):
    r = requests.post(f"{PROXY_URL}/get", json={"query": query, "params": params or []}, timeout=10)
    r.raise_for_status()
    return r.json().get("data")


def ensure_table():
    db_run("""
        CREATE TABLE IF NOT EXISTS ecg_filtered_live (
            patient_id TEXT PRIMARY KEY,
            ecg_filtered TEXT,
            ecg_ts TEXT,
            source_vitals_id INTEGER,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)


def process_one(raw_id: str) -> bool:
    # ecg_raw_live is upserted directly by each Nano's prorithm_websocket_server.py
    # (push_ecg_to_central) at ingest time -- this is the real-time source now,
    # not vitals.ecg_data, which nothing in the live /analyze path ever writes.
    row = db_get(
        "SELECT ecg_raw, ecg_ts, updated_at FROM ecg_raw_live WHERE patient_id = ?",
        [raw_id],
    )
    if not row or not row.get("ecg_raw"):
        return False

    if _last_seen_id.get(raw_id) == row["updated_at"]:
        return False  # already filtered this exact burst

    try:
        raw = np.array(json.loads(row["ecg_raw"]), dtype=float)
        ts_raw = row.get("ecg_ts")
        ts = np.array(json.loads(ts_raw), dtype=float) if ts_raw else None
    except (ValueError, TypeError):
        print(f"[bridge] {raw_id}: unparseable ecg_raw/ecg_ts at updated_at={row['updated_at']}")
        return False

    if raw.size < 15:
        return False  # apply_filter_chain's downstream filters need enough taps to settle

    # Real per-sample device timestamps are required to resample correctly --
    # without them there's no way to know the true native rate for THIS burst,
    # so skip rather than silently guess (that guess was the original bug).
    if ts is None or ts.size != raw.size:
        print(f"[bridge] {raw_id}: missing/mismatched ecg_ts (raw={raw.size}, ts={0 if ts is None else ts.size}), skipping")
        return False

    # Device clock resolution collapses multiple real samples onto the same
    # millisecond (confirmed in Task 1: ~51% of consecutive sorted samples
    # share an identical ts, up to 14 samples/ms). Sort, then merge exact
    # duplicate timestamps by averaging -- to_target_rate's linear
    # interpolation needs strictly distinct x-values.
    order = np.argsort(ts)
    ts_sorted, raw_sorted = ts[order], raw[order]
    uniq_ts, inverse = np.unique(ts_sorted, return_inverse=True)
    if uniq_ts.size < ts_sorted.size:
        sums = np.zeros(uniq_ts.size)
        counts = np.zeros(uniq_ts.size)
        np.add.at(sums, inverse, raw_sorted)
        np.add.at(counts, inverse, 1)
        raw_dedup = sums / counts
    else:
        raw_dedup = raw_sorted
    ts_dedup = uniq_ts

    if ts_dedup.size < 15 or (ts_dedup[-1] - ts_dedup[0]) <= 0:
        return False

    # Stage 3: resample from ProRhythm's native rate onto the pipeline's
    # TARGET_FS=125Hz uniform grid using the real (deduped) timestamps.
    # apply_filter_chain assumes a uniform TARGET_FS grid -- calling it
    # directly on raw irregularly-timed samples (the previous behavior here)
    # silently ran every filter cutoff and R-peak timing window at the wrong
    # effective rate.
    resampled, t_resampled = to_target_rate(raw_dedup, ts_dedup, fs_nominal=PRORHYTHM_NATIVE_FS, target_fs=FS)

    if resampled.size < 15:
        return False

    # ProRhythm's device-side ecg_clean output is already bandpass-filtered
    # (confirmed with the patch team). Do not run another filter chain on top
    # of it: the Kalman EMG-suppression stage was erasing real QRS complexes
    # in the wearable signal. Keep resampling only for this controlled path.
    filtered = apply_filter_chain(
        resampled,
        fs=FS,
        already_bandpass_filtered=True,
        skip_emg_suppress=True,
    )

    db_run(
        "INSERT INTO ecg_filtered_live (patient_id, ecg_filtered, ecg_ts, source_vitals_id, updated_at) "
        "VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP) "
        "ON CONFLICT(patient_id) DO UPDATE SET ecg_filtered=excluded.ecg_filtered, "
        "ecg_ts=excluded.ecg_ts, source_vitals_id=excluded.source_vitals_id, updated_at=CURRENT_TIMESTAMP",
        # ecg_ts now matches filtered's own (resampled, uniform-125Hz) timeline,
        # not the original irregular device timestamps -- the two arrays would
        # otherwise be different lengths and out of sync.
        [raw_id, json.dumps(filtered.tolist()), json.dumps(t_resampled.tolist()), None],
    )
    _last_seen_id[raw_id] = row["updated_at"]
    print(f"[bridge] {raw_id}: raw={raw.size} deduped={ts_dedup.size} resampled={resampled.size} "
          f"samples (updated_at={row['updated_at']})")
    return True


def main():
    ensure_table()
    print(f"[bridge] watching {TRACKED_RAW_IDS}, polling every {POLL_INTERVAL_S}s, "
          f"resampling {PRORHYTHM_NATIVE_FS}Hz (ProRhythm native) -> {FS}Hz (target)")
    while True:
        for raw_id in TRACKED_RAW_IDS:
            try:
                process_one(raw_id)
            except Exception:
                print(f"[bridge] error processing {raw_id}:")
                traceback.print_exc()
        time.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    main()
