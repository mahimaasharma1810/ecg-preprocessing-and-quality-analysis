"""
Clean ECG display bridge.

Separate from ecg_realtime_bridge.py on purpose: that file resamples onto a
uniform 125Hz grid and exists ONLY because the rhythm engine's peak-detection
math (rhythm/pipeline.py, features.py, sqi.py) requires an evenly-spaced
signal. The waveform chart has no such requirement -- Recharts plots
(timestamp, value) pairs directly, uneven spacing and all -- so resampling it
was pure unnecessary distortion between the device's own clean values and the
screen.

This file does the minimum needed to display exactly what the patch team's
ecg_clean actually sent: read ecg_raw_live (written verbatim from the
websocket's ecg_clean field by prorithm_websocket_server.py, see
push_ecg_to_central() -- no filtering happens before that point), sort by the
device's own real timestamps, and merge exact-duplicate timestamps by
averaging (the device clock only has 1ms resolution and multiple real samples
routinely land on the same millisecond -- this is not smoothing, it's
resolving a many-values-one-timestamp collision so a chart x-axis is
possible at all). No resample. No filter. No interpolation onto a synthetic
grid.

    ecg_raw_live -> [this file: sort, merge exact-duplicate timestamps only]
                 -> ecg_clean_live -> server.js -> Socket.IO -> waveform chart

ecg_realtime_bridge.py / ecg_filtered_live / the rhythm engine are completely
unaffected by this file -- they keep reading ecg_raw_live independently and
still do their own resample for the reasons in that file's own docstring.
"""
from __future__ import annotations

import json
import time

import numpy as np
import requests

PROXY_URL = "http://100.88.14.55:5001"
POLL_INTERVAL_S = 1.0

TRACKED_RAW_IDS = ["1806", "1791", "1805", "1049", "1789", "1795"]

_last_seen_id = {}  # raw_id -> last ecg_raw_live.updated_at already processed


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
        CREATE TABLE IF NOT EXISTS ecg_clean_live (
            patient_id TEXT PRIMARY KEY,
            ecg_clean TEXT,
            ecg_ts TEXT,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)


def process_one(raw_id: str) -> bool:
    row = db_get(
        "SELECT ecg_raw, ecg_ts, updated_at FROM ecg_raw_live WHERE patient_id = ?",
        [raw_id],
    )
    if not row or not row.get("ecg_raw"):
        return False

    if _last_seen_id.get(raw_id) == row["updated_at"]:
        return False  # already published this exact burst

    try:
        raw = np.array(json.loads(row["ecg_raw"]), dtype=float)
        ts_raw = row.get("ecg_ts")
        ts = np.array(json.loads(ts_raw), dtype=float) if ts_raw else None
    except (ValueError, TypeError):
        print(f"[clean-display] {raw_id}: unparseable ecg_raw/ecg_ts at updated_at={row['updated_at']}")
        return False

    if ts is None or ts.size != raw.size or raw.size == 0:
        print(f"[clean-display] {raw_id}: missing/mismatched ecg_ts (raw={raw.size}, "
              f"ts={0 if ts is None else ts.size}), skipping")
        return False

    # Sort by real device timestamp, then merge exact-duplicate timestamps by
    # averaging -- same collision the device's 1ms clock resolution causes
    # for ecg_realtime_bridge.py. Nothing else touches the values.
    order = np.argsort(ts)
    ts_sorted, raw_sorted = ts[order], raw[order]
    uniq_ts, inverse = np.unique(ts_sorted, return_inverse=True)
    if uniq_ts.size < ts_sorted.size:
        sums = np.zeros(uniq_ts.size)
        counts = np.zeros(uniq_ts.size)
        np.add.at(sums, inverse, raw_sorted)
        np.add.at(counts, inverse, 1)
        clean = sums / counts
    else:
        clean = raw_sorted
    clean_ts = uniq_ts

    db_run(
        "INSERT INTO ecg_clean_live (patient_id, ecg_clean, ecg_ts, updated_at) "
        "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
        "ON CONFLICT(patient_id) DO UPDATE SET ecg_clean=excluded.ecg_clean, "
        "ecg_ts=excluded.ecg_ts, updated_at=CURRENT_TIMESTAMP",
        [raw_id, json.dumps(clean.tolist()), json.dumps(clean_ts.tolist())],
    )
    _last_seen_id[raw_id] = row["updated_at"]
    print(f"[clean-display] {raw_id}: raw={raw.size} published={clean.size} samples "
          f"(updated_at={row['updated_at']})")
    return True


def main():
    ensure_table()
    print(f"[clean-display] watching {TRACKED_RAW_IDS}, polling every {POLL_INTERVAL_S}s, "
          f"no resample, no filter -- device ecg_clean values as-is")
    while True:
        for raw_id in TRACKED_RAW_IDS:
            try:
                process_one(raw_id)
            except Exception:
                import traceback
                print(f"[clean-display] {raw_id}: error")
                traceback.print_exc()
        time.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    main()
