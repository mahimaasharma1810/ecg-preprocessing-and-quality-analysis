"""
Continuous MedGemma ECG inference for ALL connected patches.

Mirrors how vitals assessments already work: a background service computes an
assessment per patient and writes it to a table; server.js reads the latest row
and includes it in the payload it already emits to the dashboard.

  ecg_raw_live  ->  [this service: detect -> RR -> features -> verdict ->
                     MedGemma -> structural validation]  ->  ecg_assessment_live
                ->  server.js  ->  Socket.IO  ->  dashboard panel

=============================================================================
DEVICE DOMAIN IS UNVALIDATED
=============================================================================
The production path (s17_realtime.py) blocks MedGemma on device data via
rhythm/domain_gate.py. This service bypasses that block by explicit request.

It does NOT write the validation artifact, so the gate stays UNVALIDATED and
s17_realtime.py keeps refusing. Every row written carries `validated = 0` and a
`caveat` string, so the dashboard can display the warning next to the text
rather than presenting it as a clinical finding.

Measured reasons the gate exists:
  * 13.1% of beats found by the production detector alone (FP lower bound)
  * only 66.4% of beats confirmed by three independent detectors
  * healthy subjects read RR CV ~0.19 here vs ~0.03 on reference hardware
An IRREGULAR verdict may be the detector, not the patient.
=============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

REPO = Path("/home/cliniaura_3/workspace/ECG_PIPELINE_rhythm")
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/home/cliniaura_3/workspace/ECG_PIPELINE/ecg_pipeline")

from ecg_pipeline_core import to_target_rate                   # noqa: E402
from rhythm.pipeline import detect_peaks                       # noqa: E402
from rhythm.features import window_features, iter_windows      # noqa: E402
from rhythm.sqi import assess                                  # noqa: E402
from rhythm.verdict import decide                              # noqa: E402
from rhythm.axes.rate import assess_rate, rate_trustworthy     # noqa: E402
from rhythm.axes.events import assess_events                   # noqa: E402
from rhythm import narrative                                   # noqa: E402

PROXY = "http://100.88.14.55:5001"
FS = 90.0
TRACKED = ["1806", "1791", "1805", "1049", "1789", "1795", "1793", "1794"]

CAVEAT = ("Device beat detection is not validated (13% detector disagreement). "
          "An irregular result may be the detector, not the patient. "
          "Not a diagnosis. Not for clinical use.")

# A 64-beat window needs ~45-60 s of signal; one chunk is only ~13 s, so
# samples are accumulated per patient across polls.
BUFFER_SECONDS = 90.0


def db_run(sql, params=None):
    r = requests.post(f"{PROXY}/run", json={"query": sql, "params": params or []}, timeout=15)
    r.raise_for_status(); return r.json()


def db_get(sql, params=None):
    r = requests.post(f"{PROXY}/get", json={"query": sql, "params": params or []}, timeout=15)
    r.raise_for_status(); return r.json().get("data")


def ensure_table():
    db_run("""
        CREATE TABLE IF NOT EXISTS ecg_assessment_live (
            patient_id TEXT PRIMARY KEY,
            verdict TEXT,
            rate_state TEXT,
            heart_rate REAL,
            rr_cv REAL,
            rmssd_ms REAL,
            ectopy_burden TEXT,
            signal_quality TEXT,
            narrative TEXT,
            narrative_source TEXT,
            validated INTEGER DEFAULT 0,
            caveat TEXT,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)


class Buffer:
    """Accumulates recent samples per patient so a 64-beat window can form."""
    def __init__(self):
        self.t = np.array([], float); self.a = np.array([], float); self.seen = None

    def add(self, ts, amp, stamp):
        if stamp == self.seen:
            return False
        self.seen = stamp
        self.t = np.concatenate([self.t, ts]); self.a = np.concatenate([self.a, amp])
        if len(self.t) > 2:
            keep = self.t >= self.t[-1] - BUFFER_SECONDS * 1000
            self.t, self.a = self.t[keep], self.a[keep]
        return True


def prepare(ts, amp):
    order = np.argsort(ts, kind="stable")
    ts, amp = ts[order], amp[order]
    keep = np.ones(len(ts), bool)
    keep[1:] = ~((ts[1:] == ts[:-1]) & (amp[1:] == amp[:-1]))
    ts, amp = ts[keep], amp[keep]
    u, idx = np.unique(ts, return_index=True)
    x, _ = to_target_rate(amp[idx], ts[idx], fs_nominal=FS, target_fs=FS)
    return x


def assess_patient(pid, buf, use_model=True):
    row = db_get("SELECT ecg_raw, ecg_ts, updated_at FROM ecg_raw_live WHERE patient_id=?", [pid])
    if not row or not row.get("ecg_raw") or not row.get("ecg_ts"):
        return None
    try:
        amp = np.array(json.loads(row["ecg_raw"]), float)
        ts = np.array(json.loads(row["ecg_ts"]), float)
    except (ValueError, TypeError):
        return None
    if len(amp) != len(ts) or len(amp) < 50:
        return None
    if not buf.add(ts, amp, row["updated_at"]):
        return None                       # nothing new since last poll

    x = prepare(buf.t, buf.a)
    if len(x) < FS * 30:
        return {"pid": pid, "status": f"buffering ({len(x)/FS:.0f}s)"}

    pa_i, pb_i = detect_peaks(x, FS)
    pa = np.asarray(pa_i, float) / FS * 1000.0
    pb = np.asarray(pb_i, float) / FS * 1000.0
    if len(pa) < 65:
        return {"pid": pid, "status": f"{len(pa)} beats, need 64"}

    windows = list(iter_windows(pa))
    if not windows:
        return {"pid": pid, "status": "no full window"}
    _s, rr = windows[-1]

    f = window_features(rr)
    sq = assess(x, FS, pa, pb, rr_ms=rr)
    v = decide(f, sq.passed, sq.reason)
    trust, why = rate_trustworthy(sq, f)
    rate = assess_rate(f, trust, why)
    ev = assess_events(rr, f, trust)

    res = narrative.generate(v.verdict, v.reason, v.evidence, use_model=use_model)

    db_run(
        "INSERT INTO ecg_assessment_live (patient_id, verdict, rate_state, heart_rate,"
        " rr_cv, rmssd_ms, ectopy_burden, signal_quality, narrative, narrative_source,"
        " validated, caveat, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,0,?,CURRENT_TIMESTAMP) "
        "ON CONFLICT(patient_id) DO UPDATE SET verdict=excluded.verdict,"
        " rate_state=excluded.rate_state, heart_rate=excluded.heart_rate,"
        " rr_cv=excluded.rr_cv, rmssd_ms=excluded.rmssd_ms,"
        " ectopy_burden=excluded.ectopy_burden, signal_quality=excluded.signal_quality,"
        " narrative=excluded.narrative, narrative_source=excluded.narrative_source,"
        " validated=0, caveat=excluded.caveat, updated_at=CURRENT_TIMESTAMP",
        [pid, v.verdict, rate.state, round(float(f.hr_bpm), 1), round(float(f.rr_cv), 4),
         round(float(f.rmssd_ms), 1), ev.burden, "PASS" if sq.passed else "FAIL",
         str(res.text), res.source, CAVEAT])

    return {"pid": pid, "status": "ok", "verdict": v.verdict, "rate": rate.state,
            "hr": f.hr_bpm, "cv": f.rr_cv, "burden": ev.burden,
            "src": res.source, "accepted": res.accepted}


def seed_from_capture(pid, seconds, use_model=True):
    """Populate the buffer from the most recent stored capture, so the write
    path and the dashboard can be verified without a live stream."""
    import pandas as pd
    root = Path("/home/cliniaura_3/Clini_Aura/data/raw_ecg") / pid
    files = sorted(root.glob("*.csv"), key=lambda q: q.stat().st_mtime, reverse=True)
    if not files:
        return {"pid": pid, "status": "no capture on disk"}
    df = pd.read_csv(files[0], on_bad_lines="skip")
    col = "amplitude" if "amplitude" in df.columns else "amplitude_mv"
    t = df["timestamp_ms"].to_numpy(float); a = df[col].to_numpy(float)
    m = t <= t[0] + seconds * 1000
    buf = Buffer(); buf.add(t[m], a[m], "seed")
    x = prepare(buf.t, buf.a)
    pa_i, pb_i = detect_peaks(x, FS)
    pa = np.asarray(pa_i, float) / FS * 1000.0
    pb = np.asarray(pb_i, float) / FS * 1000.0
    if len(pa) < 65:
        return {"pid": pid, "status": f"{len(pa)} beats in capture, need 64"}
    _s, rr = list(iter_windows(pa))[-1]
    f = window_features(rr); sq = assess(x, FS, pa, pb, rr_ms=rr)
    v = decide(f, sq.passed, sq.reason)
    trust, why = rate_trustworthy(sq, f)
    rate = assess_rate(f, trust, why); ev = assess_events(rr, f, trust)
    res = narrative.generate(v.verdict, v.reason, v.evidence, use_model=use_model)
    db_run(
        "INSERT INTO ecg_assessment_live (patient_id, verdict, rate_state, heart_rate,"
        " rr_cv, rmssd_ms, ectopy_burden, signal_quality, narrative, narrative_source,"
        " validated, caveat, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,0,?,CURRENT_TIMESTAMP) "
        "ON CONFLICT(patient_id) DO UPDATE SET verdict=excluded.verdict,"
        " rate_state=excluded.rate_state, heart_rate=excluded.heart_rate,"
        " rr_cv=excluded.rr_cv, rmssd_ms=excluded.rmssd_ms,"
        " ectopy_burden=excluded.ectopy_burden, signal_quality=excluded.signal_quality,"
        " narrative=excluded.narrative, narrative_source=excluded.narrative_source,"
        " validated=0, caveat=excluded.caveat, updated_at=CURRENT_TIMESTAMP",
        [pid, v.verdict, rate.state, round(float(f.hr_bpm),1), round(float(f.rr_cv),4),
         round(float(f.rmssd_ms),1), ev.burden, "PASS" if sq.passed else "FAIL",
         str(res.text), res.source, CAVEAT])
    return {"pid": pid, "status": "ok", "verdict": v.verdict, "rate": rate.state,
            "hr": f.hr_bpm, "cv": f.rr_cv, "burden": ev.burden,
            "src": res.source, "accepted": res.accepted}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-from-capture", action="store_true",
                    help="populate from stored captures (no live stream needed)")
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--devices", default=",".join(TRACKED))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args()

    devices = [d.strip() for d in a.devices.split(",") if d.strip()]
    ensure_table()
    print(f"[ecg-medgemma] DEVICE DOMAIN UNVALIDATED — every row written carries "
          f"validated=0 and a caveat.")
    print(f"[ecg-medgemma] watching {devices}, cycle {a.interval:.0f}s, "
          f"model={'off' if a.no_model else 'on'}")

    if a.seed_from_capture:
        for d in devices:
            try:
                r = seed_from_capture(d, a.seconds, use_model=not a.no_model)
            except Exception:
                print(f"  {d}: error"); traceback.print_exc(); continue
            if r.get("status") != "ok":
                print(f"  {d}: {r['status']}")
            else:
                print(f"  {d}: {r['verdict']:<20} {r['rate']:<12} HR {r['hr']:5.1f}  "
                      f"CV {r['cv']:.4f}  {r['burden']:<6} [{r['src']}"
                      f"{'' if r['accepted'] else ' (model rejected)'}]")
        return

    bufs = {d: Buffer() for d in devices}
    while True:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        for d in devices:
            try:
                r = assess_patient(d, bufs[d], use_model=not a.no_model)
            except Exception:
                print(f"  [{stamp}] {d}: error"); traceback.print_exc(); continue
            if r is None:
                continue
            if r.get("status") != "ok":
                print(f"  [{stamp}] {d}: {r['status']}")
            else:
                print(f"  [{stamp}] {d}: {r['verdict']:<20} {r['rate']:<12} "
                      f"HR {r['hr']:5.1f}  CV {r['cv']:.4f}  {r['burden']:<6} "
                      f"[{r['src']}{'' if r['accepted'] else ' (model rejected)'}]")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
