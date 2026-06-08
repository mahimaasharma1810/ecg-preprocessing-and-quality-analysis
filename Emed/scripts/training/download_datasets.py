"""
download_datasets.py
====================
Downloads TWO PhysioNet databases that complement each other:

  1. MIT-BIH Arrhythmia Database (mitdb)    — 48 records, 360 Hz
     • ~100,000 beats, well-annotated, standard benchmark
     • Mostly Normal + some PVCs (V) and PACs (S)

  2. INCART Database (incartdb)              — 75 records, 257 Hz
     • ~175,000 beats, 12-lead but we use lead II (channel 1)
     • Critically: MUCH MORE F and Q beats than MIT-BIH
     • Also more S and V beats → better class balance

Why INCART specifically?
  Your training showed F=0 and Q=0 recall because MIT-BIH has almost none:
    MIT-BIH F beats: ~803      INCART F beats: ~4,000+
    MIT-BIH Q beats: ~33       INCART Q beats: ~800+
  INCART fills these gaps without requiring annotation effort.

PowerShell usage:
    python download_datasets.py                      # downloads both
    python download_datasets.py --db mitdb           # MIT-BIH only
    python download_datasets.py --db incartdb        # INCART only
    python download_datasets.py --db mitdb incartdb  # both explicitly
"""

import os
import sys
import json
import argparse

try:
    import wfdb
except ImportError:
    raise SystemExit("[ERROR] Install wfdb:  pip install wfdb")


# ─────────────────────────────────────────────────────────────────────────────
# Database definitions
# ─────────────────────────────────────────────────────────────────────────────

DATABASES = {
    "mitdb": {
        "name":        "MIT-BIH Arrhythmia Database",
        "physionet_db":"mitdb",
        "out_dir":     os.path.join("data", "mitbih"),
        "annotator":   "atr",
        "approx_mb":   100,
        "records": [
            "100","101","102","103","104","105","106","107","108","109",
            "111","112","113","114","115","116","117","118","119","121",
            "122","123","124","200","201","202","203","205","207","208",
            "209","210","212","213","214","215","217","219","220","221",
            "222","223","228","230","231","232","233","234",
        ],
    },
    "incartdb": {
        "name":        "St.-Petersburg INCART 12-lead Arrhythmia Database",
        "physionet_db":"incartdb",
        "out_dir":     os.path.join("data", "incart"),
        "annotator":   "atr",
        "approx_mb":   260,
        # INCART records are named I01 through I75
        "records": [f"I{i:02d}" for i in range(1, 76)],
    },
}


def download_database(db_key: str, base_dir: str = None) -> dict:
    """
    Download all records for a single database.
    Returns dict with downloaded / skipped / failed counts.
    """
    db = DATABASES[db_key]
    out_dir = base_dir if base_dir else db["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    records    = db["records"]
    physionet  = db["physionet_db"]
    annotator  = db["annotator"]

    print(f"\n{'='*60}")
    print(f"  {db['name']}")
    print(f"  PhysioNet db : {physionet}")
    print(f"  Records      : {len(records)}")
    print(f"  Est. size    : ~{db['approx_mb']} MB")
    print(f"  Save to      : {os.path.abspath(out_dir)}")
    print(f"{'='*60}")

    downloaded, skipped, failed = [], [], []

    for idx, rec_id in enumerate(records, 1):
        hea_path = os.path.join(out_dir, f"{rec_id}.hea")

        if os.path.exists(hea_path):
            print(f"  [{idx:02d}/{len(records)}] SKIP  {rec_id}  (already on disk)")
            skipped.append(rec_id)
            continue

        try:
            wfdb.dl_database(
                db_dir=physionet,
                dl_dir=out_dir,
                records=[rec_id],
                annotators=[annotator],
                keep_subdirs=False,
                overwrite=False,
            )
            print(f"  [{idx:02d}/{len(records)}] OK    {rec_id}")
            downloaded.append(rec_id)

        except Exception as exc:
            print(f"  [{idx:02d}/{len(records)}] FAIL  {rec_id}  — {exc}")
            failed.append(rec_id)

    result = {
        "database":   db_key,
        "downloaded": len(downloaded),
        "skipped":    len(skipped),
        "failed":     len(failed),
        "total_ok":   len(downloaded) + len(skipped),
    }

    print(f"\n  Summary: Downloaded={len(downloaded)}, "
          f"Skipped={len(skipped)}, Failed={len(failed)}")
    if failed:
        print(f"  Failed records: {failed}")
        print(f"  Tip: Re-run to retry only missing records.")

    # Save a simple manifest
    manifest = {
        "database":    db["name"],
        "physionet_db":physionet,
        "records_ok":  sorted(downloaded + skipped),
        "records_failed": sorted(failed),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Download PhysioNet ECG databases for arrhythmia training"
    )
    parser.add_argument(
        "--db",
        nargs="+",
        choices=list(DATABASES.keys()),
        default=list(DATABASES.keys()),
        help="Which databases to download (default: all)"
    )
    args = parser.parse_args()

    print("\n⚠  Requires internet connection.")
    print("⚠  Total download size: ~360 MB for both databases.\n")

    results = []
    for db_key in args.db:
        r = download_database(db_key)
        results.append(r)

    print(f"\n{'='*60}")
    print("  DOWNLOAD COMPLETE")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['database']:<12}: {r['total_ok']} records ready, "
              f"{r['failed']} failed")

    print("\n  Next step: python prepare_dataset_v2.py")
    print("  (prepares both MIT-BIH + INCART into unified training data)\n")


if __name__ == "__main__":
    main()
