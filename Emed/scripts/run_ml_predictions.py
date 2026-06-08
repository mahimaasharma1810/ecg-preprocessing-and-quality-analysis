"""
run_ml_predictions.py
=====================
Runs predict_patch_ecg.py --model_type ml on all segments across all three
patches in parallel, using 8 worker processes.

For each segment folder under RESULTS/<patch>/:
  - Skips if arrhythmia_beats.json already exists
  - Skips if cleaned_ecg.csv or r_peaks.csv are missing
  - Runs prediction and saves output as arrhythmia_beats.json in the segment folder
  - Prints [X/N] PatchName  timestamp — done / skipped / failed

Usage (from inside Emed/):
    python3 scripts/run_ml_predictions.py
    python3 scripts/run_ml_predictions.py --workers 8 --results_dir RESULTS
"""

from __future__ import annotations

import argparse
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Worker function — runs in a subprocess, one per segment
# ─────────────────────────────────────────────────────────────────────────────

def _run_segment(task: tuple) -> tuple[str, str, str, str | None]:
    """
    Returns (status, patch_name, timestamp, error_msg).
    status is one of: 'done', 'skipped', 'failed'
    """
    seg_dir, predict_script, models_dir = task
    patch_name = seg_dir.parent.name
    timestamp  = seg_dir.name

    out_json     = seg_dir / "arrhythmia_beats.json"
    ecg_csv      = seg_dir / "cleaned_ecg.csv"
    rpeaks_csv   = seg_dir / "r_peaks.csv"
    quality_json = seg_dir / "quality_report.json"

    # Skip if output already exists
    if out_json.exists():
        return "skipped", patch_name, timestamp, None

    # Skip if required inputs are missing
    if not ecg_csv.exists() or not rpeaks_csv.exists():
        missing = []
        if not ecg_csv.exists():    missing.append("cleaned_ecg.csv")
        if not rpeaks_csv.exists(): missing.append("r_peaks.csv")
        return "failed", patch_name, timestamp, f"missing {', '.join(missing)}"

    cmd = [
        sys.executable,
        str(predict_script),
        "--ecg_csv",      str(ecg_csv),
        "--rpeaks_csv",   str(rpeaks_csv),
        "--quality_json", str(quality_json),
        "--model_type",   "ml",
        "--models_dir",   str(models_dir),
        "--out_json",     str(out_json),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,     # 5-minute per-segment hard limit
        )
    except subprocess.TimeoutExpired:
        return "failed", patch_name, timestamp, "timeout after 300s"
    except Exception as exc:
        return "failed", patch_name, timestamp, str(exc)[:120]

    if result.returncode != 0:
        # Extract last meaningful line from stderr/stdout for the error message
        err_text = (result.stderr or result.stdout or "")
        last_line = next(
            (l.strip() for l in reversed(err_text.splitlines()) if l.strip()),
            "no output",
        )
        return "failed", patch_name, timestamp, last_line[:120]

    if not out_json.exists():
        return "failed", patch_name, timestamp, "output file not written"

    return "done", patch_name, timestamp, None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run predict_patch_ecg.py --model_type ml over all segments of all "
            "patches in RESULTS/, in parallel with N workers. Saves output as "
            "arrhythmia_beats.json in each segment folder."
        )
    )
    parser.add_argument(
        "--results_dir", default="RESULTS",
        help="Path to the RESULTS folder (default: RESULTS)",
    )
    parser.add_argument(
        "--patches", default=None,
        help="Comma-separated patch folder names to process. "
             "Default: auto-discover all Patch_* directories.",
    )
    parser.add_argument(
        "--models_dir", default="scripts/training/models",
        help="Path to the trained model folder (default: scripts/training/models)",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of parallel worker processes (default: 8)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run even if arrhythmia_beats.json already exists",
    )
    args = parser.parse_args()

    results_dir    = Path(args.results_dir).resolve()
    models_dir     = Path(args.models_dir).resolve()
    predict_script = Path(__file__).parent / "training" / "predict_patch_ecg.py"

    if not results_dir.is_dir():
        print(f"[ERROR] RESULTS directory not found: {results_dir}", file=sys.stderr)
        sys.exit(1)
    if not predict_script.exists():
        print(f"[ERROR] predict_patch_ecg.py not found at {predict_script}", file=sys.stderr)
        sys.exit(1)
    if not models_dir.is_dir():
        print(f"[ERROR] models_dir not found: {models_dir}", file=sys.stderr)
        sys.exit(1)

    # ── Discover patches ───────────────────────────────────────────────────────
    if args.patches:
        patch_dirs = [results_dir / p.strip() for p in args.patches.split(",")]
    else:
        patch_dirs = sorted(
            d for d in results_dir.iterdir()
            if d.is_dir() and d.name.startswith("Patch_")
        )

    if not patch_dirs:
        print(f"[ERROR] No Patch_* directories found in {results_dir}", file=sys.stderr)
        sys.exit(1)

    # ── Collect all segment tasks ──────────────────────────────────────────────
    tasks: list[tuple] = []
    for pd in patch_dirs:
        segs = sorted(
            [d for d in pd.iterdir() if d.is_dir() and d.name.isdigit()],
            key=lambda d: int(d.name),
        )
        for seg in segs:
            if args.force and (seg / "arrhythmia_beats.json").exists():
                (seg / "arrhythmia_beats.json").unlink()
            tasks.append((seg, predict_script, models_dir))

    total = len(tasks)
    patch_names = [p.name for p in patch_dirs]

    print("\n" + "=" * 72)
    print("  ML ARRHYTHMIA PREDICTION — ALL PATCHES")
    print("=" * 72)
    print(f"  Patches    : {', '.join(patch_names)}")
    print(f"  Segments   : {total}")
    print(f"  Workers    : {args.workers}")
    print(f"  Models dir : {models_dir}")
    print(f"  Script     : {predict_script}")
    print()

    counters = {"done": 0, "skipped": 0, "failed": 0}
    failed_list: list[tuple[str, str, str]] = []  # (patch, timestamp, reason)
    t_start = time.monotonic()

    with multiprocessing.Pool(processes=args.workers) as pool:
        for idx, result in enumerate(
            pool.imap_unordered(_run_segment, tasks), start=1
        ):
            status, patch_name, timestamp, err = result
            counters[status] += 1

            elapsed = time.monotonic() - t_start
            eta_str = ""
            if idx > 1:
                avg = elapsed / (idx - 1)
                rem = avg * (total - idx)
                eta_str = f"  ETA ~{rem/60:.1f}m"

            if status == "done":
                print(f"[{idx:>4}/{total}] {patch_name:<12}  {timestamp}  — done{eta_str}")
            elif status == "skipped":
                print(f"[{idx:>4}/{total}] {patch_name:<12}  {timestamp}  — skipped (already exists){eta_str}")
            else:
                print(f"[{idx:>4}/{total}] {patch_name:<12}  {timestamp}  — FAILED: {err}{eta_str}")
                failed_list.append((patch_name, timestamp, err or ""))

    elapsed_total = time.monotonic() - t_start

    # ── Final summary ──────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  SUMMARY")
    print("=" * 72)
    print(f"  Total segments : {total}")
    print(f"  Done           : {counters['done']}")
    print(f"  Skipped        : {counters['skipped']}")
    print(f"  Failed         : {counters['failed']}")
    print(f"  Elapsed        : {elapsed_total/60:.1f} min")

    if failed_list:
        print()
        print("  Failed segments:")
        for patch, ts, reason in failed_list:
            print(f"    {patch:<12}  {ts}  —  {reason}")

    print()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
