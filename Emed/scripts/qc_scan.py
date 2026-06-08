"""
Batch QC scanner for ECG pipeline outputs.

Scans all summary_report.json files under a RESULTS directory and flags
suspicious recordings. Outputs a CSV ranked worst-first.

Usage:
    python qc_scan.py --results RESULTS --output qc_flags.csv
    python qc_scan.py --results RESULTS --output qc_flags.csv --open
"""

import os
import json
import argparse
import pathlib
import csv


# ─── Thresholds ───────────────────────────────────────────────────────────────

HR_MIN         = 40       # bpm — below this is physiologically implausible
HR_MAX         = 150      # bpm — above this flags possible artifact or tachycardia
RR_RATE_MARGIN = 0.15     # allow 15 % slack when computing rate from peak count
SDNN_ARTIFACT  = 150      # ms  — above this almost certainly means artifact peaks
RMSSD_ARTIFACT = 150      # ms  — same
HR_RANGE_ARTIFACT = 100   # bpm — (max - min) > this = artifact contamination
ECTOPIC_HIGH   = 0.20     # > 20 % ectopic burden = review needed
QUALITY_POOR   = 50       # quality_score below this = POOR
BAD_NOISE      = {"MOTION", "DISCONNECTED"}


# ─── Severity scorer (higher = worse, review first) ──────────────────────────

def severity(flags: list[str], report: dict) -> float:
    score = 0.0

    # Each flag class adds a fixed weight
    weights = {
        "HR_MEAN_OOB":         30,
        "RATE_FROM_PEAKS_OOB": 25,
        "QUALITY_POOR":        20,
        "SDNN_ARTIFACT":       35,
        "RMSSD_ARTIFACT":      30,
        "HR_RANGE_ARTIFACT":   35,
        "ECTOPIC_HIGH":        20,
        "BAD_NOISE_TYPE":      15,
        "POSSIBLE_ARRHYTHMIA": 10,
        "LOW_AMP_SIGNAL":       5,
    }
    for f in flags:
        score += weights.get(f, 5)

    # Continuous boosts
    hr = report.get("heart_rate_mean") or 0
    if hr and (hr < HR_MIN or hr > HR_MAX):
        score += abs(hr - (HR_MIN if hr < HR_MIN else HR_MAX))

    sdnn = report.get("hrv_sdnn") or 0
    if sdnn > SDNN_ARTIFACT:
        score += (sdnn - SDNN_ARTIFACT) / 10

    ectopic = 0.0
    for flag in (report.get("arrhythmia_flags") or []):
        if flag.startswith("ECTOPIC_BURDEN_"):
            try:
                ectopic = float(flag.split("_")[-1].rstrip("%")) / 100
            except ValueError:
                pass
    if ectopic > ECTOPIC_HIGH:
        score += ectopic * 50

    return round(score, 1)


# ─── Per-file check ───────────────────────────────────────────────────────────

def check_report(report: dict) -> list[str]:
    flags = []

    hr_mean    = report.get("heart_rate_mean")
    hr_min     = report.get("heart_rate_min")
    hr_max     = report.get("heart_rate_max")
    duration_s = report.get("duration_seconds") or 0
    n_peaks    = report.get("r_peak_count") or 0
    q_score    = report.get("quality_score") or 0
    q_label    = report.get("quality_label") or ""
    noise_type = report.get("dominant_noise_type") or ""
    sdnn       = report.get("hrv_sdnn") or 0
    rmssd      = report.get("hrv_rmssd") or 0
    arrhythmia = report.get("arrhythmia_screening") or ""
    arr_flags  = report.get("arrhythmia_flags") or []

    # 1. Heart rate mean out of bounds
    if hr_mean is not None and (hr_mean < HR_MIN or hr_mean > HR_MAX):
        flags.append("HR_MEAN_OOB")

    # 2. Peak count implies an out-of-range rate
    if duration_s > 0 and n_peaks > 0:
        implied_bpm = n_peaks / duration_s * 60
        lo = HR_MIN * (1 - RR_RATE_MARGIN)
        hi = HR_MAX * (1 + RR_RATE_MARGIN)
        if not (lo <= implied_bpm <= hi):
            flags.append("RATE_FROM_PEAKS_OOB")

    # 3. Quality label POOR
    if q_label == "POOR" or q_score < QUALITY_POOR:
        flags.append("QUALITY_POOR")

    # 4. Noise type is motion or disconnected
    if noise_type in BAD_NOISE:
        flags.append("BAD_NOISE_TYPE")

    # 5. SDNN suggests artifact contamination (true HRV rarely exceeds 150 ms)
    if sdnn > SDNN_ARTIFACT:
        flags.append("SDNN_ARTIFACT")

    # 6. RMSSD artifact (short-term HRV inflated by artifact peaks)
    if rmssd > RMSSD_ARTIFACT:
        flags.append("RMSSD_ARTIFACT")

    # 7. HR range (max - min) too wide — a hallmark of artifact peaks
    if hr_min is not None and hr_max is not None:
        if (hr_max - hr_min) > HR_RANGE_ARTIFACT:
            flags.append("HR_RANGE_ARTIFACT")

    # 8. Ectopic burden > 20 %
    for flag in arr_flags:
        if flag.startswith("ECTOPIC_BURDEN_"):
            try:
                burden = float(flag.split("_")[-1].rstrip("%")) / 100
                if burden > ECTOPIC_HIGH:
                    flags.append("ECTOPIC_HIGH")
            except ValueError:
                pass

    # 9. Arrhythmia screening triggered
    if arrhythmia == "POSSIBLE_ARRHYTHMIA":
        flags.append("POSSIBLE_ARRHYTHMIA")

    # 10. Signal amplitude so low NeuroKit2 may be detecting noise
    #     proxy: SDNN < 5 ms often means flat signal or very poor contact
    if 0 < sdnn < 5:
        flags.append("LOW_AMP_SIGNAL")

    return flags


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch QC scanner for ECG pipeline results")
    parser.add_argument("--results", "-r", default="RESULTS",
                        help="Path to RESULTS root directory")
    parser.add_argument("--output", "-o", default="qc_flags.csv",
                        help="Output CSV path")
    parser.add_argument("--open", action="store_true",
                        help="Print flagged records to stdout as well")
    args = parser.parse_args()

    results_path = pathlib.Path(args.results)
    json_files   = sorted(results_path.rglob("summary_report.json"))

    if not json_files:
        print(f"No summary_report.json files found under {args.results}")
        return

    print(f"Scanning {len(json_files)} recordings ...")

    rows = []
    for jf in json_files:
        try:
            with open(jf) as f:
                report = json.load(f)
        except Exception as e:
            print(f"  SKIP {jf}: {e}")
            continue

        flags   = check_report(report)
        sev     = severity(flags, report)
        patch   = jf.parts[-3] if len(jf.parts) >= 3 else ""
        plot_dir = str(jf.parent / "plots")

        rows.append({
            "severity_score":    sev,
            "patch":             patch,
            "file_name":         report.get("file_name", ""),
            "flags":             "|".join(flags) if flags else "OK",
            "n_flags":           len(flags),
            "quality_score":     report.get("quality_score"),
            "quality_label":     report.get("quality_label"),
            "dominant_noise":    report.get("dominant_noise_type"),
            "heart_rate_mean":   report.get("heart_rate_mean"),
            "heart_rate_min":    report.get("heart_rate_min"),
            "heart_rate_max":    report.get("heart_rate_max"),
            "hr_range":          round((report.get("heart_rate_max") or 0)
                                       - (report.get("heart_rate_min") or 0), 1),
            "r_peak_count":      report.get("r_peak_count"),
            "duration_seconds":  report.get("duration_seconds"),
            "implied_bpm":       round(report.get("r_peak_count", 0)
                                       / max(report.get("duration_seconds", 1), 1) * 60, 1),
            "hrv_sdnn":          report.get("hrv_sdnn"),
            "hrv_rmssd":         report.get("hrv_rmssd"),
            "hrv_pnn50":         report.get("hrv_pnn50"),
            "ectopic_ratio":     report.get("ecg_features", {}).get("ectopic_rr_outlier_ratio"),
            "arrhythmia_result": report.get("arrhythmia_screening"),
            "arrhythmia_flags":  "|".join(report.get("arrhythmia_flags") or []),
            "detection_method":  report.get("detection_method"),
            "plot_dir":          plot_dir,
            "json_path":         str(jf),
        })

    # Rank worst-first: flagged files first, then by severity descending
    rows.sort(key=lambda r: (-r["n_flags"], -r["severity_score"]))

    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    n_flagged  = sum(1 for r in rows if r["n_flags"] > 0)
    n_ok       = len(rows) - n_flagged
    n_artifact = sum(1 for r in rows if "SDNN_ARTIFACT" in r["flags"]
                                     or "HR_RANGE_ARTIFACT" in r["flags"])
    n_poor     = sum(1 for r in rows if "QUALITY_POOR" in r["flags"])
    n_arrhyth  = sum(1 for r in rows if "POSSIBLE_ARRHYTHMIA" in r["flags"])

    print(f"\n{'='*60}")
    print(f"  BATCH QC SUMMARY  ({len(rows)} recordings scanned)")
    print(f"{'='*60}")
    print(f"  Flagged for review : {n_flagged:>4}  ({n_flagged/len(rows)*100:.1f} %)")
    print(f"  Passed (no flags)  : {n_ok:>4}")
    print(f"  ─ Artifact peaks   : {n_artifact:>4}  (SDNN>150ms or HR range>100bpm)")
    print(f"  ─ Poor quality     : {n_poor:>4}")
    print(f"  ─ Arrhythmia flags : {n_arrhyth:>4}")
    print(f"\n  Output: {args.output}")
    print(f"{'='*60}")

    if args.open or n_flagged <= 30:
        print(f"\nTop flagged recordings:")
        print(f"{'Severity':>9}  {'Patch':<14}  {'Flags':<45}  {'SDNN':>7}  {'HR mean':>8}")
        print("-" * 90)
        for r in rows[:30]:
            if r["n_flags"] == 0:
                break
            print(f"{r['severity_score']:>9.1f}  {r['patch']:<14}  "
                  f"{r['flags'][:45]:<45}  "
                  f"{str(r['hrv_sdnn'] or ''):>7}  "
                  f"{str(r['heart_rate_mean'] or ''):>8}")


if __name__ == "__main__":
    main()
