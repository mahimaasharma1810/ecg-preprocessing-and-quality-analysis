"""
run_medgemma_bridge.py
======================
Batch ECG → MedGemma bridge: runs all segments across all patches,
saves medgemma_ecg_report.json into each RESULTS segment folder,
and writes a full summary to outputs/all_patches_summary.json.

Requires MedGemma server running:
    cd /ssd_scratch/mahimakopalley/medgemma/MedGemma-Agent
    uvicorn api.main:app --reload --port 8000

Usage (from inside Emed/):
    python3 scripts/run_medgemma_bridge.py
    python3 scripts/run_medgemma_bridge.py --api_key change-me-clinician-key
    python3 scripts/run_medgemma_bridge.py --patches Patch_183594
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# ── Locate ecg_to_medgemma_bridge relative to this file ───────────────────────
_REPO_ROOT  = Path(__file__).resolve().parent.parent          # Emed/
_BRIDGE_DIR = _REPO_ROOT.parent / "medgemma" / "MedGemma-Agent" / "ecg"

if not _BRIDGE_DIR.is_dir():
    sys.exit(
        f"[ERROR] Bridge module not found at {_BRIDGE_DIR}\n"
        "Make sure medgemma/MedGemma-Agent/ecg/ecg_to_medgemma_bridge.py exists."
    )

sys.path.insert(0, str(_BRIDGE_DIR))
from ecg_to_medgemma_bridge import (          # noqa: E402
    load_ecg_outputs,
    build_additional_context,
    build_medgemma_payload,
    build_integrated_report,
    call_medgemma,
    POOR_QUALITY_STATUS,
    _build_clinical_summary,
)

try:
    import httpx
except ImportError:
    sys.exit("[ERROR] pip install httpx")


DISCLAIMER = (
    "CLINICAL DECISION SUPPORT ONLY — ECG PATCH INTEGRATION. "
    "SBP, DBP, and SpO2 are UNAVAILABLE from this ECG-only patch recording; "
    "physiologically normal sentinel values (SBP 120 mmHg, DBP 80 mmHg, SpO2 98 %) "
    "were substituted so the MedGemma NEWS2 engine could run. All outputs must be "
    "reviewed by a qualified clinician before any clinical action."
)

ALERT_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "NORMAL"]


def worst_alert(alerts: set[str]) -> str:
    for a in ALERT_ORDER:
        if a in alerts:
            return a
    return "NORMAL"


# ─────────────────────────────────────────────────────────────────────────────
# Single-segment processor
# ─────────────────────────────────────────────────────────────────────────────

def process_segment(
    segment_dir: Path,
    patient_id: str,
    api_url: str,
    api_key: str,
    timeout: int,
) -> dict:
    arrhythmia, quality, summary = load_ecg_outputs(segment_dir)
    qlabel = (quality.get("label") or summary.get("quality_label") or "UNKNOWN").upper()
    additional_context = build_additional_context(arrhythmia, quality, summary)

    if qlabel == "POOR":
        return build_integrated_report(
            patient_id=patient_id,
            segment_dir=segment_dir,
            arrhythmia=arrhythmia,
            quality=quality,
            summary=summary,
            additional_context=additional_context,
            payload={},
            medgemma_response=None,
            quality_gate_failed=True,
        )

    try:
        payload = build_medgemma_payload(patient_id, summary)
    except ValueError as exc:
        report = build_integrated_report(
            patient_id=patient_id, segment_dir=segment_dir,
            arrhythmia=arrhythmia, quality=quality, summary=summary,
            additional_context=additional_context, payload={},
            medgemma_response=None, quality_gate_failed=False,
        )
        report["medgemma_assessment"] = {
            "status": "ERROR", "reason": str(exc),
            "alert_level": None, "recommended_action": None,
        }
        report["overall_clinical_summary"] = _build_clinical_summary(report)
        return report

    try:
        medgemma_response = call_medgemma(
            payload=payload, api_url=api_url, api_key=api_key, timeout=timeout,
        )
    except (httpx.HTTPStatusError, httpx.RequestError) as exc:
        err = (
            f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            if isinstance(exc, httpx.HTTPStatusError) else str(exc)[:200]
        )
        report = build_integrated_report(
            patient_id=patient_id, segment_dir=segment_dir,
            arrhythmia=arrhythmia, quality=quality, summary=summary,
            additional_context=additional_context, payload=payload,
            medgemma_response=None, quality_gate_failed=False,
        )
        report["medgemma_assessment"] = {
            "status": "CONNECTION_ERROR", "reason": err,
            "alert_level": None, "recommended_action": None,
        }
        report["overall_clinical_summary"] = _build_clinical_summary(report)
        return report

    return build_integrated_report(
        patient_id=patient_id, segment_dir=segment_dir,
        arrhythmia=arrhythmia, quality=quality, summary=summary,
        additional_context=additional_context, payload=payload,
        medgemma_response=medgemma_response, quality_gate_failed=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(rows: list[dict]) -> None:
    cols = [
        ("PATCH",    "patch",                  12),
        ("SEGMENT",  "segment",                16),
        ("ALERT",    "alert_level",             8),
        ("BURDEN%",  "arrhythmia_burden_pct",   7),
        ("QUALITY",  "quality_label",           7),
        ("HR(bpm)",  "heart_rate_mean",         7),
    ]
    sep = "+-" + "-+-".join("-" * w for _, _, w in cols) + "-+"
    hdr = "| " + " | ".join(f"{h:<{w}}" for h, _, w in cols) + " |"
    print("\n" + sep + "\n" + hdr + "\n" + sep)
    for r in rows:
        print("| " + " | ".join(f"{str(r.get(k,'—')):<{w}}" for _, k, w in cols) + " |")
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run ECG → MedGemma bridge over all RESULTS segments. "
            "Saves medgemma_ecg_report.json per segment and "
            "outputs/all_patches_summary.json at the project root."
        )
    )
    parser.add_argument("--results_dir", default="RESULTS",
                        help="RESULTS folder (default: RESULTS)")
    parser.add_argument("--patches", default=None,
                        help="Comma-separated patch names (default: all Patch_* dirs)")
    parser.add_argument("--patient_map", default=None,
                        help="Patch=PatientID overrides, e.g. Patch_183594=P001,...")
    parser.add_argument("--api_url", default="http://localhost:8000",
                        help="MedGemma API URL (default: http://localhost:8000)")
    parser.add_argument("--api_key", default="change-me-clinician-key",
                        help="X-API-Key header value")
    parser.add_argument("--timeout", type=int, default=120,
                        help="HTTP timeout per segment in seconds (default: 120)")
    parser.add_argument("--outputs_dir", default="outputs",
                        help="Where to write all_patches_summary.json (default: outputs/)")
    args = parser.parse_args()

    results_dir  = Path(args.results_dir).resolve()
    outputs_dir  = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.is_dir():
        sys.exit(f"[ERROR] RESULTS dir not found: {results_dir}")

    # Discover patches
    if args.patches:
        patch_dirs = [results_dir / p.strip() for p in args.patches.split(",")]
    else:
        patch_dirs = sorted(
            d for d in results_dir.iterdir()
            if d.is_dir() and d.name.startswith("Patch_")
        )
    if not patch_dirs:
        sys.exit(f"[ERROR] No Patch_* dirs in {results_dir}")

    # Patient map
    patient_map: dict[str, str] = {}
    if args.patient_map:
        for pair in args.patient_map.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                patient_map[k.strip()] = v.strip()

    # Collect segments
    all_segments: list[tuple[Path, Path]] = []
    for pd in patch_dirs:
        for seg in sorted(
            (d for d in pd.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
        ):
            all_segments.append((pd, seg))

    total = len(all_segments)
    print("\n" + "=" * 68)
    print("  ECG → MEDGEMMA BRIDGE  (all patches)")
    print("=" * 68)
    print(f"  Patches   : {', '.join(p.name for p in patch_dirs)}")
    print(f"  Segments  : {total}")
    print(f"  API URL   : {args.api_url}")
    print(f"  Outputs   : {outputs_dir}/")
    print()

    table_rows: list[dict] = []
    counters = Counter()
    t_start = time.monotonic()

    for idx, (patch_dir, seg_dir) in enumerate(all_segments, 1):
        patch_id   = patch_dir.name
        patient_id = patient_map.get(patch_id, patch_id)
        ts         = seg_dir.name

        elapsed = time.monotonic() - t_start
        eta_str = (
            f"  ETA ~{(elapsed/(idx-1))*(total-idx+1)/60:.1f}m"
            if idx > 1 else ""
        )
        print(f"[{idx:>4}/{total}]  {patch_id}  {ts}  ", end="", flush=True)

        report     = process_segment(seg_dir, patient_id, args.api_url, args.api_key, args.timeout)
        assessment = report.get("medgemma_assessment") or {}
        status     = assessment.get("status", "UNKNOWN")
        alert      = assessment.get("alert_level") or "—"
        quality    = (report.get("ecg_quality") or {}).get("quality_label", "?")

        if status == "SUCCESS":
            print(f"OK   alert={alert:<8} qual={quality}{eta_str}")
            counters["success"] += 1
        elif status == POOR_QUALITY_STATUS:
            print(f"POOR QUALITY — skipped{eta_str}")
            counters["poor"] += 1
        else:
            print(f"ERROR  {assessment.get('reason','')[:50]}{eta_str}")
            counters["error"] += 1

        with open(seg_dir / "medgemma_ecg_report.json", "w") as f:
            json.dump(report, f, indent=2)

        table_rows.append({
            "patch":                  patch_id,
            "segment":                ts,
            "alert_level":            alert,
            "arrhythmia_burden_pct":  (report.get("ecg_arrhythmia") or {}).get("arrhythmia_burden_pct", "—"),
            "quality_label":          quality,
            "heart_rate_mean":        (report.get("ecg_summary") or {}).get("heart_rate_mean", "—"),
            "status":                 status,
            "overall_clinical_summary": report.get("overall_clinical_summary", ""),
        })

    print_summary_table(table_rows)

    elapsed_total = time.monotonic() - t_start
    print(f"  Segments  : {total}   Succeeded: {counters['success']}   "
          f"Poor quality: {counters['poor']}   Errors: {counters['error']}")
    print(f"  Time      : {elapsed_total/60:.1f} min\n")

    summary_path = outputs_dir / "all_patches_summary.json"
    with open(summary_path, "w") as f:
        json.dump(table_rows, f, indent=2)
    print(f"  Summary saved → {summary_path}\n")

    # Also refresh outputs/clinical_reports/ per-patch summaries
    clinical_dir = outputs_dir / "clinical_reports"
    if clinical_dir.is_dir():
        _refresh_patch_summaries(results_dir, clinical_dir, patch_dirs)


def _refresh_patch_summaries(results_dir, clinical_dir, patch_dirs):
    for patch_dir in patch_dirs:
        patch_id = patch_dir.name
        out_patch = clinical_dir / patch_id
        if not out_patch.is_dir():
            return

        segments = []
        hr_vals  = []
        alert_set: set[str] = set()
        any_sepsis = False
        counters: Counter = Counter()

        for seg in sorted(
            (d for d in patch_dir.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
        ):
            src = seg / "medgemma_ecg_report.json"
            if not src.exists():
                continue
            report     = json.loads(src.read_text())
            assessment = report.get("medgemma_assessment") or {}
            status     = assessment.get("status", "UNKNOWN")
            alert      = assessment.get("alert_level")
            hr         = (report.get("ecg_summary") or {}).get("heart_rate_mean")

            if status == "SUCCESS":    counters["success"] += 1
            elif "LOW_QUALITY" in status: counters["poor"] += 1
            else: counters["error"] += 1

            if alert:   alert_set.add(alert)
            if hr is not None: hr_vals.append(hr)
            if assessment.get("sepsis_risk_flag"): any_sepsis = True

            # Copy/overwrite per-segment file in clinical_reports
            import shutil
            shutil.copy2(src, out_patch / f"{seg.name}_medgemma_ecg_report.json")
            segments.append({
                "segment":                  seg.name,
                "status":                   status,
                "alert_level":              alert,
                "recommended_action":       assessment.get("recommended_action"),
                "heart_rate_mean":          hr,
                "arrhythmia_burden_pct":    (report.get("ecg_arrhythmia") or {}).get("arrhythmia_burden_pct"),
                "quality_label":            (report.get("ecg_quality") or {}).get("quality_label"),
                "overall_clinical_summary": report.get("overall_clinical_summary"),
            })

        summary = {
            "schema_version":               "1.0",
            "generated_at":                 datetime.now(timezone.utc).isoformat(),
            "patch_id":                     patch_id,
            "total_segments":               len(segments),
            "segments_succeeded":           counters["success"],
            "segments_poor_quality":        counters["poor"],
            "segments_error":               counters["error"],
            "worst_alert_level":            worst_alert(alert_set),
            "any_sepsis_flag":              any_sepsis,
            "heart_rate_mean_across_segments": round(sum(hr_vals)/len(hr_vals), 2) if hr_vals else None,
            "heart_rate_min_across_segments":  round(min(hr_vals), 2) if hr_vals else None,
            "heart_rate_max_across_segments":  round(max(hr_vals), 2) if hr_vals else None,
            "quality_label_counts":         dict(Counter((s["quality_label"] or "UNKNOWN") for s in segments)),
            "segments":                     segments,
        }
        with open(out_patch / "patch_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
