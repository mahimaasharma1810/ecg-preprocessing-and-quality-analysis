"""
ecg_to_medgemma_bridge.py
=========================
Reads ECG wearable-patch pipeline output files for a single segment folder and
calls the MedGemma /api/v1/vitals/snapshot endpoint to produce an integrated
clinical risk assessment.

Input files expected in --segment_dir:
    arrhythmia_beats.json          (predict_patch_ecg.py output — preferred)
    arrhythmia_screening_report.json  (ecg_pipeline.py fallback)
    quality_report.json
    summary_report.json

Field mapping:
    ECG summary_report.json         → MedGemma payload
    ─────────────────────────────────────────────────────
    heart_rate_mean                 → heart_rate          (real value from ECG)
    (unavailable from patch)        → systolic_bp         sentinel 120 mmHg
    (unavailable from patch)        → diastolic_bp        sentinel  80 mmHg
    (unavailable from patch)        → spo2                sentinel  98 %

    arrhythmia_burden_pct, S_count, V_count, dominant_class,
    quality_score, quality_label, tachycardia_flag, bradycardia_flag
        → assembled into a human-readable additional_context string
          that is written into the output report and logged locally.
          (The existing MedGemma schema does not have an additional_context
           field, so this data is NOT forwarded to the LLM — it is captured
           in medgemma_ecg_report.json for clinician review.)

Quality gate:
    quality_label == POOR  → MedGemma call is SKIPPED.
    Output is flagged LOW_QUALITY_UNCERTAIN.

Usage:
    python ecg_to_medgemma_bridge.py \\
        --segment_dir  /path/to/RESULTS/Patch_183594/1778744267337 \\
        --patient_id   ECG-183594 \\
        --api_url      http://localhost:8000 \\
        --api_key      change-me-clinician-key \\
        --out_json     medgemma_ecg_report.json

Run the full pipeline end-to-end:
    See INTEGRATION_README.md in this folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import httpx
except ImportError:
    raise SystemExit(
        "[ERROR] httpx is not installed.\n"
        "Install it with:  pip install httpx\n"
        "Or inside the MedGemma venv:  pip install httpx"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sentinel values for vitals unavailable from an ECG-only patch
#
# These values are chosen to produce score 0 in every NEWS2 sub-category so
# they introduce no spurious risk elevation.  Their artificial nature is
# documented explicitly in the output JSON under vitals_sent_to_medgemma and
# in the additional_context block.
#
# NEWS2 (Royal College of Physicians 2017) score-0 ranges:
#   SBP  111–219 mmHg  → sentinel 120
#   DBP   61–89  mmHg  → sentinel  80
#   SpO2  ≥ 96 %       → sentinel  98
# ─────────────────────────────────────────────────────────────────────────────
SBP_SENTINEL  = 120.0   # mmHg — NEWS2 score 0, within plausibility range 40–300
DBP_SENTINEL  =  80.0   # mmHg — NEWS2 score 0, within plausibility range 20–200
SPO2_SENTINEL =  98.0   # %    — NEWS2 score 0, within plausibility range 50–100

POOR_QUALITY_STATUS = "LOW_QUALITY_UNCERTAIN"

ECG_DISCLAIMER = (
    "CLINICAL DECISION SUPPORT ONLY — ECG PATCH INTEGRATION. "
    "SBP, DBP, and SpO2 are UNAVAILABLE from this ECG-only patch recording; "
    "physiologically normal sentinel values (SBP 120 mmHg, DBP 80 mmHg, "
    "SpO2 98 %) were substituted so the MedGemma NEWS2 engine could run. "
    "NEWS2 sub-scores for those parameters therefore reflect the assumed normal "
    "and do NOT indicate the patient's true haemodynamic or oxygenation status. "
    "Full bedside vital-sign monitoring is required for a complete assessment. "
    "All outputs must be reviewed by a qualified clinician before any clinical action."
)


# ─────────────────────────────────────────────────────────────────────────────
# File loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path, label: str) -> dict:
    if not path.exists():
        print(f"[WARN] {label} not found at {path} — using empty dict.")
        return {}
    with open(path) as f:
        return json.load(f)


def load_ecg_outputs(segment_dir: Path) -> tuple[dict, dict, dict]:
    """
    Load arrhythmia, quality, and summary JSONs from a segment folder.

    arrhythmia_beats.json (predict_patch_ecg.py output) is preferred; falls
    back to arrhythmia_screening_report.json (ecg_pipeline.py output).
    """
    arrhythmia_path = segment_dir / "arrhythmia_beats.json"
    if not arrhythmia_path.exists():
        arrhythmia_path = segment_dir / "arrhythmia_screening_report.json"
        if arrhythmia_path.exists():
            print(f"[INFO] arrhythmia_beats.json not found; "
                  f"using arrhythmia_screening_report.json")

    arrhythmia = _load_json(arrhythmia_path, "arrhythmia report")
    quality    = _load_json(segment_dir / "quality_report.json",  "quality report")
    summary    = _load_json(segment_dir / "summary_report.json",  "summary report")
    return arrhythmia, quality, summary


# ─────────────────────────────────────────────────────────────────────────────
# Additional context builder
# ─────────────────────────────────────────────────────────────────────────────

def build_additional_context(
    arrhythmia: dict,
    quality: dict,
    summary: dict,
) -> str:
    """
    Produce a structured plain-text block summarising ECG findings.

    This string is:
      - Written into medgemma_ecg_report.json for clinician reference.
      - NOT forwarded to the MedGemma LLM (the existing API schema has no
        additional_context field; this is documented in INTEGRATION_README.md).
    """
    lines: list[str] = [
        "SOURCE: ECG-only wearable patch recording.",
        "SBP / DBP / SpO2 are UNAVAILABLE — normal sentinel values used for NEWS2.",
        "",
    ]

    # ── Fields from predict_patch_ecg.py output (arrhythmia_beats.json) ──────
    burden   = arrhythmia.get("arrhythmia_burden_pct")
    dom_cls  = arrhythmia.get("dominant_class")
    v_count  = arrhythmia.get("V_count")
    s_count  = arrhythmia.get("S_count")
    rel      = arrhythmia.get("recording_reliability")
    rec_pred = (
        arrhythmia.get("recording_level_prediction")
        or arrhythmia.get("screening_result")
    )
    mean_conf = arrhythmia.get("mean_confidence")

    if burden is not None:
        lines.append(f"Arrhythmia burden:          {burden} %")
    if dom_cls:
        lines.append(f"Dominant beat class:        {dom_cls}")
    if v_count is not None:
        lines.append(f"Ventricular (V) beat count: {v_count}")
    if s_count is not None:
        lines.append(f"Supraventricular (S) count: {s_count}")
    if rel:
        lines.append(f"Recording reliability:      {rel}")
    if rec_pred:
        lines.append(f"ECG screening result:       {rec_pred}")
    if mean_conf is not None:
        lines.append(f"Mean model confidence:      {mean_conf:.3f}")

    # ── Flags (both output formats) ───────────────────────────────────────────
    flags = (
        arrhythmia.get("flags_triggered")
        or arrhythmia.get("arrhythmia_flags")
        or []
    )
    flag_str = ", ".join(str(f) for f in flags) if flags else "none"
    lines.append(f"Arrhythmia flags:           {flag_str}")

    lines.append("")

    # ── Signal quality ────────────────────────────────────────────────────────
    qlabel = (
        quality.get("label") or summary.get("quality_label") or "UNKNOWN"
    ).upper()
    qscore = quality.get("final_score") or summary.get("quality_score")
    lines.append(f"Signal quality:             {qlabel}  (score: {qscore})")

    noise = quality.get("dominant_noise_type") or summary.get("dominant_noise_type")
    if noise:
        lines.append(f"Dominant noise type:        {noise}")

    # ── HR flags from summary ─────────────────────────────────────────────────
    if summary.get("tachycardia_flag"):
        lines.append("ALERT: Tachycardia flag raised by ECG pipeline.")
    if summary.get("bradycardia_flag"):
        lines.append("ALERT: Bradycardia flag raised by ECG pipeline.")

    # ── HRV ───────────────────────────────────────────────────────────────────
    hrv_sdnn  = summary.get("hrv_sdnn")
    hrv_rmssd = summary.get("hrv_rmssd")
    hrv_pnn50 = summary.get("hrv_pnn50")
    if hrv_sdnn is not None:
        lines.append(f"HRV SDNN:                   {hrv_sdnn:.1f} ms")
    if hrv_rmssd is not None:
        lines.append(f"HRV RMSSD:                  {hrv_rmssd:.1f} ms")
    if hrv_pnn50 is not None:
        lines.append(f"HRV pNN50:                  {hrv_pnn50:.1f} %")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Payload builder
# ─────────────────────────────────────────────────────────────────────────────

def build_medgemma_payload(
    patient_id: str,
    summary: dict,
) -> dict:
    """
    Build the VitalsSnapshotInput-compatible dict accepted by
    /api/v1/vitals/snapshot.

    heart_rate is the only real vital available from an ECG-only patch.
    SBP, DBP, SpO2 are set to physiologically normal sentinel values so
    the MedGemma NEWS2 engine can run without raising spurious BP/SpO2 alerts.
    """
    hr = summary.get("heart_rate_mean")
    if hr is None:
        raise ValueError(
            "heart_rate_mean is missing from summary_report.json. "
            "Cannot build MedGemma payload without a heart rate value."
        )

    return {
        "patient_id":        patient_id,
        "heart_rate":        float(hr),
        "systolic_bp":       SBP_SENTINEL,
        "diastolic_bp":      DBP_SENTINEL,
        "spo2":              SPO2_SENTINEL,
        "snapshot_timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MedGemma API call
# ─────────────────────────────────────────────────────────────────────────────

def call_medgemma(
    payload: dict,
    api_url: str,
    api_key: str,
    timeout: int = 120,
) -> dict:
    url = f"{api_url.rstrip('/')}/api/v1/vitals/snapshot"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    print(f"\n[POST] {url}")
    print(f"       patient_id   = {payload['patient_id']}")
    print(f"       heart_rate   = {payload['heart_rate']} bpm  (from ECG)")
    print(f"       systolic_bp  = {payload['systolic_bp']} mmHg (sentinel — ECG-only)")
    print(f"       diastolic_bp = {payload['diastolic_bp']} mmHg (sentinel — ECG-only)")
    print(f"       spo2         = {payload['spo2']} %   (sentinel — ECG-only)")

    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()


# ─────────────────────────────────────────────────────────────────────────────
# Integrated report builder
# ─────────────────────────────────────────────────────────────────────────────

def build_integrated_report(
    patient_id: str,
    segment_dir: Path,
    arrhythmia: dict,
    quality: dict,
    summary: dict,
    additional_context: str,
    payload: dict,
    medgemma_response: dict | None,
    quality_gate_failed: bool,
) -> dict:
    """
    Combine ECG pipeline outputs and MedGemma assessment into one output JSON.

    Structure:
        schema_version
        generated_at
        patient_id
        segment_dir
        ecg_summary          ← heart rate, HRV, arrhythmia flags
        ecg_quality          ← quality score and label
        ecg_arrhythmia       ← burden, class counts, reliability (predict_patch_ecg)
        ecg_additional_context ← full human-readable context block
        vitals_sent_to_medgemma ← what was actually POSTed (with sentinel note)
        medgemma_assessment  ← alert_level, recommended_action, reasoning, etc.
        disclaimer
    """
    qlabel = (
        quality.get("label") or summary.get("quality_label") or "UNKNOWN"
    ).upper()

    report: dict = {
        "schema_version": "1.0",
        "generated_at":   datetime.now(timezone.utc).isoformat(),
        "patient_id":     patient_id,
        "segment_dir":    str(segment_dir),

        # ── ECG pipeline summary ───────────────────────────────────────────
        "ecg_summary": {
            "heart_rate_mean":      summary.get("heart_rate_mean"),
            "heart_rate_min":       summary.get("heart_rate_min"),
            "heart_rate_max":       summary.get("heart_rate_max"),
            "hrv_sdnn_ms":          summary.get("hrv_sdnn"),
            "hrv_rmssd_ms":         summary.get("hrv_rmssd"),
            "hrv_pnn50_pct":        summary.get("hrv_pnn50"),
            "tachycardia_flag":     summary.get("tachycardia_flag", False),
            "bradycardia_flag":     summary.get("bradycardia_flag", False),
            "arrhythmia_screening": summary.get("arrhythmia_screening"),
            "irregular_rr_flag":    summary.get("irregular_rr_flag", False),
        },

        "ecg_quality": {
            "quality_score":       (
                quality.get("final_score") or summary.get("quality_score")
            ),
            "quality_label":       qlabel,
            "dominant_noise_type": (
                quality.get("dominant_noise_type")
                or summary.get("dominant_noise_type")
            ),
            "flatline_pct":        quality.get("flatline_pct"),
            "hf_noise_ratio":      quality.get("hf_noise_ratio"),
            "rr_outlier_pct":      quality.get("rr_outlier_pct"),
        },

        "ecg_arrhythmia": {
            "screening_result": (
                arrhythmia.get("recording_level_prediction")
                or arrhythmia.get("screening_result")
            ),
            "arrhythmia_burden_pct": arrhythmia.get("arrhythmia_burden_pct"),
            "dominant_class":        arrhythmia.get("dominant_class"),
            "V_count":               arrhythmia.get("V_count"),
            "S_count":               arrhythmia.get("S_count"),
            "N_count":               arrhythmia.get("N_count"),
            "recording_reliability": arrhythmia.get("recording_reliability"),
            "model_confidence":      arrhythmia.get("confidence"),
            "mean_model_confidence": arrhythmia.get("mean_confidence"),
            "flags_triggered": (
                arrhythmia.get("flags_triggered")
                or arrhythmia.get("arrhythmia_flags")
                or []
            ),
            "total_beats_analyzed":  arrhythmia.get("total_beats_analyzed"),
        },

        "ecg_additional_context": additional_context,

        # ── What was sent to MedGemma ──────────────────────────────────────
        "vitals_sent_to_medgemma": {
            "heart_rate":   payload.get("heart_rate"),
            "systolic_bp": {
                "value": SBP_SENTINEL,
                "note":  "SENTINEL — SBP unavailable from ECG-only patch. "
                         "Normal value substituted. NEWS2 SBP sub-score reflects "
                         "assumed normal, NOT patient's actual blood pressure.",
            },
            "diastolic_bp": {
                "value": DBP_SENTINEL,
                "note":  "SENTINEL — DBP unavailable from ECG-only patch. "
                         "Normal value substituted.",
            },
            "spo2": {
                "value": SPO2_SENTINEL,
                "note":  "SENTINEL — SpO2 unavailable from ECG-only patch. "
                         "Normal value substituted. NEWS2 SpO2 sub-score reflects "
                         "assumed normal, NOT patient's actual oxygen saturation.",
            },
        },

        "medgemma_assessment": None,
        "disclaimer": ECG_DISCLAIMER,
    }

    if quality_gate_failed:
        report["medgemma_assessment"] = {
            "status":             POOR_QUALITY_STATUS,
            "reason": (
                "Signal quality label is POOR. MedGemma call was skipped to avoid "
                "acting on unreliable data. Re-record with improved electrode contact "
                "and reduced motion artifact, then re-run the pipeline."
            ),
            "alert_level":          None,
            "recommended_action":   None,
            "reasoning_summary":    None,
            "contributing_factors": None,
            "news2":                None,
            "qsofa":                None,
        }
        report["overall_clinical_summary"] = _build_clinical_summary(report)
        return report

    if medgemma_response:
        report["medgemma_assessment"] = {
            "status":               "SUCCESS",
            "alert_id":             medgemma_response.get("alert_id"),
            "snapshot_id":          medgemma_response.get("snapshot_id"),
            "alert_level":          medgemma_response.get("alert_level"),
            "recommended_action":   medgemma_response.get("recommended_action"),
            "reasoning_summary":    medgemma_response.get("reasoning_summary"),
            "contributing_factors": medgemma_response.get("contributing_factors"),
            "llm_confidence":       medgemma_response.get("llm_confidence"),
            "llm_limitations":      medgemma_response.get("llm_limitations"),
            "rule_based_only":      medgemma_response.get("rule_based_only"),
            "sepsis_risk_flag":     medgemma_response.get("sepsis_risk_flag"),
            "news2":                medgemma_response.get("news2"),
            "qsofa":                medgemma_response.get("qsofa"),
            "medgemma_disclaimer":  medgemma_response.get("disclaimer"),
        }

    report["overall_clinical_summary"] = _build_clinical_summary(report)
    return report


def _build_clinical_summary(report: dict) -> str:
    """
    Produce a single-sentence summary combining ECG pipeline and MedGemma outputs.

    Example:
      "HR 84 bpm, NORMAL rhythm, 6.67% arrhythmia burden (9 S-beats, 7 V-beats),
       FAIR signal quality, NEWS2=0, alert level NORMAL — observation recommended."
    """
    ecg   = report.get("ecg_summary") or {}
    qual  = report.get("ecg_quality") or {}
    arr   = report.get("ecg_arrhythmia") or {}
    mg    = report.get("medgemma_assessment") or {}

    # ── HR ────────────────────────────────────────────────────────────────────
    hr = ecg.get("heart_rate_mean")
    hr_str = f"HR {hr:.0f} bpm" if hr is not None else "HR unknown"

    # ── Rhythm ────────────────────────────────────────────────────────────────
    tachy = ecg.get("tachycardia_flag", False)
    brady = ecg.get("bradycardia_flag", False)
    irreg = ecg.get("irregular_rr_flag", False)
    if tachy:
        rhythm = "TACHYCARDIC"
    elif brady:
        rhythm = "BRADYCARDIC"
    elif irreg:
        rhythm = "IRREGULAR"
    else:
        rhythm = "NORMAL"

    # ── Arrhythmia burden ─────────────────────────────────────────────────────
    burden  = arr.get("arrhythmia_burden_pct")
    s_count = arr.get("S_count")
    v_count = arr.get("V_count")
    if burden is not None:
        beat_detail = ""
        parts = []
        if s_count is not None:
            parts.append(f"{s_count} S-beats")
        if v_count is not None:
            parts.append(f"{v_count} V-beats")
        beat_detail = f" ({', '.join(parts)})" if parts else ""
        burden_str = f"{burden:.2f}% arrhythmia burden{beat_detail}"
    else:
        burden_str = "arrhythmia burden unknown"

    # ── Quality ───────────────────────────────────────────────────────────────
    qlabel = qual.get("quality_label") or "UNKNOWN"
    qual_str = f"{qlabel} signal quality"

    # ── MedGemma side ─────────────────────────────────────────────────────────
    status = mg.get("status")
    alert  = mg.get("alert_level")
    action = (mg.get("recommended_action") or "").replace("_", " ")
    news2  = mg.get("news2") or {}
    n2_total = news2.get("total_score")

    if status == "SUCCESS":
        n2_str     = f"NEWS2={n2_total}" if n2_total is not None else "NEWS2=N/A"
        alert_str  = f"alert level {alert}"
        action_str = f"{action} recommended" if action else "action unknown"
        mg_part    = f"{n2_str}, {alert_str} — {action_str}"
    elif status == POOR_QUALITY_STATUS:
        mg_part = "MedGemma skipped (POOR signal quality)"
    else:
        mg_part = f"MedGemma unavailable (status: {status or 'unknown'})"

    return f"{hr_str}, {rhythm} rhythm, {burden_str}, {qual_str}, {mg_part}."


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Bridge ECG wearable-patch pipeline outputs to the MedGemma "
            "/api/v1/vitals/snapshot endpoint and produce an integrated "
            "clinical risk report."
        )
    )
    parser.add_argument(
        "--segment_dir", required=True,
        help=(
            "Path to a single ECG pipeline segment result folder. "
            "Must contain quality_report.json and summary_report.json. "
            "Example: RESULTS/Patch_183594/1778744267337"
        ),
    )
    parser.add_argument(
        "--patient_id", default=None,
        help=(
            "Patient ID to send to MedGemma. "
            "Defaults to the patch folder name (e.g. 'Patch_183594')."
        ),
    )
    parser.add_argument(
        "--api_url", default="http://localhost:8000",
        help="MedGemma API base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--api_key", default="",
        help=(
            "X-API-Key header value. Required unless MedGemma is running "
            "with DEV_MODE=true in its .env file."
        ),
    )
    parser.add_argument(
        "--out_json", default="medgemma_ecg_report.json",
        help="Output report file path (default: medgemma_ecg_report.json)",
    )
    parser.add_argument(
        "--timeout", type=int, default=120,
        help="HTTP request timeout in seconds (default: 120)",
    )
    args = parser.parse_args()

    segment_dir = Path(args.segment_dir).resolve()
    if not segment_dir.is_dir():
        print(
            f"[ERROR] Segment directory not found: {segment_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Infer patient_id from grandparent folder name (e.g. Patch_183594)
    patient_id = args.patient_id or segment_dir.parent.name
    if not args.patient_id:
        print(f"[INFO] patient_id inferred from folder name: {patient_id}")

    print("\n" + "=" * 68)
    print("  ECG PATCH  →  MEDGEMMA  BRIDGE")
    print("=" * 68)
    print(f"  Segment dir : {segment_dir}")
    print(f"  Patient ID  : {patient_id}")
    print(f"  API URL     : {args.api_url}")
    print(f"  Output      : {os.path.abspath(args.out_json)}")

    # ── Load ECG pipeline outputs ──────────────────────────────────────────────
    arrhythmia, quality, summary = load_ecg_outputs(segment_dir)

    qlabel = (
        quality.get("label") or summary.get("quality_label") or "UNKNOWN"
    ).upper()
    qscore = quality.get("final_score") or summary.get("quality_score")
    hr     = summary.get("heart_rate_mean")

    print(f"\n  Quality     : {qlabel}  (score: {qscore})")
    print(f"  Heart rate  : {hr} bpm")
    print(f"  Tachycardia : {summary.get('tachycardia_flag', False)}")
    print(f"  Bradycardia : {summary.get('bradycardia_flag', False)}")

    burden  = arrhythmia.get("arrhythmia_burden_pct")
    dom_cls = arrhythmia.get("dominant_class")
    if burden is not None:
        print(f"  Arr. burden : {burden} %  (dominant: {dom_cls})")

    # ── Quality gate ───────────────────────────────────────────────────────────
    quality_gate_failed = (qlabel == "POOR")
    additional_context = build_additional_context(arrhythmia, quality, summary)

    if quality_gate_failed:
        print(
            f"\n[GATE] Signal quality is POOR — MedGemma call SKIPPED.\n"
            f"       Output status: {POOR_QUALITY_STATUS}"
        )
        report = build_integrated_report(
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
        _write_report(report, args.out_json)
        return

    # ── Build payload ──────────────────────────────────────────────────────────
    try:
        payload = build_medgemma_payload(patient_id, summary)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n[CONTEXT] ECG context (logged to report, not forwarded to LLM):\n")
    for line in additional_context.splitlines():
        print(f"  {line}")

    # ── Call MedGemma ──────────────────────────────────────────────────────────
    try:
        medgemma_response = call_medgemma(
            payload=payload,
            api_url=args.api_url,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    except httpx.HTTPStatusError as exc:
        body = exc.response.text[:600]
        print(
            f"\n[ERROR] MedGemma returned HTTP {exc.response.status_code}:\n{body}",
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.RequestError as exc:
        print(
            f"\n[ERROR] Could not connect to MedGemma at {args.api_url}.\n"
            f"        Is the server running?  Error: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Print MedGemma highlights ──────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  MEDGEMMA ASSESSMENT")
    print("=" * 68)
    alert   = medgemma_response.get("alert_level", "—")
    action  = medgemma_response.get("recommended_action", "—")
    sepsis  = medgemma_response.get("sepsis_risk_flag", False)
    rb_only = medgemma_response.get("rule_based_only", True)
    print(f"  Alert level        : {alert}")
    print(f"  Recommended action : {action}")
    print(f"  Sepsis risk flag   : {sepsis}")
    print(f"  Rule-based only    : {rb_only}")

    news2 = medgemma_response.get("news2") or {}
    if news2:
        print(
            f"  NEWS2 total        : {news2.get('total_score')}  "
            f"(HR sub-score: {news2.get('heart_rate_score')})"
        )
        print(
            f"  NEWS2 note         : SBP/DBP/SpO2 sub-scores reflect sentinel "
            f"values, NOT patient's actual vitals."
        )

    reasoning = medgemma_response.get("reasoning_summary")
    if reasoning:
        print(f"\n  Reasoning:\n")
        for line in reasoning.splitlines():
            print(f"    {line}")

    factors = medgemma_response.get("contributing_factors") or []
    if factors:
        print(f"\n  Contributing factors:")
        for f in factors:
            print(f"    • {f}")

    # ── Write integrated report ────────────────────────────────────────────────
    report = build_integrated_report(
        patient_id=patient_id,
        segment_dir=segment_dir,
        arrhythmia=arrhythmia,
        quality=quality,
        summary=summary,
        additional_context=additional_context,
        payload=payload,
        medgemma_response=medgemma_response,
        quality_gate_failed=False,
    )
    _write_report(report, args.out_json)


def _write_report(report: dict, out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    abs_path = os.path.abspath(out_path)
    status = (report.get("medgemma_assessment") or {}).get("status", "—")
    print(f"\n[SAVED] {abs_path}")
    print(f"        medgemma_assessment.status = {status}")
    print(f"\n  ⚠  {ECG_DISCLAIMER}\n")


if __name__ == "__main__":
    main()
