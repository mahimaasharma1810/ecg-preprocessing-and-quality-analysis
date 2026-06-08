# ECG Patch → MedGemma Integration

## Overview

This folder bridges two independent systems:

| System | Role |
|--------|------|
| **ECG Pipeline** (`Emed/scripts/`) | Processes raw wearable-patch CSV files → arrhythmia classification, signal quality assessment, HRV metrics |
| **MedGemma Agent** (`MedGemma-Agent/`) | Clinical risk scoring (NEWS2 + qSOFA) and LLM-based reasoning → alert level, recommended action |

`ecg_to_medgemma_bridge.py` reads the ECG pipeline JSON outputs for a single recording segment and posts a vitals snapshot to the MedGemma `/api/v1/vitals/snapshot` endpoint, then writes a combined report `medgemma_ecg_report.json`.

---

## Architecture

```
Raw patch CSV
     │
     ▼
ecg_pipeline.py  (Emed/scripts/preprocesseing/)
     │
     ├─ cleaned_ecg.csv
     ├─ r_peaks.csv
     ├─ quality_report.json
     └─ summary_report.json
          │
          ▼
predict_patch_ecg.py  (Emed/scripts/training/)
          │
          └─ arrhythmia_beats.json   (beat-level predictions + recording summary)
                    │
                    ▼
          ecg_to_medgemma_bridge.py  ← YOU ARE HERE
                    │
                    ├─ Quality gate: POOR → skip, mark LOW_QUALITY_UNCERTAIN
                    │
                    ├─ Maps heart_rate_mean → heart_rate
                    ├─ Substitutes sentinel values for SBP / DBP / SpO2
                    ├─ Assembles additional_context string
                    │
                    ▼
          POST /api/v1/vitals/snapshot  (MedGemma)
                    │
                    ▼
          medgemma_ecg_report.json  (combined output)
```

---

## Field Mapping

### ECG → MedGemma Payload

| ECG source field | MedGemma payload field | Notes |
|-----------------|----------------------|-------|
| `summary_report.json` → `heart_rate_mean` | `heart_rate` | Real value from ECG |
| *(unavailable)* | `systolic_bp` | **Sentinel 120 mmHg** — NEWS2 score 0 |
| *(unavailable)* | `diastolic_bp` | **Sentinel 80 mmHg** — NEWS2 score 0 |
| *(unavailable)* | `spo2` | **Sentinel 98 %** — NEWS2 score 0 |

The sentinel values are chosen to produce **score 0** in every NEWS2 sub-category (Royal College of Physicians 2017 thresholds), so they introduce no spurious risk elevation. They are documented explicitly in the output JSON.

### ECG Context (logged to report, not forwarded to LLM)

Because the existing `VitalsSnapshotInput` schema has no `additional_context` field, the following ECG data is **not** sent to the MedGemma LLM. It is captured in `medgemma_ecg_report.json` for clinician review.

| Source file | Field | Destination in report |
|-------------|-------|----------------------|
| `arrhythmia_beats.json` | `arrhythmia_burden_pct` | `ecg_arrhythmia.arrhythmia_burden_pct` |
| `arrhythmia_beats.json` | `S_count` | `ecg_arrhythmia.S_count` |
| `arrhythmia_beats.json` | `V_count` | `ecg_arrhythmia.V_count` |
| `arrhythmia_beats.json` | `dominant_class` | `ecg_arrhythmia.dominant_class` |
| `arrhythmia_beats.json` | `recording_reliability` | `ecg_arrhythmia.recording_reliability` |
| `arrhythmia_screening_report.json` | `flags_triggered` | `ecg_arrhythmia.flags_triggered` |
| `quality_report.json` | `final_score`, `label` | `ecg_quality.*` |
| `summary_report.json` | `tachycardia_flag`, `bradycardia_flag` | `ecg_summary.*` |
| `summary_report.json` | `hrv_sdnn`, `hrv_rmssd`, `hrv_pnn50` | `ecg_summary.*` |

The full block is also written to `ecg_additional_context` as a human-readable string.

> **To-do for full LLM integration:** Add `additional_context: Optional[str]` to `VitalsSnapshotInput` in `vitals/schemas.py` and thread it through `agent/prompts.py → build_user_prompt`. The bridge already constructs the string; it just needs a field to deliver it through the API.

---

## Quality Gate

| `quality_label` | Action |
|-----------------|--------|
| `GOOD` | Call MedGemma normally |
| `FAIR` | Call MedGemma; LLM may see low-confidence beats warning |
| `POOR` | **Skip MedGemma entirely** — output status `LOW_QUALITY_UNCERTAIN` |
| `UNKNOWN` | Call MedGemma; warn in output |

---

## MedGemma Response → Output

The `medgemma_assessment` block in `medgemma_ecg_report.json` contains:

| Field | Source |
|-------|--------|
| `alert_level` | MedGemma → `CRITICAL / HIGH / MEDIUM / NORMAL` |
| `recommended_action` | MedGemma → `immediate_response / urgent_review / clinician_review / observation` |
| `reasoning_summary` | LLM-generated plain-English reasoning (if Ollama available) |
| `contributing_factors` | LLM-extracted risk factors from patient EHR |
| `llm_confidence` | Float 0.0–1.0 |
| `news2` | `{sbp_score, dbp_score, heart_rate_score, spo2_score, total_score}` |
| `qsofa` | `{sbp_flag, hr_flag, spo2_flag, score, high_risk}` |
| `sepsis_risk_flag` | Boolean |
| `rule_based_only` | True when Ollama was unavailable |

### Interpreting NEWS2 with sentinel vitals

When SBP / DBP / SpO2 sentinels are used:

- `news2.sbp_score`, `news2.dbp_score`, `news2.spo2_score` will be **0** (normal)
- `news2.heart_rate_score` reflects the **real patient HR** from the ECG
- `news2.total_score` is therefore driven primarily by HR
- `qsofa.sbp_flag` will be **False** (SBP 120 > 100 threshold)
- `qsofa.spo2_flag` will be **False** (SpO2 98 ≥ 94 threshold)
- `qsofa.hr_flag` reflects real HR (True if HR > 90 bpm)

**Always verify** SBP, DBP, SpO2 with bedside monitoring before clinical action.

---

## Prerequisites

### MedGemma

```bash
cd medgemma/MedGemma-Agent
cp .env.example .env
# Edit .env: set API_KEYS_CLINICIAN, OLLAMA_BASE_URL, etc.
# Or set DEV_MODE=true for local testing (disables auth)

pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

### ECG Pipeline

```bash
cd Emed
pip install -r requirements.txt   # or activate the Emed venv

# Step 1 — preprocess a patch segment
python scripts/preprocesseing/ecg_pipeline.py \
    --input  DATA/Patch_183594/1778744267337_VC2B008BF_183594_ecg.csv \
    --output RESULTS/Patch_183594/1778744267337

# Step 2 — run arrhythmia prediction
python scripts/training/predict_patch_ecg.py \
    --ecg_csv      RESULTS/Patch_183594/1778744267337/cleaned_ecg.csv \
    --rpeaks_csv   RESULTS/Patch_183594/1778744267337/r_peaks.csv \
    --quality_json RESULTS/Patch_183594/1778744267337/quality_report.json \
    --model_type   cnn \
    --models_dir   scripts/training/models \
    --out_json     RESULTS/Patch_183594/1778744267337/arrhythmia_beats.json
```

### Bridge dependencies

The bridge only needs `httpx` (already in the MedGemma requirements):

```bash
pip install httpx
```

---

## Running the Full Pipeline

All commands below are written for running **from inside `Emed/`**
(i.e. `cd /ssd_scratch/mahimakopalley/Emed` first).
The bridge script lives one directory up at `../medgemma/MedGemma-Agent/ecg/`.

```bash
# cd into the Emed directory first
cd /ssd_scratch/mahimakopalley/Emed

python ../medgemma/MedGemma-Agent/ecg/ecg_to_medgemma_bridge.py \
    --segment_dir  RESULTS/Patch_183594/1778744267337 \
    --patient_id   ECG-183594 \
    --api_url      http://localhost:8000 \
    --api_key      change-me-clinician-key \
    --out_json     RESULTS/Patch_183594/1778744267337/medgemma_ecg_report.json
```

If MedGemma is running with `DEV_MODE=true`, omit `--api_key`.

### Processing all segments of a patch

```bash
cd /ssd_scratch/mahimakopalley/Emed

for seg in RESULTS/Patch_183594/*/; do
    ts=$(basename "$seg")
    python3 ../medgemma/MedGemma-Agent/ecg/ecg_to_medgemma_bridge.py \
        --segment_dir "$seg" \
        --patient_id  ECG-183594 \
        --api_url     http://localhost:8000 \
        --api_key     change-me-clinician-key \
        --out_json    "RESULTS/Patch_183594/${ts}/medgemma_ecg_report.json"
done
```

---

## Output File Format

`medgemma_ecg_report.json` example (FAIR quality, MedGemma available):

```json
{
  "schema_version": "1.0",
  "generated_at": "2026-06-08T10:23:41+00:00",
  "patient_id": "ECG-183594",
  "segment_dir": "/path/to/RESULTS/Patch_183594/1778744267337",

  "ecg_summary": {
    "heart_rate_mean": 84.62,
    "tachycardia_flag": false,
    "bradycardia_flag": false,
    "hrv_sdnn_ms": 23.92,
    "hrv_rmssd_ms": 24.69,
    "hrv_pnn50_pct": 6.11
  },

  "ecg_quality": {
    "quality_score": 72.5,
    "quality_label": "FAIR",
    "dominant_noise_type": "DISCONNECTED"
  },

  "ecg_arrhythmia": {
    "screening_result": "NORMAL",
    "arrhythmia_burden_pct": 2.1,
    "dominant_class": "N",
    "V_count": 3,
    "S_count": 1,
    "recording_reliability": "MODERATE"
  },

  "vitals_sent_to_medgemma": {
    "heart_rate": 84.62,
    "systolic_bp": { "value": 120.0, "note": "SENTINEL — SBP unavailable ..." },
    "diastolic_bp": { "value": 80.0, "note": "SENTINEL — DBP unavailable ..." },
    "spo2": { "value": 98.0, "note": "SENTINEL — SpO2 unavailable ..." }
  },

  "medgemma_assessment": {
    "status": "SUCCESS",
    "alert_level": "NORMAL",
    "recommended_action": "observation",
    "reasoning_summary": "Heart rate of 84 bpm is within normal range ...",
    "news2": { "heart_rate_score": 0, "sbp_score": 0, "total_score": 0 },
    "sepsis_risk_flag": false,
    "rule_based_only": false
  },

  "disclaimer": "CLINICAL DECISION SUPPORT ONLY ..."
}
```

---

## Known Limitations

1. **No SpO2 / BP from patch** — The ECG patch provides only heart rate and rhythm information. Sentinel values are substituted for NEWS2 to run, but SBP, DBP, SpO2 sub-scores are meaningless without real measurements.

2. **LLM does not see arrhythmia burden** — The current MedGemma `VitalsSnapshotInput` schema has no `additional_context` field. The arrhythmia burden, beat class counts, and HRV data are captured in the output report but not forwarded to the MedGemma LLM. Adding this field to `vitals/schemas.py` and threading it through `agent/prompts.py` would close this gap.

3. **Single-segment scope** — The bridge processes one segment at a time. For a continuous monitoring workflow, call the bridge in a loop or wrap it in a scheduler.

4. **FAIR-quality recordings** — MedGemma is still called for FAIR-quality recordings but the ECG arrhythmia confidence is low. The output `ecg_arrhythmia.model_confidence` field will indicate this.

5. **Disclaimer** — All outputs are clinical decision support only. Do not act on any output without full bedside vital-sign measurement and clinician review.
