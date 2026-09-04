# CliniAura real-time ECG bridge

Live, real-time bridge scripts for the CliniAura dashboard's ECG display and
rhythm assessment. **Distinct from `Emed/`** in this repo — `Emed/` is an
offline, batch pipeline that processes stored patch recordings segment by
segment; these scripts poll a live central DB (shared across the CliniAura
Nano edge devices) on a short interval and feed a live-updating dashboard.

## Scripts

- **`ecg_clean_display_bridge.py`** — publishes the device's own `ecg_clean`
  values for the dashboard waveform chart. Sorts by real device timestamp and
  merges exact-duplicate timestamps only (the device clock is 1ms resolution
  and routinely double-stamps samples) — no resample, no filter. The chart
  doesn't need a uniform sample grid, so it reads this instead of the
  resampled table below.

- **`ecg_realtime_bridge.py`** — resamples onto a uniform 125Hz grid and runs
  `ecg_pipeline_core.py`'s filter chain, for the rhythm engine's peak-detection
  math specifically (which does require a uniform grid). As of the current
  version, `already_bandpass_filtered=True` and `skip_emg_suppress=True` are
  both set: ProRhythm's device-side `ecg_clean` is already bandpass-filtered
  (confirmed with the patch team), and the Kalman EMG-suppression step was
  measured erasing roughly two-thirds of real QRS complexes on this device's
  signal — see the file's own comments for the peak-detection numbers that
  led to disabling it.

- **`ecg_medgemma_service.py`** — the rhythm/verdict/MedGemma-narrative
  service behind the dashboard's "ECG AI Assessment" panel. Reads
  `ecg_raw_live` directly (does its own internal resample), computes
  deterministic RR-interval features and an SQI-gated verdict, and generates
  a short narrative via MedGemma with a structural anti-hallucination
  validation layer (in `rhythm/narrative.py`, over in the `ECG_PIPELINE`
  repo) that discards the model's output entirely if any number or wording
  doesn't match the evidence.

## Data flow

```
device ecg_clean
  -> prorithm_websocket_server.py (verbatim, no transform)
  -> ecg_raw_live (central DB)
       -> ecg_clean_display_bridge.py -> ecg_clean_live -> dashboard waveform
       -> ecg_realtime_bridge.py -> ecg_filtered_live (rhythm engine input,
          currently unused downstream since ecg_medgemma_service.py reads
          ecg_raw_live directly)
       -> ecg_medgemma_service.py -> ecg_assessment_live -> "ECG AI
          Assessment" panel
```
