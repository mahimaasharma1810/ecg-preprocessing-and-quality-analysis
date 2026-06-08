"""
ecg_split_utils.py
==================
Shared patient-wise train/val/test split for ECG beat datasets.

Both train_cnn_v2.py and train_ml_v2.py import make_patient_splits() from
here.  The first script to run computes and saves splits.json; the second
loads it — guaranteeing identical train/val/test record assignments.

Splitting is always by patient/record, never at the beat level, to prevent
data leakage (a model memorising patient morphology inflates test accuracy).
"""

import os
import json
import numpy as np
from collections import Counter


def make_patient_splits(
    record_ids: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
    splits_json: str = None,
    class_names: list = None,
) -> tuple:
    """
    Patient-wise train / val / test split with class-coverage guarantee.

    Algorithm
    ---------
    1. Shuffle all unique record IDs with `seed`.
    2. Greedy pass: assign records to test first, then val, prioritising
       any record that adds a class not yet covered in that fold.
    3. Remaining records → train.
    4. Save result to `splits_json` (JSON with lists of record IDs).
       On subsequent calls with the same path the saved split is loaded
       directly — both training scripts therefore always use the same fold.

    Parameters
    ----------
    record_ids  : 1-D array mapping each beat to its source record ID.
    y           : integer label array, same length as record_ids.
    val_ratio   : fraction of records reserved for validation.
    test_ratio  : fraction of records reserved for test.
    seed        : RNG seed for reproducible shuffling.
    splits_json : path to save / load the split; None → no persistence.
    class_names : display names for printing per-class counts.

    Returns
    -------
    (train_mask, val_mask, test_mask) — boolean arrays of length len(y).
    """
    if class_names is None:
        class_names = ["N", "S", "V", "F", "Q"]

    unique = np.unique(record_ids)

    if splits_json and os.path.exists(splits_json):
        with open(splits_json) as f:
            data = json.load(f)
        train_ids = {str(r) for r in data["train_records"]}
        val_ids   = {str(r) for r in data["val_records"]}
        test_ids  = {str(r) for r in data["test_records"]}
        print(f"[SPLIT] Loaded existing split from {splits_json}")
        new_recs = {str(r) for r in unique} - (train_ids | val_ids | test_ids)
        if new_recs:
            print(f"[SPLIT] WARNING: {len(new_recs)} new record(s) not in saved "
                  f"split — appending to train.")
            train_ids |= new_recs
    else:
        rng      = np.random.default_rng(seed)
        shuffled = rng.permutation(unique)

        # Count S-beats per record (S class is index 1)
        s_counts = {uid: int(np.sum((record_ids == uid) & (y == 1)))
                    for uid in unique}
        total_s = sum(s_counts.values())
        
        target_s_test = int(total_s * test_ratio)
        target_s_val  = int(total_s * val_ratio)

        rec_to_cls  = {uid: set(np.unique(y[record_ids == uid]).tolist())
                       for uid in unique}
        all_classes = set(np.unique(y).tolist())

        n_test_recs = max(1, int(len(shuffled) * test_ratio))
        n_val_recs  = max(1, int(len(shuffled) * val_ratio))

        # Balanced greedy pass
        test_set = _balanced_greedy_fill(shuffled, n_test_recs, target_s_test, 
                                          rec_to_cls, s_counts, all_classes)
        remaining = np.array([r for r in shuffled if r not in test_set])
        val_set  = _balanced_greedy_fill(remaining, n_val_recs, target_s_val,
                                         rec_to_cls, s_counts, all_classes)

        test_ids  = {str(r) for r in test_set}
        val_ids   = {str(r) for r in val_set}
        train_ids = {str(r) for r in unique} - test_ids - val_ids

        if splits_json:
            os.makedirs(os.path.dirname(os.path.abspath(splits_json)),
                        exist_ok=True)
            with open(splits_json, "w") as f:
                json.dump({
                    "seed":          seed,
                    "val_ratio":     val_ratio,
                    "test_ratio":    test_ratio,
                    "train_records": sorted(train_ids),
                    "val_records":   sorted(val_ids),
                    "test_records":  sorted(test_ids),
                }, f, indent=2)
            print(f"[SPLIT] Saved new split → {splits_json}")

    rec_str    = np.array([str(r) for r in record_ids])
    train_mask = np.array([r in train_ids for r in rec_str])
    val_mask   = np.array([r in val_ids   for r in rec_str])
    test_mask  = np.array([r in test_ids  for r in rec_str])

    _print_stats(record_ids, y, train_mask, val_mask, test_mask, class_names)
    return train_mask, val_mask, test_mask


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _balanced_greedy_fill(candidates, n_rec_target, n_s_target, 
                          rec_to_cls, s_counts, all_classes):
    """
    Select records prioritising:
    1. Coverage of all classes.
    2. Reaching target S-beat count.
    3. Not exceeding record count target.
    """
    selected = set()
    covered  = set()
    current_s = 0
    
    # Sort candidates: records with S-beats first if we need more S-beats
    # Actually, let's just iterate and be greedy.
    
    # Pass 1: Class coverage
    for uid in candidates:
        if len(selected) >= n_rec_target:
            break
        if rec_to_cls.get(uid, set()) & (all_classes - covered):
            selected.add(uid)
            covered |= rec_to_cls.get(uid, set())
            current_s += s_counts.get(uid, 0)

    # Pass 2: S-beat target
    if current_s < n_s_target:
        for uid in candidates:
            if len(selected) >= n_rec_target or current_s >= n_s_target:
                break
            if uid not in selected and s_counts.get(uid, 0) > 0:
                selected.add(uid)
                current_s += s_counts.get(uid, 0)
                covered |= rec_to_cls.get(uid, set())

    # Pass 3: Fill remaining record slots
    for uid in candidates:
        if len(selected) >= n_rec_target:
            break
        if uid not in selected:
            selected.add(uid)
    
    return selected


def _print_stats(record_ids, y, train_mask, val_mask, test_mask, class_names):
    for name, mask in [("TRAIN", train_mask), ("VAL", val_mask), ("TEST", test_mask)]:
        counts = Counter(y[mask].tolist())
        n_recs = len(set(record_ids[mask].tolist()))
        parts  = [f"{class_names[k]}={counts.get(k, 0)}"
                  for k in range(len(class_names))
                  if counts.get(k, 0) > 0]
        print(f"  [{name}] {mask.sum():6,} beats  {n_recs:3} records  "
              f"[{' | '.join(parts)}]")
