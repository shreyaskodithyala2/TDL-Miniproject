"""
Annotation & Normalization Pipeline
=====================================
Step 1 – Dual-Label Annotation
  • Health_Score = 1.0 - State   (0→1.0 healthy, 0.5→0.5, 1.0→0.0 faulty)
  • Fault_Type  = 0 (healthy) | 1 (Inner) | 2 (Outer) | 3 (Ball) | 4 (Cage)
    - assigned from discrete State BEFORE smoothing

Step 2 – Gaussian smoothing on Health_Score
  • Smooth the 1.0 → 0.5 → 0.0 step-function into a continuous degradation curve
  • Enforce non-increasing with cumulative-minimum post-smoothing

Step 3 – Z-score normalization (Accelerometer + Acoustic only)
  • Compute μ / σ from ALL training bearings combined
  • Apply identical transform to training AND testing (no leakage)

Inputs  : dataset_split/training/Bearing_N.csv  (merged, 1.26 M rows each)
Outputs : dataset_split/training/Bearing_N.csv  (in-place overwrite)
          dataset_split/testing/Bearing_N.csv   (in-place overwrite)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
SPLIT_DIR = BASE_DIR / "dataset_split"
TRAIN_DIR = SPLIT_DIR / "training"
TEST_DIR  = SPLIT_DIR / "testing"

# ─── Config ───────────────────────────────────────────────────────────────────
GAUSSIAN_SIGMA  = 15_000     # ~3.6% of one 420 k-row stage → smooth transition
SENSOR_COLS     = ["Accelerometer", "Acoustic"]

TRAINING_BEARINGS = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19]
TESTING_BEARINGS  = [5, 10, 15, 20]

# ─── State → Health_Score (inverse degradation) ───────────────────────────────
STATE_TO_HEALTH = {0.0: 1.0, 0.5: 0.5, 1.0: 0.0}

# ─── Bearing number → Fault_Type (for developing/faulty rows) ─────────────────
def fault_type_for_bearing(b: int) -> int:
    if  1 <= b <=  5: return 1   # Inner Race
    if  6 <= b <= 10: return 2   # Outer Race
    if 11 <= b <= 15: return 3   # Ball
    if 16 <= b <= 20: return 4   # Cage
    raise ValueError(f"Unknown bearing: {b}")


# ─── Step 1 + 2: Annotate and smooth one bearing file ─────────────────────────
def annotate_and_smooth(df: pd.DataFrame, bearing_num: int) -> pd.DataFrame:
    # Health_Score (discrete first)
    df["Health_Score"] = df["State"].map(STATE_TO_HEALTH)

    # Fault_Type — assigned on discrete Health_Score BEFORE smoothing
    ft = fault_type_for_bearing(bearing_num)
    df["Fault_Type"] = np.where(df["Health_Score"] == 1.0, 0, ft)

    # Gaussian smoothing on Health_Score → continuous degradation curve
    smoothed = gaussian_filter1d(df["Health_Score"].values.astype(np.float64),
                                 sigma=GAUSSIAN_SIGMA)

    # Enforce non-increasing (monotone degradation) via cumulative minimum
    smoothed = np.minimum.accumulate(smoothed)

    # Clip to valid range [0, 1]
    smoothed = np.clip(smoothed, 0.0, 1.0)

    df["Health_Score"] = smoothed
    return df


# ─── Step 3 helpers: compute running stats across training files ───────────────
def compute_training_stats() -> dict:
    """
    Two-pass online mean & std using Welford-style aggregation.
    Avoids loading all 16 files at once.
    """
    print("\n[Step 3] Computing Z-score stats from training data ...")
    stats: dict[str, dict] = {col: {"n": 0, "mean": 0.0, "M2": 0.0}
                               for col in SENSOR_COLS}

    for b in TRAINING_BEARINGS:
        path = TRAIN_DIR / f"Bearing_{b}.csv"
        df   = pd.read_csv(path, usecols=SENSOR_COLS)
        for col in SENSOR_COLS:
            vals = df[col].values
            for x in vals:
                s = stats[col]
                s["n"]    += 1
                delta      = x - s["mean"]
                s["mean"] += delta / s["n"]
                s["M2"]   += delta * (x - s["mean"])
        print(f"   processed Bearing_{b}.csv for stats")

    result = {}
    for col in SENSOR_COLS:
        s   = stats[col]
        std = np.sqrt(s["M2"] / (s["n"] - 1))
        result[col] = {"mean": s["mean"], "std": std}
        print(f"   {col:15s}  μ={s['mean']:.6f}  σ={std:.6f}")

    return result


def zscore_normalize(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    for col in SENSOR_COLS:
        mu  = stats[col]["mean"]
        sig = stats[col]["std"]
        df[col] = (df[col] - mu) / sig
    return df


# ─── Process a single bearing file end-to-end ─────────────────────────────────
def process_file(bearing_num: int, folder: Path, stats: dict, split_label: str):
    path = folder / f"Bearing_{bearing_num}.csv"
    print(f"\n Processing [{split_label}] Bearing_{bearing_num}.csv ...")

    df = pd.read_csv(path)

    # Step 1 + 2: Annotate and smooth
    df = annotate_and_smooth(df, bearing_num)

    # Step 3: Z-score normalize
    df = zscore_normalize(df, stats)

    # Overwrite in place
    df.to_csv(path, index=False)

    # Quick sanity check
    hs = df["Health_Score"]
    ft = df["Fault_Type"].unique()
    print(f"   Health_Score range : [{hs.min():.4f}, {hs.max():.4f}]  "
          f"non-increasing: {(np.diff(hs.values) <= 1e-9).all()}")
    print(f"   Fault_Type values  : {sorted(ft)}")
    print(f"   Accel μ (post-norm): {df['Accelerometer'].mean():.6f}  "
          f"σ: {df['Accelerometer'].std():.6f}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Annotation & Normalization Pipeline")
    print("=" * 65)

    # ── Step 3a: compute stats from training set ───────────────────────────────
    stats = compute_training_stats()

    # ── Process training files ────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Processing TRAINING files")
    print("=" * 65)
    for b in TRAINING_BEARINGS:
        process_file(b, TRAIN_DIR, stats, "train")

    # ── Process testing files (same stats — no leakage) ───────────────────────
    print("\n" + "=" * 65)
    print("  Processing TESTING files (using training stats)")
    print("=" * 65)
    for b in TESTING_BEARINGS:
        process_file(b, TEST_DIR, stats, "test")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ✅  All files annotated, smoothed, and normalized.")
    print("=" * 65)
    print("\nColumns in each output CSV:")
    sample = pd.read_csv(TRAIN_DIR / "Bearing_1.csv", nrows=2)
    for c in sample.columns:
        print(f"   • {c}")
    print(f"\nTraining files : {len(TRAINING_BEARINGS)}  (Bearings {TRAINING_BEARINGS})")
    print(f"Testing  files : {len(TESTING_BEARINGS)}   (Bearings {TESTING_BEARINGS})")
    print(f"\nZ-score stats used:")
    for col, s in stats.items():
        print(f"   {col:15s}  μ = {s['mean']:.6f}   σ = {s['std']:.6f}")


if __name__ == "__main__":
    main()
