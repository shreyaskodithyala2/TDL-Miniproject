"""
Preprocessing Script: Add State Column & Merge Per-Bearing CSVs
================================================================
Step 1 – Add a 'State' column to every CSV based on filename condition:
    condition 0 → State = 0.0   (Healthy)
    condition 1 → State = 0.5   (Developing Fault)
    condition 2 → State = 1.0   (Faulty)

Step 2 – Merge each bearing's three CSVs (0 → 1 → 2) into one file:
    Output: Bearing_<N>.csv  (sequential: healthy first, then developing, then faulty)

Works on both dataset_split/training/ and dataset_split/testing/.
"""

import os
import pandas as pd
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
SPLIT_DIR = BASE_DIR / "dataset_split"

# ─── State mapping ────────────────────────────────────────────────────────────
STATE_MAP = {0: 0.0, 1: 0.5, 2: 1.0}

# ─── Bearing groups (cat, bearing_number) ─────────────────────────────────────
# Healthy files always come from prefix H; fault files from their own prefix.
# The condition gives: healthy (0), developing (1), faulty (2).
# For each bearing we need to know which fault-category prefix to use for conds 1 & 2.

TRAINING_BEARINGS = [
    # (fault_cat, bearing_number)
    ("I",  1), ("I",  2), ("I",  3), ("I",  4),   # Inner Race
    ("O",  6), ("O",  7), ("O",  8), ("O",  9),   # Outer Race
    ("B", 11), ("B", 12), ("B", 13), ("B", 14),   # Ball
    ("C", 16), ("C", 17), ("C", 18), ("C", 19),   # Cage
]

TESTING_BEARINGS = [
    ("I",  5),   # Inner Race
    ("O", 10),   # Outer Race
    ("B", 15),   # Ball
    ("C", 20),   # Cage
]


def files_for_bearing(fault_cat: str, bearing: int) -> list[tuple[str, int]]:
    """
    Return (filename_prefix, condition) triples in lifecycle order.
    condition 0 always uses 'H' prefix; 1 and 2 use the fault category.
    """
    return [
        (f"H_{bearing}_0.csv",         0),
        (f"{fault_cat}_{bearing}_1.csv", 1),
        (f"{fault_cat}_{bearing}_2.csv", 2),
    ]


def process_split(split_name: str, bearing_list: list[tuple[str, int]]):
    split_dir = SPLIT_DIR / split_name
    print(f"\n{'='*60}")
    print(f"  Processing: {split_name.upper()}  ({split_dir})")
    print(f"{'='*60}")

    for fault_cat, bearing in bearing_list:
        parts = files_for_bearing(fault_cat, bearing)
        frames = []

        for fname, cond in parts:
            fpath = split_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing: {fpath}")

            # Read CSV (handle UTF-8 BOM)
            df = pd.read_csv(fpath, encoding="utf-8-sig")

            # Add State column
            df["State"] = STATE_MAP[cond]

            frames.append(df)
            print(f"   ✔ {fname:30s}  rows={len(df):>7,}  State={STATE_MAP[cond]}")

        # Merge: healthy → developing → faulty
        merged = pd.concat(frames, ignore_index=True)

        out_path = split_dir / f"Bearing_{bearing}.csv"
        merged.to_csv(out_path, index=False)
        print(f"   ➜ Merged → {out_path.name}  (total rows: {len(merged):,})\n")


def main():
    process_split("training", TRAINING_BEARINGS)
    process_split("testing",  TESTING_BEARINGS)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  All merges complete!")
    print("=" * 60)
    for split in ("training", "testing"):
        merged_files = sorted((SPLIT_DIR / split).glob("Bearing_*.csv"))
        print(f"\n📂 {split}/  →  {len(merged_files)} merged file(s)")
        for f in merged_files:
            rows = sum(1 for _ in open(f)) - 1  # subtract header
            print(f"   • {f.name}  ({rows:,} rows)")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
