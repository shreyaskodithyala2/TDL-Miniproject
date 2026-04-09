"""
Dataset Split Script for Bearing Fault Data
============================================
Creates dataset_split/training/ and dataset_split/testing/ and
copies exactly the CSV files listed by the user.

Source folder layout:
  Data/1_CSV_Raw_Data_Files (.csv)/
    1_Healthy/          → H_<N>_0.csv
    2_Inner_Race_Faults/→ I_<N>_1.csv, I_<N>_2.csv
    3_Outer_Race_Faults/→ O_<N>_1.csv, O_<N>_2.csv
    4_Ball_Faults/      → B_<N>_1.csv, B_<N>_2.csv
    5_Cage_Faults/      → C_<N>_1.csv, C_<N>_2.csv
"""

import os
import shutil

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "Data", "1_CSV_Raw_Data_Files (.csv)")
SPLIT_DIR = os.path.join(BASE_DIR, "dataset_split")
TRAIN_DIR = os.path.join(SPLIT_DIR, "training")
TEST_DIR  = os.path.join(SPLIT_DIR, "testing")

# ─── Source folder for each category prefix ───────────────────────────────────
CATEGORY_SRC = {
    "H": os.path.join(DATA_DIR, "1_Healthy"),
    "I": os.path.join(DATA_DIR, "2_Inner_Race_Faults"),
    "O": os.path.join(DATA_DIR, "3_Outer_Race_Faults"),
    "B": os.path.join(DATA_DIR, "4_Ball_Faults"),
    "C": os.path.join(DATA_DIR, "5_Cage_Faults"),
}

# ─── Exact file lists ─────────────────────────────────────────────────────────
# Format: (category_prefix, bearing_number, condition)
# Actual filename: <CAT>_<BEARING>_<CONDITION>.csv

TRAINING_FILES = [
    # Inner Race — bearings 1-4
    ("H", 1, 0), ("I", 1, 1), ("I", 1, 2),
    ("H", 2, 0), ("I", 2, 1), ("I", 2, 2),
    ("H", 3, 0), ("I", 3, 1), ("I", 3, 2),
    ("H", 4, 0), ("I", 4, 1), ("I", 4, 2),
    # Outer Race — bearings 6-9
    ("H", 6, 0), ("O", 6, 1), ("O", 6, 2),
    ("H", 7, 0), ("O", 7, 1), ("O", 7, 2),
    ("H", 8, 0), ("O", 8, 1), ("O", 8, 2),
    ("H", 9, 0), ("O", 9, 1), ("O", 9, 2),
    # Ball Fault — bearings 11-14
    ("H", 11, 0), ("B", 11, 1), ("B", 11, 2),
    ("H", 12, 0), ("B", 12, 1), ("B", 12, 2),
    ("H", 13, 0), ("B", 13, 1), ("B", 13, 2),
    ("H", 14, 0), ("B", 14, 1), ("B", 14, 2),
    # Cage Fault — bearings 16-19
    ("H", 16, 0), ("C", 16, 1), ("C", 16, 2),
    ("H", 17, 0), ("C", 17, 1), ("C", 17, 2),
    ("H", 18, 0), ("C", 18, 1), ("C", 18, 2),
    ("H", 19, 0), ("C", 19, 1), ("C", 19, 2),
]

TESTING_FILES = [
    # Inner Race — bearing 5
    ("H", 5, 0), ("I", 5, 1), ("I", 5, 2),
    # Outer Race — bearing 10
    ("H", 10, 0), ("O", 10, 1), ("O", 10, 2),
    # Ball Fault — bearing 15
    ("H", 15, 0), ("B", 15, 1), ("B", 15, 2),
    # Cage Fault — bearing 20
    ("H", 20, 0), ("C", 20, 1), ("C", 20, 2),
]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def filename(cat: str, bearing: int, cond: int) -> str:
    return f"{cat}_{bearing}_{cond}.csv"


def copy_file(cat: str, bearing: int, cond: int, dest_dir: str) -> str:
    fname = filename(cat, bearing, cond)
    src   = os.path.join(CATEGORY_SRC[cat], fname)
    dest  = os.path.join(dest_dir, fname)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Source file not found: {src}")
    shutil.copy2(src, dest)
    return fname


def copy_all(file_list: list, dest_dir: str) -> list[str]:
    copied = []
    for cat, bearing, cond in file_list:
        copied.append(copy_file(cat, bearing, cond, dest_dir))
    return copied


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Clean slate — remove old split if it exists
    if os.path.exists(SPLIT_DIR):
        shutil.rmtree(SPLIT_DIR)
    os.makedirs(TRAIN_DIR)
    os.makedirs(TEST_DIR)

    print("Copying training files...")
    train_files = copy_all(TRAINING_FILES, TRAIN_DIR)

    print("Copying testing files...")
    test_files  = copy_all(TESTING_FILES,  TEST_DIR)

    # ── Verify no overlap ─────────────────────────────────────────────────────
    overlap = set(train_files) & set(test_files)
    if overlap:
        print(f"\n⚠️  OVERLAP DETECTED: {overlap}")
    else:
        print("\n✅ No overlap between training and testing sets.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Dataset Split Summary")
    print("=" * 60)

    for label, files, dest in [
        ("TRAINING", train_files, TRAIN_DIR),
        ("TESTING",  test_files,  TEST_DIR),
    ]:
        print(f"\n📂 {label}  ({dest})")
        print(f"   Total files: {len(files)}")
        for f in files:
            print(f"   • {f}")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
