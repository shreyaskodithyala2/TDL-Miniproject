# Bearing fault diagnosis + health-score prediction (1D CNN)

This repo contains a small end-to-end pipeline for bearing-condition data:

1. **Split** raw per-condition CSVs into a consistent train/test split (`split_dataset.py`).
2. **Preprocess** CSVs by adding a coarse *State* label and merging a bearing’s lifecycle (healthy → developing → faulty) into a single file (`preprocess_dataset.py`).
3. **Annotate + normalize**: create the final learning labels (*Health_Score* regression + *Fault_Type* classification) and normalize sensor channels (`annotate_normalize.py`).
4. **Train** a multi-task 1D CNN (`vibration_cnn.py`).

## Repo layout (what every file/folder is doing)

### Top-level files

- `vibration_cnn.py`
  - Defines the **PyTorch 1D CNN** model `VibrationCNN`.
  - Implements `BearingDataset`, which:
    - reads per-bearing CSVs,
    - windows the `Accelerometer` signal into fixed-length segments,
    - uses the label at the end of each window (`Health_Score`, `Fault_Type`).
  - Contains a full **training loop** with:
    - bearing-level train/validation split,
    - multi-task loss (MSE for health-score regression + cross-entropy for fault-type classification),
    - early stopping,
    - model checkpointing to `best_model.pth`,
    - plot export to `training_curves.png`,
    - final validation evaluation.

- `annotate_normalize.py`
  - Converts the coarse lifecycle `State` column into final ML labels:
    - `Health_Score`: discrete mapping (healthy=1.0, developing=0.5, faulty=0.0), then **Gaussian smoothing** to create a continuous degradation curve.
    - `Fault_Type`: integer class label:
      - `0` healthy
      - `1` inner race fault
      - `2` outer race fault
      - `3` ball fault
      - `4` cage fault
  - Applies **Z-score normalization** to sensor columns (configured as `Accelerometer` + `Acoustic`).
    - Stats (μ, σ) are computed **only from training bearings** and then reused for testing bearings (prevents leakage).
  - Operates on `dataset_split/training/Bearing_*.csv` and `dataset_split/testing/Bearing_*.csv`.

- `preprocess_dataset.py`
  - Adds a **`State` column** to each per-condition CSV based on filename condition:
    - condition `0` → `State = 0.0` (healthy)
    - condition `1` → `State = 0.5` (developing fault)
    - condition `2` → `State = 1.0` (faulty)
  - For each bearing, **merges three CSVs** in lifecycle order:
    - `H_<bearing>_0.csv` then `<FaultCat>_<bearing>_1.csv` then `<FaultCat>_<bearing>_2.csv`
  - Writes merged outputs as `Bearing_<N>.csv` inside `dataset_split/training/` and `dataset_split/testing/`.

- `split_dataset.py`
  - Creates the folders:
    - `dataset_split/training/`
    - `dataset_split/testing/`
  - Copies a fixed list of raw CSVs into those folders so the project has a **reproducible train/test split**.
  - Note: this script expects the raw data directory at `Data/1_CSV_Raw_Data_Files (.csv)/`.

- `best_model.pth`
  - The **saved PyTorch checkpoint** produced by `vibration_cnn.py` when validation loss improves.

- `training_curves.png`
  - A plot created by `vibration_cnn.py` showing training/validation loss and accuracy curves.

- `training.log`
  - A log file captured during a training run (epoch metrics, early stopping, etc.).

- `training.pid`
  - The process ID recorded while training was running (useful if training was launched in the background).

- `1-s2.0-S2352340923004456-main.pdf`
  - A reference paper included with the project.

### Folders

- `dataset_split/`
  - This is the working dataset area after splitting/merging/annotation.
  - `dataset_split/training/` contains per-bearing training CSVs (`Bearing_1.csv`, …).
  - `dataset_split/testing/` contains per-bearing testing CSVs (`Bearing_5.csv`, …).

- `Initial_Data/`
  - Raw source CSVs grouped by fault type:
    - `1_Healthy/` (`H_..._0.csv`)
    - `2_Inner_Race_Faults/` (`I_..._1.csv`, `I_..._2.csv`)
    - `3_Outer_Race_Faults/` (`O_..._1.csv`, `O_..._2.csv`)
    - `4_Ball_Faults/` (`B_..._1.csv`, `B_..._2.csv`)
    - `5_Cage_Faults/` (`C_..._1.csv`, `C_..._2.csv`)

- `__pycache__/`
  - Python bytecode cache created automatically by the interpreter.

## Typical workflow

1. (Optional) Create the deterministic train/test split:
   - Run `split_dataset.py` (but make sure the raw-data folder matches the script expectation).

2. Add `State` and merge lifecycle files into `Bearing_<N>.csv`:
   - Run `preprocess_dataset.py`.

3. Create final labels + normalize:
   - Run `annotate_normalize.py`.

4. Train the model:
   - Run `vibration_cnn.py`.

## Notes / assumptions

- `vibration_cnn.py` expects the final per-bearing CSVs to contain at least:
  - `Accelerometer`, `Health_Score`, `Fault_Type`
- `annotate_normalize.py` additionally expects:
  - `State` (from preprocessing)
  - `Acoustic` (it normalizes it if present as configured)
- Device selection in training prefers: `cuda` → `mps` (Apple Silicon) → CPU.
