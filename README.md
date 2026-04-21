# EEG Seizure Analysis - Portable Project

This project contains a portable Jupyter Notebook and Python script for Lab 3 EEG analysis based on `eeg14.edf`.

## Project structure

- `Lab3_EEG_eeg14_portable.ipynb` - Jupyter Notebook version
- `analyze_eeg14_portable.py` - Python script version
- `requirements.txt` - required Python packages
- `data/` - EEG and annotation files
- `figures/` - output figures will be saved here

## How to run locally

1. Create and activate a Python environment
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Run the notebook in Jupyter, or run the script:

```bash
python analyze_eeg14_portable.py
```

## Why this version is portable

- No absolute Windows paths are used
- The code searches for files in:
  - the project root
  - `./data/`
- This makes it suitable for:
  - your local computer
  - GitHub repositories
  - other computers with the same project structure

## GitHub note

The EDF file is included in `data/`, and its size is below GitHub's 100 MB file limit.
If you later replace it with larger files, consider using Git LFS.

## Required files

- `data/eeg14.edf`
- `data/annotations_2017_A.csv`
- `data/annotations_2017_B.csv`
- `data/annotations_2017_C.csv`
