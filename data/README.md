# Data directory

## Raw data is not included

This repository does **not** ship the Avazu training or test files. They are large, competition-governed, and require your own Kaggle account with the competition rules accepted.

## Dataset source

This project uses the **[Avazu CTR Prediction](https://www.kaggle.com/c/avazu-ctr-prediction)** dataset from Kaggle (notably `train.gz` for the notebook workflow).

## Local rerun layout

If you want to rerun the notebook locally without relying on `kagglehub` download paths:

1. Download the competition files from Kaggle.
2. Place artifacts such as `train.gz` in this `data/` folder (or another path you control).
3. Point the notebook’s `DATA_PATH` variable at your local file.

## Git hygiene

Do **not** commit large binaries or extracted CSVs. Patterns such as `*.csv`, `*.zip`, `*.gz`, `*.parquet`, and `data/raw/` / `data/processed/` are ignored in the root `.gitignore` to help prevent accidental pushes.
