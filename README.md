# Fake News Detection — Project Setup Guide

## Your folder structure (after setup)
```
c:\Projects\Fake_news_detection\
│
├── True.csv                  ← Paste here from Kaggle zip
├── Fake.csv                  ← Paste here from Kaggle zip
│
├── install_packages.bat      ← Run ONCE to install everything
├── verify_cuda.bat           ← Run after install to confirm GPU
│
├── fake_news_detection.ipynb ← The main notebook (I will create this)
├── comparison.csv            ← Generated during training
│
├── report_assets/            ← All PNGs saved here (auto-created)
│
└── .venv/                    ← The isolated Python environment
```

## Setup steps (do in this order)

### Step 1 — Put the CSVs in this folder
Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset  
Extract `True.csv` and `Fake.csv` directly here.

### Step 2 — Run the installer (once)
Double-click `install_packages.bat` OR open a terminal here and run:
```
install_packages.bat
```
This takes ~15-30 minutes (PyTorch CUDA wheel is ~2 GB).

### Step 3 — Verify your GPU
Run:
```
verify_cuda.bat
```
Expected output:
```
PyTorch version: 2.x.x+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
```
If CUDA shows False, tell your assistant before proceeding.

### Step 4 — Open the notebook
```
c:\Projects\Fake_news_detection\.venv\Scripts\jupyter.exe notebook
```
Select kernel: **Python (Fake News)**

---
*Environment: Python 3.12.10 | CUDA 12.8 | RTX 3050 Laptop 4 GB*
