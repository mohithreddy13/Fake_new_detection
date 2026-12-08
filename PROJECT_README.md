# Fake News Detection — Multi-Model Comparison

University AI/ML course assignment. A binary text classifier (label 0 = real news, 1 = fake news) built, trained and fairly compared in four different architectures on one identical test set, end to end in a single Jupyter notebook.

## Overview

| Model | Architecture | Hardware | Accuracy | F1 | ROC-AUC | Train time |
|---|---|---|---|---|---|---|
| 1 | TF-IDF + Logistic Regression | CPU | 0.9928 | 0.9920 | 0.9994 | 0.33 s |
| 2 | LSTM (Keras) | CPU | 0.9695 | 0.9667 | 0.9899 | 258 s |
| 3 | BiLSTM (Keras) | CPU | 0.9984 | 0.9983 | 0.9997 | 229.5 s |
| 4 | DistilBERT (fine-tuned, PyTorch) | RTX 3050 GPU | 0.9992 | 0.9991 | 1.0000 | 990.6 s |

All four models are evaluated on the exact same stratified test set of 3,866 articles with accuracy, precision, recall, F1, ROC-AUC and training time.

## Dataset

- Source: Kaggle — [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (`True.csv`, `Fake.csv`).
- Loaded: 21,417 real + 23,481 fake = 44,898 articles (the Kaggle card lists 23,502 fake; the ground-truth parsed CSV contains 23,481 records).
- Cleaning: 5,793 exact duplicate articles and 452 rows with empty/no usable text removed → **38,653 clean articles** (21,196 real / 17,457 fake).
- Data-leakage prevention: only the `title` and `text` columns are used as features. The `subject` and `date` columns are dropped — they would let a model "cheat" and fail in real deployment.
- Split: 80% train / 10% validation / 10% test, stratified by label, `random_state=42` → 30,922 / 3,865 / 3,866.

## Project structure

```
Fake_news_detection/
├── fake_news_detection.ipynb   # the whole project, executed top-to-bottom (66 cells)
├── comparison.csv              # final 4-model metrics table
├── report_assets/              # 12 PNG figures: EDA, training curves, confusion matrices, comparison
├── kaggle_dataset/             # True.csv + Fake.csv (download, see below)
├── requirements.txt            # dependency list
└── README.md                   # this file
```

The `.venv`, `nltk_data` and model caches are intentionally **not** part of the package — everything is rebuildable from `requirements.txt`.

## Setup (Windows)

1. Install Python 3.12 from python.org — tick **"Add python.exe to PATH"**.
2. In the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. GPU acceleration for Model 4 (optional, for NVIDIA GPUs):
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
   CPU-only fallback: `pip install torch` (slower DistilBERT; use the documented reduced-training fallback in the notebook).
4. Register the Jupyter kernel and download the stopwords list:
   ```
   python -m ipykernel install --user --name fake_news_venv --display-name "fake_news_venv"
   python -c "import nltk; nltk.download('stopwords')"
   ```

## Data placement

Download the dataset ZIP from the Kaggle page above (free account required), extract, and place `True.csv` and `Fake.csv` inside a `kaggle_dataset/` subfolder (~120 MB). The CSV path variables are defined at the top of the notebook — adjust them there if you place the files elsewhere.

## How to run

Open `fake_news_detection.ipynb` in Jupyter, select the kernel `fake_news_venv`, then **Run All**. Full run takes about 35 minutes on the reference machine (EDA and cleaning ~5 min, Models 1–3 ~8 min, DistilBERT ~17 min on GPU). All outputs, metrics and figures shown in the submitted notebook were produced by exactly this run.

## Honest notes and limitations

- DistilBERT was fine-tuned on a stratified 20,000-row subsample (batch 16, max length 256) to fit the 4 GB GPU memory limit, but was **evaluated on the full 3,866-article test set** — identical to the other models, so the comparison is fair.
- BiLSTM reached recall 1.0000: it missed zero fake articles in the test set; its 6 errors were all real articles wrongly flagged — a desirable trade-off for a misinformation filter.
- The Logistic Regression baseline (0.9928) outperforms the plain LSTM (0.9695): this dataset is stylometrically easy (real articles follow Reuters wire style, fake articles are dramatic), so word-frequency features alone are strong. This is discussed in the project report.
- TF-IDF and the Keras tokenizer are fitted on the training split only; validation and test splits are transformed, never fitted.

## Outputs produced

`comparison.csv` plus 12 figures in `report_assets/`: class balance, article length histogram, top-20 words per class, real-vs-fake word clouds, training curves and confusion matrices for LSTM / BiLSTM / DistilBERT, and the final model comparison chart.
