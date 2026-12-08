r"""
fake_news_pipeline.py
Runs all 9 phases of the Fake-News Detection project end-to-end.
Outputs are printed to console and all PNGs are saved to report_assets/.
Run from: c:\Projects\Fake_news_detection\
Using:    .venv\Scripts\python.exe fake_news_pipeline.py
"""
import os, sys, time, warnings, subprocess
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # silence TF C++ logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"         # silence oneDNN note
os.environ["MPLCONFIGDIR"] = r"C:\Users\mohit\AppData\Local\Temp\mplcfg"
warnings.filterwarnings("ignore")

# ─── helper: phase banner ────────────────────────────────────────────────────
def banner(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

def save_fig(filename, assets="report_assets"):
    path = os.path.join(assets, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"   ✅ Saved → {path}")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 0 — Imports & Environment")
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re, string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score,
                             ConfusionMatrixDisplay)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (DistilBertTokenizerFast,
                          DistilBertForSequenceClassification,
                          get_linear_schedule_with_warmup)
from torch.optim import AdamW
from tqdm import tqdm
from collections import Counter
import csv as _csv

tf.get_logger().setLevel("ERROR")

print(f"Python:         {sys.version.split()[0]}")
print(f"NumPy:          {np.__version__}")
print(f"Pandas:         {pd.__version__}")
print(f"Matplotlib:     {matplotlib.__version__}")
print(f"Scikit-learn:   {__import__('sklearn').__version__}")
print(f"NLTK:           {nltk.__version__}")
print(f"TensorFlow:     {tf.__version__}")
print(f"PyTorch:        {torch.__version__}")
print(f"Transformers:   {__import__('transformers').__version__}")

# GPU check
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
    print("\n" + smi.stdout)
except Exception:
    print("nvidia-smi unavailable")

CUDA_AVAILABLE = torch.cuda.is_available()
print(f"torch.cuda.is_available(): {CUDA_AVAILABLE}")
if CUDA_AVAILABLE:
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM_GB  = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    print(f"GPU: {GPU_NAME}  |  VRAM: {VRAM_GB} GB")
    DEVICE = torch.device("cuda")
    print("✅ GPU READY — DistilBERT will train on GPU.")
else:
    raise RuntimeError("❌ CUDA unavailable — stopping as instructed.")

# ─── constants ───────────────────────────────────────────────────────────────
RANDOM_STATE    = 42
VOCAB_SIZE      = 20_000
MAX_SEQ_LEN     = 200
EMBED_DIM       = 100
LSTM_UNITS      = 64
MAX_EPOCHS      = 5
BATCH_SIZE_RNN  = 64
BERT_MAX_LEN    = 256
BERT_BATCH_SIZE = 16
BERT_EPOCHS     = 2
BERT_SUBSAMPLE  = 20_000
DATA_DIR        = "kaggle_dataset"
FAKE_CSV        = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV        = os.path.join(DATA_DIR, "True.csv")
ASSETS_DIR      = "report_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    try:
        nltk.download("stopwords", quiet=True)
    except Exception:
        pass
    STOP_WORDS = set(stopwords.words("english"))
print(f"✅ NLTK stopwords: {len(STOP_WORDS)} words")
print("PHASE 0 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 1 — Load, Label, Merge, Sanity Checks")
# ─────────────────────────────────────────────────────────────────────────────
print("Loading CSVs...")
df_real = pd.read_csv(TRUE_CSV)
df_fake = pd.read_csv(FAKE_CSV)
print(f"Real CSV shape : {df_real.shape}")
print(f"Fake CSV shape : {df_fake.shape}")
print(f"Real columns   : {list(df_real.columns)}")
print(f"Fake columns   : {list(df_fake.columns)}")

df_real["label"] = 0
df_fake["label"] = 1

df = pd.concat([df_real, df_fake], axis=0, ignore_index=True)
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"\nCombined shape (before column drop): {df.shape}")

# Keep only allowed columns — no leakage
KEEP_COLS = ["title", "text", "label"]
df = df[KEEP_COLS].copy()

# Sanity checks
print("\n── Sanity checks ──")
counts = df["label"].value_counts()
print(f"Real news (0) : {counts[0]}")
print(f"Fake news (1) : {counts[1]}")
print(f"Total rows    : {len(df)}")
print(f"Missing values:\n{df.isnull().sum()}")

# Remove duplicates
before = len(df)
df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
print(f"\nDuplicates removed: {before - len(df)}")

# Fill / drop empties
df["title"] = df["title"].fillna("")
df["text"]  = df["text"].fillna("")
df = df[df["text"].str.strip() != ""].reset_index(drop=True)

print(f"\n✅ Final shape after Phase 1: {df.shape}")
print(df["label"].value_counts())
print("PHASE 1 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 2 — EDA Charts")
# ─────────────────────────────────────────────────────────────────────────────

# combined column for EDA word counts
df["combined"]   = df["title"] + " " + df["text"]
df["word_count"] = df["combined"].apply(lambda x: len(x.split()))

# Chart 1 — class balance
print("Generating Chart 1 — Class Balance...")
counts_plot = df["label"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Real (0)", "Fake (1)"], counts_plot.values,
              color=["#2196F3", "#F44336"], edgecolor="black", width=0.5)
for bar, count in zip(bars, counts_plot.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
            f"{count:,}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Chart 1 — Class Balance: Real vs Fake News",
             fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Articles", fontsize=12)
ax.set_ylim(0, max(counts_plot.values) * 1.15)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
save_fig("1_class_balance.png")

# Chart 2 — article length histogram
print("Generating Chart 2 — Article Length Histogram...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (lbl, name, color) in zip(axes,
        [(0, "Real", "#2196F3"), (1, "Fake", "#F44336")]):
    subset = df[df["label"] == lbl]["word_count"]
    ax.hist(subset, bins=50, color=color, alpha=0.8, edgecolor="black")
    ax.axvline(subset.median(), color="black", linestyle="--", linewidth=1.5,
               label=f"Median: {subset.median():.0f} words")
    ax.axvline(MAX_SEQ_LEN, color="orange", linestyle=":", linewidth=2,
               label=f"MAX_SEQ_LEN={MAX_SEQ_LEN}")
    ax.set_title(f"{name} News — Word Count Distribution",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Words per article (title + text)")
    ax.set_ylabel("Number of articles")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.suptitle("Chart 2 — Article Length Histogram",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
save_fig("2_article_length_histogram.png")
print(df["word_count"].describe().round(1))

# helper: top words
def top_words(texts, n=20):
    all_words = []
    for text in texts:
        for w in str(text).lower().split():
            wc = re.sub(r"[^a-z]", "", w)
            if len(wc) > 2 and wc not in STOP_WORDS:
                all_words.append(wc)
    return Counter(all_words).most_common(n)

# Chart 3 & 4 — top-20 words
print("Generating Charts 3 & 4 — Top-20 Words...")
real_texts = df[df["label"] == 0]["combined"].tolist()
fake_texts = df[df["label"] == 1]["combined"].tolist()
real_top   = top_words(real_texts, 20)
fake_top   = top_words(fake_texts, 20)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, top, title, color in [
    (axes[0], real_top, "Chart 3 — Top 20 Words: Real News", "#2196F3"),
    (axes[1], fake_top, "Chart 4 — Top 20 Words: Fake News", "#F44336")
]:
    words, freqs = zip(*top)
    ax.barh(range(len(words)), freqs, color=color, alpha=0.85, edgecolor="black")
    ax.set_yticks(range(len(words))); ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency"); ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.4)
plt.tight_layout()
save_fig("3_top20_words_real_vs_fake.png")
print("Top-10 Real:", [w for w, _ in real_top[:10]])
print("Top-10 Fake:", [w for w, _ in fake_top[:10]])

# Chart 5 — word clouds
print("Generating Chart 5 — Word Clouds...")
real_corpus = " ".join(real_texts)
fake_corpus = " ".join(fake_texts)
wc_real = WordCloud(width=800, height=400, background_color="white",
                    max_words=200, stopwords=STOP_WORDS,
                    colormap="Blues").generate(real_corpus)
wc_fake = WordCloud(width=800, height=400, background_color="white",
                    max_words=200, stopwords=STOP_WORDS,
                    colormap="Reds").generate(fake_corpus)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
ax1.imshow(wc_real, interpolation="bilinear"); ax1.axis("off")
ax1.set_title("Real News Word Cloud", fontsize=14, fontweight="bold", color="#2196F3")
ax2.imshow(wc_fake, interpolation="bilinear"); ax2.axis("off")
ax2.set_title("Fake News Word Cloud", fontsize=14, fontweight="bold", color="#F44336")
plt.suptitle("Chart 5 — Word Clouds: Real vs Fake News",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
save_fig("4_wordclouds_real_vs_fake.png")
print("PHASE 2 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 3 — Text Preprocessing")
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    words = [w for w in text.split() if w not in STOP_WORDS]
    return re.sub(r"\s+", " ", " ".join(words)).strip()

example = "BREAKING: Govt hides truth!! http://fakesite.com — $1,000,000 spent by the Democrats..."
print("Before:", example)
print("After: ", clean_text(example))

print("\nCleaning all text... (may take 60s)")
t0 = time.time()
df["clean_title"]    = df["title"].apply(clean_text)
df["clean_text"]     = df["text"].apply(clean_text)
df["clean_combined"] = df["clean_title"] + " " + df["clean_text"]
print(f"Done in {time.time()-t0:.1f}s")

before = len(df)
df = df[df["clean_combined"].str.strip() != ""].reset_index(drop=True)
print(f"Rows after empty-check: {len(df)}  (removed {before-len(df)})")
print(df["label"].value_counts())
print("\nSample cleaned text:\n", df["clean_combined"].iloc[0][:200])
print("PHASE 3 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 4 — Split + Model 1: TF-IDF + Logistic Regression")
# ─────────────────────────────────────────────────────────────────────────────
X = np.array(df["clean_combined"].tolist(), dtype=object)
y = np.array(df["label"].tolist(), dtype=int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp)

print(f"Training set  : {len(X_train):>6} rows ({len(X_train)/len(X)*100:.1f}%)")
print(f"Validation set: {len(X_val):>6} rows ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test set      : {len(X_test):>6} rows ({len(X_test)/len(X)*100:.1f}%)")
print(f"Test class distribution: {dict(zip(*np.unique(y_test, return_counts=True)))}")

results = {}  # stores all model metrics

# TF-IDF
print("\nFitting TF-IDF vectorizer...")
t0 = time.time()
tfidf = TfidfVectorizer(max_features=VOCAB_SIZE, ngram_range=(1, 2), sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf   = tfidf.transform(X_val)
X_test_tfidf  = tfidf.transform(X_test)
print(f"TF-IDF matrix (train): {X_train_tfidf.shape}  [{time.time()-t0:.1f}s]")

# Logistic Regression
print("Training Logistic Regression...")
t0 = time.time()
lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE,
                               solver="lbfgs", n_jobs=-1)
lr_model.fit(X_train_tfidf, y_train)
lr_train_time = time.time() - t0
print(f"LR trained in {lr_train_time:.1f}s")

y_pred_lr  = lr_model.predict(X_test_tfidf)
y_proba_lr = lr_model.predict_proba(X_test_tfidf)[:, 1]
results["LR"] = {
    "Model"         : "TF-IDF + Logistic Regression",
    "Accuracy"      : accuracy_score(y_test, y_pred_lr),
    "Precision"     : precision_score(y_test, y_pred_lr),
    "Recall"        : recall_score(y_test, y_pred_lr),
    "F1"            : f1_score(y_test, y_pred_lr),
    "ROC-AUC"       : roc_auc_score(y_test, y_proba_lr),
    "Training Time" : lr_train_time
}
print("\n── Model 1 Results ──")
for k, v in results["LR"].items():
    print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")

# Confusion matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm_lr, display_labels=["Real (0)", "Fake (1)"]).plot(
    ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Model 1 — TF-IDF + Logistic Regression\nConfusion Matrix",
             fontweight="bold")
plt.tight_layout(); save_fig("5_confusion_matrix_lr.png")
print("PHASE 4 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 5 — Model 2: LSTM")
# ─────────────────────────────────────────────────────────────────────────────
print("Building tokenizer from training data...")
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
print(f"Vocabulary size (actual): {len(tokenizer.word_index)}")

def texts_to_padded(texts):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")

X_train_seq = texts_to_padded(X_train)
X_val_seq   = texts_to_padded(X_val)
X_test_seq  = texts_to_padded(X_test)
print(f"Padded train shape: {X_train_seq.shape}")

tf.random.set_seed(RANDOM_STATE)
lstm_model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_SEQ_LEN),
    LSTM(units=LSTM_UNITS, return_sequences=False),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
], name="LSTM_Model")
lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
lstm_model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
print("\nTraining LSTM...")
t0 = time.time()
lstm_history = lstm_model.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=MAX_EPOCHS, batch_size=BATCH_SIZE_RNN,
    callbacks=[early_stop], verbose=1)
lstm_train_time = time.time() - t0
print(f"LSTM trained in {lstm_train_time:.1f}s")

# Training curves
def plot_training_curves(history, model_name, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ep = range(1, len(history.history["loss"]) + 1)
    ax1.plot(ep, history.history["loss"],     "b-o", label="Train Loss")
    ax1.plot(ep, history.history["val_loss"], "r-o", label="Val Loss")
    ax1.set_title(f"{model_name} — Loss", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.4)
    ax2.plot(ep, history.history["accuracy"],     "b-o", label="Train Acc")
    ax2.plot(ep, history.history["val_accuracy"], "r-o", label="Val Acc")
    ax2.set_title(f"{model_name} — Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(alpha=0.4)
    plt.tight_layout(); save_fig(filename)

plot_training_curves(lstm_history, "LSTM", "6_training_curves_lstm.png")

y_proba_lstm = lstm_model.predict(X_test_seq, verbose=0).flatten()
y_pred_lstm  = (y_proba_lstm >= 0.5).astype(int)
results["LSTM"] = {
    "Model"         : "LSTM",
    "Accuracy"      : accuracy_score(y_test, y_pred_lstm),
    "Precision"     : precision_score(y_test, y_pred_lstm),
    "Recall"        : recall_score(y_test, y_pred_lstm),
    "F1"            : f1_score(y_test, y_pred_lstm),
    "ROC-AUC"       : roc_auc_score(y_test, y_proba_lstm),
    "Training Time" : lstm_train_time
}
print("\n── Model 2 Results ──")
for k, v in results["LSTM"].items():
    print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")

cm_lstm = confusion_matrix(y_test, y_pred_lstm)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm_lstm, display_labels=["Real (0)", "Fake (1)"]).plot(
    ax=ax, colorbar=False, cmap="Purples")
ax.set_title("Model 2 — LSTM\nConfusion Matrix", fontweight="bold")
plt.tight_layout(); save_fig("7_confusion_matrix_lstm.png")
print("PHASE 5 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 6 — Model 3: BiLSTM")
# ─────────────────────────────────────────────────────────────────────────────
tf.random.set_seed(RANDOM_STATE)
bilstm_model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_SEQ_LEN),
    Bidirectional(LSTM(units=LSTM_UNITS, return_sequences=False)),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
], name="BiLSTM_Model")
bilstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
bilstm_model.summary()

early_stop2 = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
print("\nTraining BiLSTM...")
t0 = time.time()
bilstm_history = bilstm_model.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=MAX_EPOCHS, batch_size=BATCH_SIZE_RNN,
    callbacks=[early_stop2], verbose=1)
bilstm_train_time = time.time() - t0
print(f"BiLSTM trained in {bilstm_train_time:.1f}s")

plot_training_curves(bilstm_history, "BiLSTM", "8_training_curves_bilstm.png")

y_proba_bilstm = bilstm_model.predict(X_test_seq, verbose=0).flatten()
y_pred_bilstm  = (y_proba_bilstm >= 0.5).astype(int)
results["BiLSTM"] = {
    "Model"         : "BiLSTM",
    "Accuracy"      : accuracy_score(y_test, y_pred_bilstm),
    "Precision"     : precision_score(y_test, y_pred_bilstm),
    "Recall"        : recall_score(y_test, y_pred_bilstm),
    "F1"            : f1_score(y_test, y_pred_bilstm),
    "ROC-AUC"       : roc_auc_score(y_test, y_proba_bilstm),
    "Training Time" : bilstm_train_time
}
print("\n── Model 3 Results ──")
for k, v in results["BiLSTM"].items():
    print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")

cm_bilstm = confusion_matrix(y_test, y_pred_bilstm)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm_bilstm, display_labels=["Real (0)", "Fake (1)"]).plot(
    ax=ax, colorbar=False, cmap="Greens")
ax.set_title("Model 3 — BiLSTM\nConfusion Matrix", fontweight="bold")
plt.tight_layout(); save_fig("9_confusion_matrix_bilstm.png")
print("PHASE 6 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 7 — Model 4: DistilBERT (GPU)")
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n📌 SUBSAMPLING NOTICE:")
print(f"   DistilBERT trains on {BERT_SUBSAMPLE:,} rows (not the full {len(X_train):,})")
print(f"   Reason: RTX 3050 4 GB VRAM limit at batch={BERT_BATCH_SIZE}, max_len={BERT_MAX_LEN}")

bert_X_train, _, bert_y_train, _ = train_test_split(
    X_train, y_train,
    train_size=BERT_SUBSAMPLE,
    random_state=RANDOM_STATE,
    stratify=y_train)
print(f"DistilBERT train subset: {len(bert_X_train):,} rows")
print(f"Class dist: {dict(zip(*np.unique(bert_y_train, return_counts=True)))}")

print("\nLoading DistilBERT tokenizer...")
bert_tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
print("Tokenizer loaded.")

class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts; self.labels = labels
        self.tokenizer = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], max_length=self.max_len,
                             padding="max_length", truncation=True,
                             return_tensors="pt")
        return {"input_ids"     : enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "label"         : torch.tensor(self.labels[idx], dtype=torch.long)}

bert_train_ds = NewsDataset(bert_X_train.tolist(), bert_y_train.tolist(),
                             bert_tokenizer, BERT_MAX_LEN)
bert_val_ds   = NewsDataset(X_val.tolist(), y_val.tolist(),
                             bert_tokenizer, BERT_MAX_LEN)
bert_test_ds  = NewsDataset(X_test.tolist(), y_test.tolist(),
                             bert_tokenizer, BERT_MAX_LEN)

bert_train_loader = DataLoader(bert_train_ds, batch_size=BERT_BATCH_SIZE,
                               shuffle=True,  num_workers=0)
bert_val_loader   = DataLoader(bert_val_ds,   batch_size=BERT_BATCH_SIZE,
                               shuffle=False, num_workers=0)
bert_test_loader  = DataLoader(bert_test_ds,  batch_size=BERT_BATCH_SIZE,
                               shuffle=False, num_workers=0)

print("Loading DistilBERT model weights...")
bert_model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2)
bert_model = bert_model.to(DEVICE)
total_params = sum(p.numel() for p in bert_model.parameters())
print(f"Parameters: {total_params:,} (~{total_params/1e6:.0f}M)")
print(f"Device: {next(bert_model.parameters()).device}")

optimizer     = AdamW(bert_model.parameters(), lr=2e-5, weight_decay=0.01)
total_steps   = len(bert_train_loader) * BERT_EPOCHS
warmup_steps  = int(0.1 * total_steps)
scheduler     = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
print(f"Total steps: {total_steps}  |  Warmup: {warmup_steps}")

bert_train_losses = []
bert_val_accs     = []
t0 = time.time()

for epoch in range(BERT_EPOCHS):
    # ── Train ──
    bert_model.train()
    total_loss = 0
    for batch in tqdm(bert_train_loader,
                      desc=f"Epoch {epoch+1}/{BERT_EPOCHS} [Train]",
                      leave=True):
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)
        optimizer.zero_grad()
        out  = bert_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        loss = out.loss
        total_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bert_model.parameters(), 1.0)
        optimizer.step(); scheduler.step()
    avg_loss = total_loss / len(bert_train_loader)
    bert_train_losses.append(avg_loss)

    # ── Validate ──
    bert_model.eval()
    correct = 0; total = 0
    with torch.no_grad():
        for batch in tqdm(bert_val_loader,
                          desc=f"Epoch {epoch+1}/{BERT_EPOCHS} [Val]  ",
                          leave=True):
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            labels    = batch["label"].to(DEVICE)
            out       = bert_model(input_ids=input_ids, attention_mask=attn_mask)
            preds     = torch.argmax(out.logits, dim=1)
            correct  += (preds == labels).sum().item()
            total    += labels.size(0)
    val_acc = correct / total
    bert_val_accs.append(val_acc)
    print(f"\n  ➡ Epoch {epoch+1} — Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

bert_train_time = time.time() - t0
print(f"\n✅ DistilBERT training done in {bert_train_time:.1f}s ({bert_train_time/60:.1f} min)")

# DistilBERT training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ep = range(1, BERT_EPOCHS + 1)
ax1.plot(ep, bert_train_losses, "b-o", label="Train Loss")
ax1.set_title("DistilBERT — Training Loss", fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(alpha=0.4)
ax2.plot(ep, bert_val_accs, "r-o", label="Val Accuracy")
ax2.set_title("DistilBERT — Val Accuracy", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.grid(alpha=0.4)
plt.suptitle("Model 4 — DistilBERT Training Curves", fontsize=13, fontweight="bold")
plt.tight_layout(); save_fig("10_training_curves_distilbert.png")

# Evaluate on test set
bert_model.eval()
all_preds=[]; all_probas=[]; all_labels=[]
with torch.no_grad():
    for batch in tqdm(bert_test_loader, desc="Testing DistilBERT"):
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"]
        out       = bert_model(input_ids=input_ids, attention_mask=attn_mask)
        logits    = out.logits.cpu()
        probas    = torch.softmax(logits, dim=1)[:, 1]
        preds     = torch.argmax(logits, dim=1)
        all_preds.extend(preds.numpy())
        all_probas.extend(probas.numpy())
        all_labels.extend(labels.numpy())

y_pred_bert  = np.array(all_preds)
y_proba_bert = np.array(all_probas)
y_true_bert  = np.array(all_labels)

results["DistilBERT"] = {
    "Model"         : f"DistilBERT (subsample {BERT_SUBSAMPLE//1000}k rows, GPU)",
    "Accuracy"      : accuracy_score(y_true_bert, y_pred_bert),
    "Precision"     : precision_score(y_true_bert, y_pred_bert),
    "Recall"        : recall_score(y_true_bert, y_pred_bert),
    "F1"            : f1_score(y_true_bert, y_pred_bert),
    "ROC-AUC"       : roc_auc_score(y_true_bert, y_proba_bert),
    "Training Time" : bert_train_time
}
print("\n── Model 4 Results ──")
for k, v in results["DistilBERT"].items():
    print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")

cm_bert = confusion_matrix(y_true_bert, y_pred_bert)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm_bert, display_labels=["Real (0)", "Fake (1)"]).plot(
    ax=ax, colorbar=False, cmap="Oranges")
ax.set_title("Model 4 — DistilBERT\nConfusion Matrix", fontweight="bold")
plt.tight_layout(); save_fig("11_confusion_matrix_distilbert.png")
print("PHASE 7 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 8 — Final Comparison Table + Bar Chart")
# ─────────────────────────────────────────────────────────────────────────────
comparison_df = pd.DataFrame(list(results.values()))
num_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Training Time"]
comparison_df[num_cols] = comparison_df[num_cols].round(4)

print("\n" + "=" * 90)
print("  FINAL MODEL COMPARISON TABLE")
print("=" * 90)
print(comparison_df.to_string(index=False))
print("=" * 90)
print(f"\n⚠️  SUBSAMPLING NOTE: DistilBERT trained on {BERT_SUBSAMPLE:,} rows; "
      f"Models 1-3 on {len(X_train):,} rows.")

comparison_df.to_csv("comparison.csv", index=False)
print(f"\n✅ comparison.csv saved → {os.path.abspath('comparison.csv')}")

# Final bar chart
model_names = ["LR", "LSTM", "BiLSTM", "DistilBERT*"]
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
bar_colors  = ["#2196F3", "#9C27B0", "#4CAF50", "#FF9800"]
x     = np.arange(len(metric_cols))
width = 0.18

fig, ax = plt.subplots(figsize=(14, 6))
for i, (key, label, color) in enumerate(zip(
        ["LR","LSTM","BiLSTM","DistilBERT"], model_names, bar_colors)):
    vals = [results[key][m] for m in metric_cols]
    bars = ax.bar(x + i*width, vals, width=width, label=label,
                  color=color, alpha=0.88, edgecolor="black")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=45)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metric_cols, fontsize=12)
ax.set_ylim(0.80, 1.02)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Final Model Comparison — All Metrics on Same Test Set\n"
             "* DistilBERT trained on 20k subsample; others on full training set",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=11)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
save_fig("12_final_model_comparison.png")

best_key = max(results, key=lambda k: results[k]["F1"])
print(f"\n🏆 BEST MODEL (by F1): {results[best_key]['Model']}")
print(f"   F1={results[best_key]['F1']:.4f}  ROC-AUC={results[best_key]['ROC-AUC']:.4f}")
print("PHASE 8 COMPLETE ✅")

# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 9 — predict_news() Demo")
# ─────────────────────────────────────────────────────────────────────────────
def predict_news(text):
    cleaned = clean_text(text)
    if best_key == "LR":
        vec  = tfidf.transform([cleaned])
        prob = lr_model.predict_proba(vec)[0][1]
    elif best_key == "LSTM":
        seq  = texts_to_padded([cleaned])
        prob = float(lstm_model.predict(seq, verbose=0)[0][0])
    elif best_key == "BiLSTM":
        seq  = texts_to_padded([cleaned])
        prob = float(bilstm_model.predict(seq, verbose=0)[0][0])
    else:
        bert_model.eval()
        enc = bert_tokenizer(cleaned, max_length=BERT_MAX_LEN,
                             padding="max_length", truncation=True,
                             return_tensors="pt")
        with torch.no_grad():
            logits = bert_model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE)
            ).logits
        prob = float(torch.softmax(logits, dim=1)[0][1].cpu())

    label      = "FAKE" if prob >= 0.5 else "REAL"
    confidence = prob * 100 if label == "FAKE" else (1 - prob) * 100
    emoji      = "🚨" if label == "FAKE" else "✅"
    print(f"{emoji}  {label} ({confidence:.1f}% confidence)")
    print(f"   [Model: {results[best_key]['Model']}  |  raw P(fake)={prob:.4f}]")
    return label, confidence

print("\n── Test 1 (expected: REAL) ──")
predict_news("The Federal Reserve raised interest rates by 25 basis points on "
             "Wednesday as policymakers continue efforts to curb inflation.")

print("\n── Test 2 (expected: FAKE) ──")
predict_news("BREAKING!! Deep state EXPOSED rigging the election!! Government "
             "insiders reveal the SHOCKING truth mainstream media won't tell you! Share before they DELETE!")

print("\n── Test 3 (expected: REAL) ──")
predict_news("NASA scientists announced the discovery of water ice near the lunar "
             "south pole, a finding that could support future human missions to the Moon.")

# ─── Final summary ────────────────────────────────────────────────────────────
banner("ALL PHASES COMPLETE — REPORT ASSETS SUMMARY")
print("\n🏆 The 4 best screenshots for your written report:")
print("  1. report_assets/1_class_balance.png")
print("  2. report_assets/4_wordclouds_real_vs_fake.png")
print("  3. report_assets/12_final_model_comparison.png")
print(f"  4. report_assets/11_confusion_matrix_distilbert.png")
print(f"\n📌 DistilBERT subsampling: {BERT_SUBSAMPLE:,} / {len(X_train):,} training rows")
print(f"   Mention this in your viva when comparing DistilBERT to other models.\n")

print("All PNGs in report_assets/:")
for f in sorted(os.listdir(ASSETS_DIR)):
    if f.endswith(".png"):
        print(f"   {f}")

print("\ncomparison.csv:")
print(comparison_df.to_string(index=False))
print("\n✅ PIPELINE COMPLETE")
