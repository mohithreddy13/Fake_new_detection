import os, sys, time, warnings, subprocess
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving PNGs without a display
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
from tqdm.auto import tqdm
from collections import Counter

print("=" * 55)
print("  ENVIRONMENT VERIFICATION")
print("=" * 55)
print(f"Python:         {sys.version.split()[0]}")
print(f"NumPy:          {np.__version__}")
print(f"Pandas:         {pd.__version__}")
print(f"Matplotlib:     {matplotlib.__version__}")
print(f"Scikit-learn:   {__import__('sklearn').__version__}")
print(f"NLTK:           {nltk.__version__}")
print(f"TensorFlow:     {tf.__version__}")
print(f"PyTorch:        {torch.__version__}")
print(f"Transformers:   {__import__('transformers').__version__}")
print("=" * 55)

print("\n" + "=" * 55)
print("  GPU / CUDA STATUS")
print("=" * 55)
try:
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    print(smi.stdout)
except FileNotFoundError:
    print("nvidia-smi not found")

CUDA_AVAILABLE = torch.cuda.is_available()
print(f"torch.cuda.is_available(): {CUDA_AVAILABLE}")
if CUDA_AVAILABLE:
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM_GB  = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    print(f"GPU Name:                  {GPU_NAME}")
    print(f"VRAM:                      {VRAM_GB} GB")
    DEVICE = torch.device('cuda')
    print("\n✅ GPU is READY — DistilBERT will train on GPU.")
else:
    raise RuntimeError("CUDA unavailable. STOP.")
print("=" * 55)

# Global constants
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
DATA_DIR        = r'kaggle_dataset'
FAKE_CSV        = os.path.join(DATA_DIR, 'Fake.csv')
TRUE_CSV        = os.path.join(DATA_DIR, 'True.csv')
ASSETS_DIR      = 'report_assets'
os.makedirs(ASSETS_DIR, exist_ok=True)

nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
print(f"\n✅ Constants set. Assets → {os.path.abspath(ASSETS_DIR)}")
print(f"✅ NLTK stopwords loaded — {len(STOP_WORDS)} words.")
print("\nPHASE 0 COMPLETE ✅")
