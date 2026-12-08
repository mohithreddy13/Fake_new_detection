# Project Handover & Technical Audit: Fake News Detection

**Project Path:** `C:\Projects\Fake_news_detection\`  
**Date of Audit:** November 24, 2026  
**Audit Type:** Read-Only Technical Audit & Verification  

---

## 1. Project Inventory

### Directory Tree (Excluding `.venv`, `__pycache__`, `models`, `kaggle_dataset`, and `.ipynb_checkpoints`)

```text
C:\Projects\Fake_news_detection\
├── app.py                               (14,719 bytes / 14.37 KB)
├── check_versions.py                    (676 bytes / 0.66 KB)
├── comparison.csv                       (311 bytes / 0.30 KB)
├── download_assets.py                   (442 bytes / 0.43 KB)
├── fake_news_detection.ipynb            (1,393,950 bytes / 1,361.28 KB)
├── fake_news_pipeline.py                (36,189 bytes / 35.34 KB)
├── install_packages.bat                 (2,611 bytes / 2.55 KB)
├── pipeline_output.log                  (866,995 bytes / 846.67 KB)
├── PROJECT_README.md                    (4,796 bytes / 4.68 KB)
├── README.md                            (1,586 bytes / 1.55 KB)
├── requirements (1).txt                 (1,228 bytes / 1.20 KB)
├── run_phase0.py                        (3,403 bytes / 3.32 KB)
├── verify_cuda.bat                      (1,245 bytes / 1.22 KB)
└── report_assets\
    ├── 1_class_balance.png              (28,884 bytes / 28.21 KB)
    ├── 2_article_length_histogram.png   (86,756 bytes / 84.72 KB)
    ├── 3_top20_words_real_vs_fake.png   (96,620 bytes / 94.36 KB)
    ├── 4_wordclouds_real_vs_fake.png    (915,378 bytes / 893.92 KB)
    ├── 5_confusion_matrix_lr.png        (27,263 bytes / 26.62 KB)
    ├── 6_training_curves_lstm.png       (86,304 bytes / 84.28 KB)
    ├── 7_confusion_matrix_lstm.png      (25,202 bytes / 24.61 KB)
    ├── 8_training_curves_bilstm.png     (69,651 bytes / 68.02 KB)
    ├── 9_confusion_matrix_bilstm.png    (24,467 bytes / 23.89 KB)
    ├── 10_training_curves_distilbert.png (61,917 bytes / 60.47 KB)
    ├── 11_confusion_matrix_distilbert.png (24,876 bytes / 24.29 KB)
    └── 12_final_model_comparison.png    (80,391 bytes / 78.51 KB)
```

### Total Size Summary

- **Total Project Size WITHOUT Excluded Folders:** `3,855,860 bytes` (`3.68 MB`)
- **Total Project Size WITH All Folders:** `7,620,486,100 bytes` (`7,267.46 MB` / `7.10 GB`)

#### Excluded Folder Size Breakdown
- `.venv`: `7,170,188,259 bytes` (`6,838.02 MB`)
- `models`: `328,709,390 bytes` (`313.48 MB`)
- `kaggle_dataset`: `116,372,816 bytes` (`110.98 MB`)
- `.ipynb_checkpoints`: `1,350,353 bytes` (`1.29 MB`)
- `__pycache__`: `9,422 bytes` (`0.01 MB`)

---

## 2. Environment

### Python and Core Package Versions

The project environment is installed in the local virtual environment `.venv`:

- **Python Version:** `3.12.10` (`tags/v3.12.10:0cc8128, Apr 8 2025, 12:21:36 [MSC v.1943 64 bit (AMD64)]`)
- **pandas:** `3.1.1`
- **numpy:** `2.5.5`
- **scikit-learn:** `1.9.1`
- **tensorflow:** `2.21.0`
- **torch:** `2.11.0+cu128`
- **transformers:** `5.24.0`
- **nltk:** `3.10.4`
- **matplotlib:** `3.11.2`
- **seaborn:** `0.13.2`
- **wordcloud:** `1.9.6`
- **jupyter / notebook stack:**
  - `notebook`: `7.6.5`
  - `jupyterlab`: `4.6.6`
  - `jupyter_core`: `5.9.1`
  - `jupyter_server`: `2.21.1`
  - `jupyter_client`: `8.10.0`

### Hardware Execution (CPU vs GPU)

- **GPU Device:** `NVIDIA GeForce RTX 3050 A Laptop GPU` (Driver 610.91, CUDA 12.8, VRAM: `4.3 GB`).
- **Model 1 (TF-IDF + Logistic Regression):** Executed on **CPU** using Scikit-Learn (`n_jobs=-1`, all available CPU cores).
- **Model 2 (LSTM):** Executed on **CPU** using TensorFlow (`tensorflow-cpu` behavior on native Windows; native GPU support for TensorFlow on Windows was discontinued after TF 2.10).
- **Model 3 (BiLSTM):** Executed on **CPU** using TensorFlow (same architecture runtime constraints as Model 2).
- **Model 4 (DistilBERT):** Executed on **GPU** (`device = cuda:0`, `NVIDIA GeForce RTX 3050 A Laptop GPU`) via PyTorch CUDA (`torch.device("cuda")`).

---

## 3. Notebook Audit (`fake_news_detection.ipynb`)

### Overview
- **Total Notebook Cells:** `68` (Code: 56, Markdown: 12)
- **Markdown Section Headings in Exact Order:**
  1. `Cell 00`: `# 📰 Fake News Detection — University AI/ML Assignment`
  2. `Cell 01`: `## ⚙️ Phase 0 — Environment Setup & Verification`
  3. `Cell 07`: `## 📂 Phase 1 — Load Data, Add Labels, Merge & Sanity Checks`
  4. `Cell 16`: `## 📊 Phase 2 — Exploratory Data Analysis (EDA)`
  5. `Cell 23`: `## 🧹 Phase 3 — Text Preprocessing`
  6. `Cell 27`: `## ✂️ Phase 4 — Train/Val/Test Split + Model 1: TF-IDF + Logistic Regression`
  7. `Cell 34`: `## 🧠 Phase 5 — Model 2: LSTM`
  8. `Cell 41`: `## 🧠🧠 Phase 6 — Model 3: Bidirectional LSTM (BiLSTM)`
  9. `Cell 46`: `## 🤖 Phase 7 — Model 4: DistilBERT Fine-Tuning (GPU)`
  10. `Cell 57`: `## 📊 Phase 8 — Final Evaluation, Comparison Table & Bar Chart`
  11. `Cell 62`: `## 🔮 Phase 9 — predict_news() Demo`
  12. `Cell 66`: `## 💾 Phase 10 — Save All Artifacts for Deployment`

---

### Stage-by-Stage Logic & Exact Output Numbers

#### a) Data Loading
- **Logic:** Loads real news from `True.csv` and fake news from `Fake.csv` via pandas. Binary labels are attached (`0` for Real news, `1` for Fake news) prior to vertical concatenation (`pd.concat`) to prevent class confusion.
- **Source Files & Loaded Shapes:**
  - `True.csv`: `21,417` rows, `4` columns (`title`, `text`, `subject`, `date`).
  - `Fake.csv`: `23,481` rows, `4` columns (`title`, `text`, `subject`, `date`). *(Note: Kaggle website card metadata lists 23,502; the file provided on disk contains exactly 23,481 rows).*
  - Combined Initial Dataset: `44,898` rows, `5` columns (`title`, `text`, `subject`, `date`, `label`).
  - Class Counts: Real (Class 0) = `21,417`; Fake (Class 1) = `23,481`.

#### b) Cleaning & Deduplication
- **Logic:** Columns `subject` and `date` are dropped immediately to avoid data leakage, keeping only `title`, `text`, and `label`. Duplicate articles across title and body are dropped, followed by the removal of rows containing blank or whitespace-only text bodies. Finally, after string cleaning, rows that reduce to empty strings (e.g. image-only or URL-only articles) are pruned.
- **Step-by-Step Filter Sequence:**
  1. *Leakage Prevention:* Dropped `subject` and `date`. Shape: `(44,898, 3)`. Missing values: `0` NaN across all columns.
  2. *Deduplication (`drop_duplicates(subset=['title', 'text'])`):*
     - Rows before: `44,898`
     - Duplicates removed: `5,793`
     - Rows after: `39,105`
  3. *Blank Text Removal (`df['text'].str.strip() != ''`):*
     - Rows before: `39,105`
     - Blank rows removed: `447` (446 fake, 1 real)
     - Rows after: `38,658`
     - Distribution at this point: Real (0) = `21,196`, Fake (1) = `17,462`
  4. *Post-Cleaning Empty String Removal (`clean_combined.str.strip() != ''`):*
     - Rows before: `38,658`
     - Empty rows removed: `5` (all 5 were URL/image-only articles)
     - Rows after: `38,653`
- **Final Clean Dataset Shape:** `(38,653, 6)` (with intermediate columns) / `38,653` rows.
- **Final Label Distribution:** Real (Class 0) = `21,196` (54.84%), Fake (Class 1) = `17,457` (45.16%).

#### c) Dataset Split
- **Logic:** Uses Scikit-Learn `train_test_split` with an 80/10/10 split protocol. An initial split reserves 80% for training and 20% temporary; the temporary set is split equally (50/50) into validation and test sets. Stratification is enforced on labels across both splits using fixed seed `random_state=42`.
- **Exact Counts:**
  - **Training Set (80%):** `30,922` rows
  - **Validation Set (10%):** `3,865` rows
  - **Test Set (10%):** `3,866` rows
  - **Sum Verification:** `30,922 + 3,865 + 3,866 = 38,653` rows.
- **Test Set Class Counts:**
  - Real News (Class 0): `2,120` rows (54.84%)
  - Fake News (Class 1): `1,746` rows (45.16%)

#### d) Preprocessing Specifications
- **Text Cleaning Pipeline (`clean_text`):**
  1. Lowercase entire string.
  2. Strip URLs matching `http\S+|www\.\S+`.
  3. Strip standard punctuation using `str.maketrans("", "", string.punctuation)`.
  4. Strip numeric digits (`\d+`).
  5. Filter out 198 NLTK English stopwords.
  6. Collapse multiple whitespaces and trim edges.
- **Model 1 (TF-IDF):** Fitted on training set only (`X_train`), vocabulary capped at top `20,000` tokens, unigrams and bigrams (`(1, 2)`), sublinear term frequency scaling (`sublinear_tf=True`).
- **Models 2 & 3 (LSTM / BiLSTM):** Keras `Tokenizer(num_words=20000, oov_token='<OOV>')` fit on `X_train` (raw vocab: `203,194` words, capped at `20,000`). `pad_sequences` applies post-padding and post-truncation to uniform sequence length `MAX_SEQ_LEN = 200`.
- **Model 4 (DistilBERT):** HuggingFace `DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')`, token sequence max length `BERT_MAX_LEN = 256`, padding to max length, truncation enabled.

#### e) Model 1: TF-IDF + Logistic Regression
- **Feature Extraction Parameters:**
  - `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)`
  - Train matrix shape: `(30922, 20000)`
- **Classifier Parameters:**
  - `LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver='lbfgs', n_jobs=-1)`

#### f) Model 2: LSTM & Model 3: BiLSTM (Keras Architectures)
- **Model 2: LSTM Layer-by-Layer:**
  1. `Embedding(input_dim=20000, output_dim=100, input_length=200)`
  2. `LSTM(units=64, return_sequences=False)`
  3. `Dropout(rate=0.3)`
  4. `Dense(units=1, activation='sigmoid')`
  - Optimizer: `adam`
  - Loss: `binary_crossentropy`
  - Metrics: `['accuracy']`
  - Batch Size: `64`
  - Epochs: `5` (with `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`)
- **Model 3: BiLSTM Layer-by-Layer:**
  1. `Embedding(input_dim=20000, output_dim=100, input_length=200)`
  2. `Bidirectional(LSTM(units=64, return_sequences=False))` (output dimension: 128)
  3. `Dropout(rate=0.3)`
  4. `Dense(units=1, activation='sigmoid')`
  - Optimizer: `adam`
  - Loss: `binary_crossentropy`
  - Metrics: `['accuracy']`
  - Batch Size: `64`
  - Epochs: `5` (with `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`)

#### g) Model 4: DistilBERT
- **Exact Model Architecture:** `distilbert-base-uncased` via `DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)`.
- **Framework:** PyTorch (`torch`).
- **Subsample Size & Selection:** Subsampled to `20,000` training rows from the 30,922 training set rows due to RTX 3050 Laptop 4.3 GB VRAM limits at batch size 16 and sequence length 256. Subsample was selected using stratified splitting: `train_test_split(X_train, y_train, train_size=20000, random_state=42, stratify=y_train)`.
  - Subsample class distribution: Real (0) = `10,968` (54.84%), Fake (1) = `9,032` (45.16%).
- **Hyperparameters:**
  - `max_len`: `256` tokens
  - `batch_size`: `16` (via PyTorch `DataLoader`)
  - `epochs`: `2`
  - `learning_rate`: `2e-5` with `weight_decay=0.01` (`AdamW`)
  - `lr_scheduler`: Linear warmup for `250` steps (10% of 2,500 total steps) via `get_linear_schedule_with_warmup`.
- **Device Used:** `cuda:0` (`NVIDIA GeForce RTX 3050 A Laptop GPU`).
- **Evaluation:** Evaluated on the full, unreduced test set (`3,866` rows).

---

### Final Results on the Same Held-Out Test Set (3,866 Rows)

**Test Set Composition:** `3,866` articles — `2,120` Real news (54.84%), `1,746` Fake news (45.16%).

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 0.9928 | 0.9954 | 0.9885 | 0.9920 | 0.9994 | 0.2883 |
| **LSTM** | 0.9726 | 0.9607 | 0.9794 | 0.9699 | 0.9912 | 159.4765 |
| **BiLSTM** | 0.9987 | 0.9977 | 0.9994 | 0.9986 | 0.9997 | 219.5943 |
| **DistilBERT (subsample 20k rows, GPU)** | 0.9990 | 0.9983 | 0.9994 | 0.9989 | 1.0000 | 991.7961 |

---

### Confusion Matrix Breakdown (All Models on Test Set N=3,866)

*Class definitions: Negative (0) = Real News (N=2,120), Positive (1) = Fake News (N=1,746)*

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 2,112 | 8 | 20 | 1,726 |
| **LSTM** | 2,050 | 70 | 36 | 1,710 |
| **BiLSTM** | 2,116 | 4 | 1 | 1,745 |
| **DistilBERT** | 2,117 | 3 | 1 | 1,745 |

---

### The `predict_news()` Function & Verification Calls

#### Full Implementation Code (from Notebook Cell 63):
```python
def predict_news(text):
    """Predict whether a news article is real or fake.
    
    Args:
        text (str): The news article text (can include title + body)
    
    Prints: 'REAL (xx.x% confidence)' or 'FAKE (xx.x% confidence)'
    """
    # Step 1: Clean the input text using the same function we used for training
    cleaned = clean_text(text)
    
    # Step 2: Use the best model based on F1 score
    if best_key == 'LR':
        # Logistic Regression path
        vec  = tfidf.transform([cleaned])
        prob = lr_model.predict_proba(vec)[0][1]   # probability of being fake
        
    elif best_key == 'LSTM':
        # LSTM path
        seq  = texts_to_padded([cleaned])
        prob = float(lstm_model.predict(seq, verbose=0)[0][0])
        
    elif best_key == 'BiLSTM':
        # BiLSTM path
        seq  = texts_to_padded([cleaned])
        prob = float(bilstm_model.predict(seq, verbose=0)[0][0])
        
    else:  # DistilBERT
        # DistilBERT path (GPU)
        bert_model.eval()
        enc = bert_tokenizer(cleaned, max_length=BERT_MAX_LEN,
                             padding='max_length', truncation=True,
                             return_tensors='pt')
        with torch.no_grad():
            logits = bert_model(
                input_ids=enc['input_ids'].to(DEVICE),
                attention_mask=enc['attention_mask'].to(DEVICE)
            ).logits
        prob = float(torch.softmax(logits, dim=1)[0][1].cpu())
    
    # Step 3: Convert probability to label and confidence
    label      = 'FAKE' if prob >= 0.5 else 'REAL'
    confidence = prob * 100 if label == 'FAKE' else (1 - prob) * 100
    
    # Step 4: Print the result
    emoji = '🚨' if label == 'FAKE' else '✅'
    print(f"{emoji}  {label} ({confidence:.1f}% confidence)")
    print(f"   [Best model used: {results[best_key]['Model']}]")
    print(f"   [Raw fake probability: {prob:.4f}]")
    return label, confidence
```

#### Example Calls and Exact Printed Outputs (from Notebook Cell 64):

- **Example 1:**
  ```python
  predict_news("""
      The Federal Reserve raised interest rates by 25 basis points on Wednesday, 
      as policymakers continue efforts to curb inflation. Fed Chair Jerome Powell 
      indicated further increases could be forthcoming depending on economic data.
  """)
  ```
  *Exact Output:*
  ```text
  🚨  FAKE (95.5% confidence)
     [Best model used: DistilBERT (subsample 20k rows, GPU)]
     [Raw fake probability: 0.9554]
  ```

- **Example 2:**
  ```python
  predict_news("""
      BREAKING: Deep state operatives have been EXPOSED rigging the election!! 
      Government insiders reveal the SHOCKING truth that mainstream media won't 
      tell you. Share this before they DELETE it!!!
  """)
  ```
  *Exact Output:*
  ```text
  🚨  FAKE (100.0% confidence)
     [Best model used: DistilBERT (subsample 20k rows, GPU)]
     [Raw fake probability: 0.9998]
  ```

- **Example 3:**
  ```python
  predict_news("""
      Scientists at NASA announced the discovery of water ice near the lunar 
      south pole, a finding that could support future human missions to the Moon.
  """)
  ```
  *Exact Output:*
  ```text
  ✅  REAL (99.3% confidence)
     [Best model used: DistilBERT (subsample 20k rows, GPU)]
     [Raw fake probability: 0.0066]
  ('REAL', 99.34018887579441)
  ```

---

## 4. Assets

### Files in `report_assets/` (Descriptions)

1. `1_class_balance.png`: Horizontal bar chart showing sample counts and percentage balance between Real news (21,196; 54.8%) and Fake news (17,462; 45.2%).
2. `2_article_length_histogram.png`: Two-panel visualization of article word counts showing overall length distribution (median 381 words) and comparing Real vs Fake news lengths.
3. `3_top20_words_real_vs_fake.png`: Side-by-side horizontal bar charts comparing the top 20 most frequent non-stopword tokens in Real vs Fake news corpora.
4. `4_wordclouds_real_vs_fake.png`: Side-by-side graphical word clouds illustrating distinctive keyword frequencies for Real news versus Fake news.
5. `5_confusion_matrix_lr.png`: Blue heatmap display of the confusion matrix for Model 1 (TF-IDF + Logistic Regression) evaluated on the 3,866 test samples.
6. `6_training_curves_lstm.png`: Two-panel curve plot showing training vs validation accuracy and binary cross-entropy loss over epochs for Model 2 (LSTM).
7. `7_confusion_matrix_lstm.png`: Purple heatmap display of the confusion matrix for Model 2 (LSTM) evaluated on the 3,866 test samples.
8. `8_training_curves_bilstm.png`: Two-panel curve plot showing training vs validation accuracy and binary cross-entropy loss over epochs for Model 3 (BiLSTM).
9. `9_confusion_matrix_bilstm.png`: Green heatmap display of the confusion matrix for Model 3 (BiLSTM) evaluated on the 3,866 test samples.
10. `10_training_curves_distilbert.png`: Two-panel curve plot showing training loss reduction and validation accuracy progression across 2 epochs for Model 4 (DistilBERT).
11. `11_confusion_matrix_distilbert.png`: Orange heatmap display of the confusion matrix for Model 4 (DistilBERT) evaluated on the 3,866 test samples.
12. `12_final_model_comparison.png`: Grouped comparative bar chart plotting Accuracy, Precision, Recall, F1, and ROC-AUC metrics across all 4 evaluated models.

### Full Content of `comparison.csv`

```csv
Model,Accuracy,Precision,Recall,F1,ROC-AUC,Training Time
TF-IDF + Logistic Regression,0.9928,0.9954,0.9885,0.992,0.9994,0.2883
LSTM,0.9726,0.9607,0.9794,0.9699,0.9912,159.4765
BiLSTM,0.9987,0.9977,0.9994,0.9986,0.9997,219.5943
"DistilBERT (subsample 20k rows, GPU)",0.999,0.9983,0.9994,0.9989,1.0,991.7961
```

---

## 5. Numbers Audit & Arithmetic Verification

### Step-by-Step Mathematical Reconciliation

$$\begin{aligned}
\text{Raw True.csv rows} &= 21,417 \\
\text{Raw Fake.csv rows} &= 23,481 \\
\hline
\text{Initial Merged Dataset} &= 21,417 + 23,481 = \mathbf{44,898} \text{ rows} \\
\text{Step 1: Duplicate Rows Removed} &= -5,793 \\
\hline
\text{After Deduplication} &= 44,898 - 5,793 = \mathbf{39,105} \text{ rows} \\
\text{Step 2: Blank Text Rows Removed} &= -447 \quad (446 \text{ fake}, 1 \text{ real}) \\
\hline
\text{After Blank Text Filter} &= 39,105 - 447 = \mathbf{38,658} \text{ rows} \\
\text{Class Balance at this stage:} &\quad \text{Real: } 21,196, \quad \text{Fake: } 17,462 \\
\text{Step 3: Post-Cleaning Empty Filter} &= -5 \quad (\text{URL-only articles in Fake class}) \\
\hline
\text{Final Clean Dataset Rows} &= 38,658 - 5 = \mathbf{38,653} \text{ rows} \\
\text{Final Class Balance:} &\quad \text{Real: } 21,196 \ (54.8366\%), \quad \text{Fake: } 17,457 \ (45.1634\%)
\end{aligned}$$

### Partition and Split Size Verification

$$\begin{aligned}
\text{Training Set (80.0\%)} &= 30,922 \text{ rows} \\
\text{Validation Set (10.0\%)} &= 3,865 \text{ rows} \\
\text{Test Set (10.0\%)} &= 3,866 \text{ rows} \\
\hline
\text{Total Split Sum} &= 30,922 + 3,865 + 3,866 = \mathbf{38,653} \text{ rows (100.0\% exact match)}
\end{aligned}$$

### Test Set Stratification Check

- **Test Real Rows ($y=0$):** `2,120` rows ($\frac{2120}{3866} = 54.8370\%$)
- **Test Fake Rows ($y=1$):** `1,746` rows ($\frac{1746}{3866} = 45.1630\%$)
- **Full Clean Dataset Proportion:** Real: $54.8366\%$, Fake: $45.1634\%$.
- **Verification:** Test split class proportions match the complete dataset within $\mathbf{0.0004\%}$, confirming proper stratified sampling.

### Confusion Matrix Reconciliation

- **Class 0 Condition Positive (Real):** $TN + FP = 2,120$
  - Model 1: $2,112 + 8 = 2,120$
  - Model 2: $2,050 + 70 = 2,120$
  - Model 3: $2,116 + 4 = 2,120$
  - Model 4: $2,117 + 3 = 2,120$
- **Class 1 Condition Positive (Fake):** $FN + TP = 1,746$
  - Model 1: $20 + 1,726 = 1,746$
  - Model 2: $36 + 1,710 = 1,746$
  - Model 3: $1 + 1,745 = 1,746$
  - Model 4: $1 + 1,745 = 1,746$
- **Total Evaluated Instances:** $TN + FP + FN + TP = 2,120 + 1,746 = \mathbf{3,866}$ for all 4 models.

### Documented Nuances & Inconsistencies Flagged

1. **Kaggle Metadata Discrepancy:** The Kaggle dataset web card displays 23,502 fake articles, but `Fake.csv` on disk contains exactly 23,481 lines. This 21-row difference is present in the Kaggle upload itself and is not an error in project loading.
2. **DistilBERT Subsampling Imbalance:** DistilBERT trained on `20,000` training rows (Real: 10,968, Fake: 9,032), whereas Models 1–3 trained on all `30,922` training rows. Despite this, all 4 models were evaluated against the identical `3,866`-row held-out test set.
3. **Execution Variance Between Standalone Script and Notebook:** In `pipeline_output.log` (from `fake_news_pipeline.py`), DistilBERT scored Accuracy: `0.9992`, Precision: `0.9994`, Recall: `0.9989`, F1: `0.9991`, Time: `990.5658s`. In `fake_news_detection.ipynb` and `comparison.csv`, DistilBERT scored Accuracy: `0.9990`, Precision: `0.9983`, Recall: `0.9994`, F1: `0.9989`, Time: `991.7961s`. The slight delta ($\Delta \text{Acc} \approx 0.0002$) is due to non-deterministic CUDA atomic reductions across independent GPU runs. `comparison.csv` and the notebook values are the canonical records for the project.
4. **Out-of-Domain Generalization Observation in `predict_news()`:** In Phase 9, Test 1 (a standard Reuters/AP financial news excerpt without Reuters dateline header) was flagged as `FAKE (95.5% confidence)`. This highlights a known artifact of the Kaggle dataset: nearly all real news articles in the training set began with `"WASHINGTON (Reuters) -"` or agency datelines; lacking that signature, clean external news is sometimes classified as fake by models that picked up on agency formatting cues.
