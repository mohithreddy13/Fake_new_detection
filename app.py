# Import the os module for handling file and folder paths on the operating system
import os

# Import the re module to work with regular expressions for pattern matching and text cleaning
import re

# Import the string module to access standard punctuation symbols like periods and commas
import string

# Import joblib to load serialized machine learning objects such as the vectorizer and logistic regression
import joblib

# Import numpy for numerical array manipulation and calculations
import numpy as np

# Import the streamlit library to create the interactive web application user interface
import streamlit as st

# Import the Natural Language Toolkit (NLTK) to handle linguistic data such as stopwords
import nltk

# Import the stopwords list from NLTK to remove frequent words that carry little predictive meaning
from nltk.corpus import stopwords

# Import the tensorflow library to load and execute deep learning models (LSTM and BiLSTM)
import tensorflow as tf

# Import pad_sequences from Keras to ensure all input token sequences have identical length
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Import torch to load PyTorch tensor models and perform inference on the DistilBERT neural network
import torch

# Import the DistilBert tokenizer and sequence classification model architecture from HuggingFace
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# Set the Streamlit page title, browser tab icon, and responsive page layout
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Download the NLTK stopwords dataset quietly if it is not already cached locally
try:
    # Attempt to load the standard list of English stopwords from NLTK
    STOP_WORDS = set(stopwords.words("english"))
# Catch any exception if the stopwords corpus has not been downloaded yet
except Exception:
    # Download the stopwords corpus from NLTK without noisy console output
    nltk.download("stopwords", quiet=True)
    # Define the set of English stopwords once downloaded
    STOP_WORDS = set(stopwords.words("english"))

# Define the constant path to the directory where all trained model artifacts are stored
MODELS_DIR = "models"

# Define the constant sequence length used during LSTM and BiLSTM model training
MAX_SEQ_LEN = 200

# Define the constant token sequence length used during DistilBERT fine-tuning
BERT_MAX_LEN = 256

# Determine the available computation device: use GPU (CUDA) if accessible, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Define the text cleaning function that exactly mirrors Phase 3 of the notebook pipeline
def clean_text(text):
    # Convert the entire input text into lowercase characters for uniformity
    text = str(text).lower()
    # Remove all web URLs beginning with http or www from the text
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove all standard punctuation characters using a character translation table
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove all digits and numerical characters from the text
    text = re.sub(r"\d+", "", text)
    # Split the text into individual words and filter out any stopwords
    words = [w for w in text.split() if w not in STOP_WORDS]
    # Reassemble the remaining words into a single string separated by single spaces
    return re.sub(r"\s+", " ", " ".join(words)).strip()


# Cache the TF-IDF vectorizer and Logistic Regression model so they load only once into memory
@st.cache_resource
def load_lr_artifacts():
    # Construct the file path to the saved TF-IDF vectorizer
    tfidf_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
    # Construct the file path to the saved Logistic Regression model
    lr_path = os.path.join(MODELS_DIR, "lr_model.joblib")
    # Load the TF-IDF vectorizer object from disk using joblib
    tfidf = joblib.load(tfidf_path)
    # Load the trained Logistic Regression model object from disk using joblib
    lr_model = joblib.load(lr_path)
    # Return both loaded objects as a tuple
    return tfidf, lr_model


# Cache the Keras Tokenizer so it loads only once into memory across user sessions
@st.cache_resource
def load_keras_tokenizer():
    # Construct the file path to the saved Keras Tokenizer
    tok_path = os.path.join(MODELS_DIR, "keras_tokenizer.joblib")
    # Load the Keras Tokenizer object from disk using joblib
    return joblib.load(tok_path)


# Cache the trained LSTM Keras model so it remains loaded in memory
@st.cache_resource
def load_lstm_model():
    # Construct the file path to the saved LSTM model file
    model_path = os.path.join(MODELS_DIR, "lstm_model.keras")
    # Load the complete Keras sequential LSTM model from disk
    return tf.keras.models.load_model(model_path)


# Cache the trained BiLSTM Keras model so it remains loaded in memory
@st.cache_resource
def load_bilstm_model():
    # Construct the file path to the saved BiLSTM model file
    model_path = os.path.join(MODELS_DIR, "bilstm_model.keras")
    # Load the complete Keras sequential BiLSTM model from disk
    return tf.keras.models.load_model(model_path)


# Cache the DistilBERT tokenizer and PyTorch model state dictionary
@st.cache_resource
def load_distilbert_artifacts():
    # Construct the directory path containing the DistilBERT tokenizer configuration and vocabulary
    tok_dir = os.path.join(MODELS_DIR, "distilbert_tokenizer")
    # Construct the file path to the saved DistilBERT PyTorch weights
    weights_path = os.path.join(MODELS_DIR, "distilbert_state_dict.pt")
    # Initialize the DistilBERT tokenizer from the local saved folder
    bert_tokenizer = DistilBertTokenizerFast.from_pretrained(tok_dir, local_files_only=True)
    # Initialize the DistilBERT sequence classification model architecture with 2 output classes
    bert_model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2, local_files_only=True
    )
    # Load the fine-tuned state dictionary weights onto the specified device (GPU or CPU)
    bert_model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    # Move the model to the target computation device
    bert_model = bert_model.to(DEVICE)
    # Set the model to evaluation mode so dropout layers are deactivated during inference
    bert_model.eval()
    # Return the initialized tokenizer and model
    return bert_tokenizer, bert_model


# Display the main web application header and title
st.title("📰 Fake News Detection System")

# Display a brief introductory description explaining the application purpose to the user
st.markdown("Analyze news articles using machine learning and deep learning models trained on real and fake news data.")

# Create a dropdown selection box for the user to choose which model to run
model_choice = st.selectbox(
    "Select Model for Classification:",
    (
        "TF-IDF + Logistic Regression",
        "LSTM",
        "BiLSTM",
        "DistilBERT",
    ),
)

# Create a multiline text input area for the user to type or paste a news article
user_input = st.text_area(
    "Enter News Article Text (Headline or Full Article):",
    height=180,
    placeholder="Type or paste the news article content here...",
)

# Create a prominent Predict button that triggers preprocessing and model inference
predict_clicked = st.button("🔍 Predict", use_container_width=True)

# Check if the user has clicked the Predict button
if predict_clicked:
    # Check if the user provided empty or blank text
    if not user_input.strip():
        # Display an informational warning prompt if no text was entered
        st.warning("⚠️ Please enter some text before clicking Predict.")
    # Proceed with prediction if valid text is present
    else:
        # Clean the input text using the exact same preprocessing logic from Phase 3
        cleaned_text = clean_text(user_input)

        # Check if text became completely empty after cleaning (e.g. only stopwords or punctuation)
        if not cleaned_text:
            # Display a warning that the text contained no meaningful words after cleaning
            st.warning("⚠️ Text contains no meaningful words after removing stopwords and punctuation.")
        # Proceed with model execution
        else:
            # Display a visual loading spinner while computing the prediction
            with st.spinner("Analyzing text with " + model_choice + "..."):
                # Handle prediction when the user chose TF-IDF + Logistic Regression
                if model_choice == "TF-IDF + Logistic Regression":
                    # Load the cached TF-IDF vectorizer and Logistic Regression model
                    tfidf, lr_model = load_lr_artifacts()
                    # Transform the cleaned text into a sparse TF-IDF feature matrix
                    features = tfidf.transform([cleaned_text])
                    # Predict the probability of the news belonging to class 1 (FAKE)
                    fake_prob = float(lr_model.predict_proba(features)[0][1])

                # Handle prediction when the user chose LSTM
                elif model_choice == "LSTM":
                    # Load the cached Keras Tokenizer
                    tokenizer = load_keras_tokenizer()
                    # Load the trained LSTM neural network model
                    lstm_model = load_lstm_model()
                    # Convert the cleaned text words into integer token sequences
                    seq = tokenizer.texts_to_sequences([cleaned_text])
                    # Pad the integer sequence to the fixed maximum length
                    padded_seq = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
                    # Run the padded sequence through the LSTM model to compute output probability
                    fake_prob = float(lstm_model.predict(padded_seq, verbose=0)[0][0])

                # Handle prediction when the user chose BiLSTM
                elif model_choice == "BiLSTM":
                    # Load the cached Keras Tokenizer
                    tokenizer = load_keras_tokenizer()
                    # Load the trained BiLSTM neural network model
                    bilstm_model = load_bilstm_model()
                    # Convert the cleaned text words into integer token sequences
                    seq = tokenizer.texts_to_sequences([cleaned_text])
                    # Pad the integer sequence to the fixed maximum length
                    padded_seq = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
                    # Run the padded sequence through the BiLSTM model to compute output probability
                    fake_prob = float(bilstm_model.predict(padded_seq, verbose=0)[0][0])

                # Handle prediction when the user chose DistilBERT
                else:
                    # Load the cached DistilBERT tokenizer and PyTorch model
                    bert_tokenizer, bert_model = load_distilbert_artifacts()
                    # Tokenize the cleaned text with padding and truncation to maximum BERT length
                    inputs = bert_tokenizer(
                        cleaned_text,
                        max_length=BERT_MAX_LEN,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                    # Move the input token IDs tensor to the active computation device
                    input_ids = inputs["input_ids"].to(DEVICE)
                    # Move the attention mask tensor to the active computation device
                    attention_mask = inputs["attention_mask"].to(DEVICE)
                    # Deactivate gradient tracking for fast forward inference
                    with torch.no_grad():
                        # Pass the input tensors through DistilBERT to obtain raw logits
                        outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                        # Extract the unnormalized classification logits from model output
                        logits = outputs.logits
                        # Apply the softmax activation function to convert logits into probabilities
                        probs = torch.softmax(logits, dim=1)
                        # Extract the probability for class 1 (FAKE news)
                        fake_prob = float(probs[0][1].cpu().item())

            # Determine the classification label: FAKE if fake_prob >= 0.5, else REAL
            label = "FAKE" if fake_prob >= 0.5 else "REAL"

            # Calculate confidence score as a percentage between 50% and 100%
            confidence = (fake_prob * 100) if label == "FAKE" else ((1.0 - fake_prob) * 100)

            # Draw a visual horizontal divider line between input and results
            st.divider()

            # Display a subheader for the classification result section
            st.subheader("Classification Result")

            # Check if the final prediction is FAKE news
            if label == "FAKE":
                # Render an eye-catching error card with warning emoji and confidence
                st.error(f"🚨 **PREDICTION: FAKE NEWS** (Confidence: {confidence:.2f}%)")
            # Otherwise the prediction is REAL news
            else:
                # Render an eye-catching success card with checkmark emoji and confidence
                st.success(f"✅ **PREDICTION: REAL NEWS** (Confidence: {confidence:.2f}%)")

            # Create two visual columns to neatly display metrics side by side
            col1, col2 = st.columns(2)

            # Display the selected model name inside the first column
            with col1:
                # Display the model metric box
                st.metric(label="Model Used", value=model_choice)

            # Display the calculated confidence score percentage inside the second column
            with col2:
                # Display the confidence metric box
                st.metric(label="Confidence", value=f"{confidence:.2f}%")

            # Display an expandable details section to show raw intermediate outputs
            with st.expander("🔎 View Technical Details"):
                # Display the raw output probability for the FAKE class
                st.write(f"**Raw P(Fake):** `{fake_prob:.4f}`")
                # Display the raw output probability for the REAL class
                st.write(f"**Raw P(Real):** `{1.0 - fake_prob:.4f}`")
                # Display the preprocessed text after cleaning
                st.write(f"**Preprocessed Text:** `{cleaned_text}`")
