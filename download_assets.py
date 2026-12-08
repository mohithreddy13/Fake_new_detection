import nltk
print("Downloading NLTK stopwords...")
nltk.download('stopwords')

print("Downloading DistilBERT tokenizer and model...")
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
print("Downloads complete successfully!")
