import sys
import tensorflow as tf
import sklearn
import nltk
import pandas
import matplotlib
import wordcloud
import transformers
import torch

print("Python:      ", sys.version)
print("TensorFlow:  ", tf.__version__)
print("sklearn:     ", sklearn.__version__)
print("nltk:        ", nltk.__version__)
print("pandas:      ", pandas.__version__)
print("matplotlib:  ", matplotlib.__version__)
print("wordcloud:   ", wordcloud.__version__)
print("transformers:", transformers.__version__)
print("torch:       ", torch.__version__)
print("CUDA avail:  ", torch.cuda.is_available())
print("GPU:         ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
