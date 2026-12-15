import numpy as np
import gensim.downloader as api
import pandas as pd
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import dotenv
import torch

cuda_available = torch.cuda.is_available()

print("CUDA available:", cuda_available)

if cuda_available:
    print("GPU:", torch.cuda.get_device_name(0))
    device = "cuda"
else:
    device = "cpu"

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
encoder = LabelEncoder()
gg_word2vec = api.load("word2vec-google-news-300")


def mean_pooling(sentence):
    failed = []
    embeddings = []
    tokens = word_tokenize(sentence, preserve_line=True)

    for token in tokens:
        if token in gg_word2vec:
            embeddings.append(gg_word2vec[token.lower()])
    if len(embeddings) == 0:
        failed.append(sentence)
    return sum(embeddings) / len(embeddings) if len(embeddings) > 0 else np.zeros(300)


def split(df: pd.DataFrame, static = False):
    if static:
        X = np.stack(df['text'].apply(mean_pooling).to_numpy())
        y = encoder.fit_transform(df['intent'].to_numpy())
        return X, y
    else:
        X = model.encode(df["text"].unique().tolist(), batch_size=32, show_progress_bar=True)
        y = encoder.fit_transform(df['intent'].to_numpy())
        return X, y


