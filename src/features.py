from typing import Optional, List
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocessing import tokenize_tweet

def build_tfidf(texts: List[str], 
                ngram_range=(1,2), 
                max_features: Optional[int]=200000, 
                min_df: int=2):
    
    vec = TfidfVectorizer(tokenizer=tokenize_tweet, 
                          preprocessor=None, 
                          lowercase=False,
                          ngram_range=ngram_range, 
                          max_features=max_features, 
                          min_df=min_df)
    
    vec.fit(texts)
    
    return vec

def transform_tfidf(vec, texts: List[str]): 
    return vec.transform(texts)

def load_embeddings(path: str) -> dict:
    vocab = {}
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts)<10: continue
            word = parts[0]
            try: vec = np.asarray(list(map(float, parts[1:])), dtype=np.float32)
            except: continue
            vocab[word]=vec
    
    return vocab


def avg_embed_features(texts: List[str], emb: dict):

    dim = len(next(iter(emb.values()))) if emb else 0
    feat = np.zeros((len(texts), dim), dtype=np.float32)

    for i, txt in enumerate(texts):
        toks = tokenize_tweet(txt)
        vecs = [emb[t] for t in toks if t in emb]

        if vecs: 
            feat[i] = np.mean(vecs, axis=0)

    return feat
