from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

def safe_text(x) -> str:
    return x if isinstance(x, str) else ""

def top_terms_per_author(messages: pd.DataFrame, max_features: int = 6000, top_k: int = 12) -> pd.DataFrame:
    df = messages[["author_name","content"]].copy()
    df["content"] = df["content"].map(safe_text)
    df = df[df["content"].str.len() > 0]
    if df.empty:
        return pd.DataFrame(columns=["author","top_terms"])

    agg = df.groupby("author_name")["content"].apply(lambda s: "\n".join(s.tolist())).reset_index()
    vect = TfidfVectorizer(stop_words="english", max_features=max_features, ngram_range=(1,2))
    X = vect.fit_transform(agg["content"])
    feats = np.array(vect.get_feature_names_out())

    rows = []
    for i, author in enumerate(agg["author_name"]):
        row = X.getrow(i).toarray().ravel()
        if row.sum() == 0:
            rows.append((author, ""))
            continue
        idx = np.argsort(-row)[:top_k]
        rows.append((author, ", ".join(feats[idx].tolist())))
    return pd.DataFrame(rows, columns=["author","top_terms"])

def link_topics(link_texts: pd.DataFrame, n_topics: int = 8, top_terms: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = link_texts.copy()
    df["text"] = df["text"].map(safe_text)
    df = df[df["text"].str.len() > 0].copy()
    if df.empty:
        df["topic_id"] = -1
        df["topic_score"] = 0.0
        return df, pd.DataFrame(columns=["topic_id","top_terms"])

    vect = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1,2), min_df=2)
    X = vect.fit_transform(df["text"])
    nmf = NMF(n_components=n_topics, random_state=0, init="nndsvda", max_iter=300)
    W = nmf.fit_transform(X)
    H = nmf.components_
    feats = np.array(vect.get_feature_names_out())

    topic_terms = []
    for k in range(n_topics):
        idx = np.argsort(-H[k])[:top_terms]
        topic_terms.append((k, ", ".join(feats[idx].tolist())))
    topics = pd.DataFrame(topic_terms, columns=["topic_id","top_terms"])

    df["topic_id"] = W.argmax(axis=1).astype(int)
    df["topic_score"] = W.max(axis=1).astype(float)
    return df, topics
