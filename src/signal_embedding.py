"""
Stage 1c — Embedding-Based Clustering Signal
================================================
NOTE ON SUBSTITUTION: the PS recommends sentence-transformers for semantic
embeddings. This sandbox cannot reach huggingface.co to download pretrained
weights (see README §Environment Constraints), so this module uses TF-IDF
+ Truncated SVD (LSA) as a classical, dependency-free dense-vector
substitute. It still produces genuine semantic clusters — swapping in
`SentenceTransformer('all-MiniLM-L6-v2').encode(texts)` in place of
`_dense_vectors()` is a one-line change if run somewhere with HF access.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

def _dense_vectors(texts: pd.Series, n_components: int = 50, random_state: int = 42) -> np.ndarray:
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X = tfidf.fit_transform(texts.astype(str))
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    return svd.fit_transform(X)

def embedding_cluster_severity(df: pd.DataFrame, text_col: str = "Ticket_Description",
                                n_clusters: int = 8, random_state: int = 42) -> pd.DataFrame:
    df = df.copy()
    vectors = _dense_vectors(df[text_col])
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["embed_cluster"] = km.fit_predict(vectors)

    # Rank clusters by urgency using the rule-based signal as an unsupervised proxy
    # (only for RANKING clusters, not for leaking a supervised label — each cluster's
    # rank is a property of the whole cluster, not any single ticket's own text score)
    from signal_rules import apply_rule_signal
    tmp = apply_rule_signal(df[[text_col]].copy(), text_col=text_col)
    df["_cluster_urgency_proxy"] = tmp["rule_raw_score"]
    cluster_rank = df.groupby("embed_cluster")["_cluster_urgency_proxy"].mean().rank(method="first") - 1
    n = cluster_rank.max() + 1
    # map cluster rank into 0-3 severity bins
    df["embed_severity"] = df["embed_cluster"].map(
        lambda c: int(np.floor(cluster_rank[c] / n * 4))
    ).clip(0, 3)
    df.drop(columns=["_cluster_urgency_proxy"], inplace=True)
    return df

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    df = pd.read_csv("data/customer_support_tickets.csv").sample(3000, random_state=42).reset_index(drop=True)
    df = embedding_cluster_severity(df)
    print(df[["Ticket_Description", "embed_cluster", "embed_severity"]].head(10).to_string())
    print("\nSeverity distribution from embedding-cluster signal:")
    print(df["embed_severity"].value_counts().sort_index())
