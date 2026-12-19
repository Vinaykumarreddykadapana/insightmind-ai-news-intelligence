"""Load a complete run and search its own aligned document vectors."""
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from scipy.sparse import load_npz
from .data import normalize,tokenize

class SearchEngine:
    def __init__(self,run):
        self.run=Path(run)
        self.manifest=json.loads((self.run/"manifest.json").read_text())
        self.df=pd.read_csv(self.run/"tables/experiment_documents.csv").sort_values("row_id").reset_index(drop=True)
        p=self.run/"models"
        if self.df.row_id.tolist()!=list(range(len(self.df))) or self.df.document_id.duplicated().any():
            raise ValueError("Invalid artifact/document alignment.")
        self.backend=self.manifest["search_backend"]
        if self.backend=="transformer":
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer(str(p/"sentence_model"),device="cpu")
            self.matrix=np.load(p/"transformer.npy")
        else:
            self.model=joblib.load(p/"tfidf.joblib")
            self.matrix=load_npz(p/"tfidf.npz")
        if self.matrix.shape[0]!=len(self.df) or len(self.df)!=self.manifest["documents"]:
            raise ValueError("Artifact row count mismatch.")
    def search(self,query,top_k=5):
        query=query.strip()
        if not query: return pd.DataFrame(columns=["title","description","link","similarity"])
        if self.backend=="transformer":
            q=self.model.encode([normalize(query)],normalize_embeddings=True)[0]
            scores=self.matrix@q
        else:
            q=self.model.transform([" ".join(tokenize(normalize(query)))])
            if q.nnz==0: return pd.DataFrame(columns=["title","description","link","similarity"])
            scores=(self.matrix@q.T).toarray().ravel()
        top=np.argsort(-scores,kind="stable")[:max(0,min(int(top_k),len(scores)))]
        top=top[scores[top]>0]
        return self.df.iloc[top][["document_id","title","description","link","publication_month","topic_id"]].assign(similarity=scores[top])
