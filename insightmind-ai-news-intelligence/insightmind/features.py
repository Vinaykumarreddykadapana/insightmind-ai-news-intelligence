"""Classical and optional modern representations; avoid densifying the full sparse matrix."""
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def make_features(df, path: Path, seed=42, advanced=False, embedding_model=MODEL_NAME, tsne=True):
    path.mkdir(parents=True, exist_ok=True)
    docs = df.cleaned_text.tolist()
    min_df = 2 if len(docs) >= 100 else 1
    bow = CountVectorizer(max_features=12000, min_df=min_df, ngram_range=(1,2))
    tfidf = TfidfVectorizer(max_features=12000, min_df=min_df, sublinear_tf=True, ngram_range=(1,2))
    B, T = bow.fit_transform(docs), tfidf.fit_transform(docs)
    if T.shape[1] < 3:
        raise ValueError("Insufficient vocabulary for dimensionality reduction.")
    svd = TruncatedSVD(n_components=min(64,T.shape[1]-1,T.shape[0]-1),random_state=seed)
    X_svd = normalize(svd.fit_transform(T)).astype("float32")
    for name,obj in [("bow",bow),("tfidf",tfidf),("svd",svd)]:
        joblib.dump(obj,path/f"{name}.joblib")
    save_npz(path/"bow.npz",B); save_npz(path/"tfidf.npz",T)
    np.save(path/"svd.npy",X_svd)
    reps = {"tfidf_svd":X_svd}
    backend = "tfidf"
    if advanced:
        from gensim.models import Word2Vec
        from sentence_transformers import SentenceTransformer
        import umap
        tokens = [d.split() for d in docs]
        for name,sg in [("cbow",0),("skipgram",1)]:
            w2v = Word2Vec(tokens,vector_size=100,window=5,min_count=min_df,workers=1,sg=sg,seed=seed,epochs=15)
            def mean(words):
                vectors = [w2v.wv[w] for w in words if w in w2v.wv]
                return np.mean(vectors,axis=0) if vectors else np.zeros(100,dtype=np.float32)
            W = normalize(np.asarray([mean(t) for t in tokens],dtype=np.float32))
            reps[name] = W
            np.save(path/f"{name}.npy",W)
            w2v.save(str(path/f"{name}.model"))
        model = SentenceTransformer(embedding_model,device="cpu")
        X = model.encode(df.semantic_text.tolist(),batch_size=32,normalize_embeddings=True,show_progress_bar=True).astype("float32")
        np.save(path/"transformer.npy",X)
        # Persist model locally; app can load offline, no Hugging Face download required later.
        model.save(str(path/"sentence_model"))
        reps["transformer"] = X
        reducer = umap.UMAP(n_neighbors=min(15,len(X)-1),n_components=min(10,len(X)-2),metric="cosine",min_dist=0.0,random_state=seed,n_jobs=1)
        U = reducer.fit_transform(X)
        joblib.dump(reducer,path/"umap.joblib"); np.save(path/"umap.npy",U)
        backend = "transformer"
    else:
        X = X_svd
        U = None
    pca = PCA(n_components=min(20,X.shape[1],len(X)-1),random_state=seed)
    P = pca.fit_transform(X)
    joblib.dump(pca,path/"pca.joblib"); np.save(path/"pca.npy",P)
    viz = PCA(n_components=2,random_state=seed).fit_transform(X)
    if advanced:
        import umap
        viz = umap.UMAP(n_neighbors=min(15,len(X)-1),n_components=2,metric="cosine",random_state=seed,n_jobs=1).fit_transform(X)
    np.save(path/"visualization.npy",viz)
    if tsne:
        count = min(len(P),1000)
        coords = TSNE(n_components=2,perplexity=min(30,max(2,(count-1)//3)),init="pca",learning_rate="auto",random_state=seed).fit_transform(P[:count])
        import pandas as pd
        df.iloc[:count][["document_id"]].assign(x=coords[:,0],y=coords[:,1]).to_csv(path/"tsne_points.csv",index=False)
    return {"bow":bow,"tfidf":tfidf,"B":B,"T":T,"reps":reps,"reference":X,"pca":P,"umap":U,"viz":viz,"backend":backend}
