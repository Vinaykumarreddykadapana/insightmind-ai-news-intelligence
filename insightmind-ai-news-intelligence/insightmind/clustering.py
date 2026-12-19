"""Benchmark clustering on a fixed corpus and a common evaluation space."""
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import (KMeans, MiniBatchKMeans, AgglomerativeClustering,
                             DBSCAN, HDBSCAN, OPTICS)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from sklearn.neighbors import NearestNeighbors

def metrics(X, labels, seed):
    labels = np.asarray(labels)
    mask = labels != -1
    y, Z = labels[mask], X[mask]
    clusters = len(np.unique(y))
    result = {"clusters":clusters,"noise_ratio":float(1-mask.mean()),"coverage":float(mask.mean()),
              "silhouette":np.nan,"davies_bouldin":np.nan,"calinski_harabasz":np.nan}
    if 2 <= clusters < len(y):
        try:
            result["silhouette"] = float(silhouette_score(Z,y,metric="cosine",sample_size=min(1500,len(y)),random_state=seed))
            result["davies_bouldin"] = float(davies_bouldin_score(Z,y))
            result["calinski_harabasz"] = float(calinski_harabasz_score(Z,y))
        except ValueError:
            pass
    return result

def benchmark(f, df, path, seed=42):
    X, P = f["reference"], f["pca"]
    D = f["umap"] if f["umap"] is not None else P
    n = len(X)
    k_values = [k for k in (3,5,8,12,20) if k < n//2]
    m = min(10,max(3,n//30))
    distances = NearestNeighbors(n_neighbors=m).fit(D).kneighbors(D)[0][:,-1]
    eps = max(float(np.quantile(distances,0.8)),1e-6)
    candidates = []
    for rep,Z in f["reps"].items():
        for k in k_values:
            candidates.append((f"KMeans_{rep}_{k}","KMeans",rep,KMeans(n_clusters=k,n_init=10,random_state=seed),Z))
    k = min(8,max(2,n//10))
    candidates += [
        ("MiniBatchKMeans","MiniBatchKMeans","reference",MiniBatchKMeans(n_clusters=k,batch_size=256,n_init=10,random_state=seed),X),
        ("Hierarchical","Agglomerative","reference",AgglomerativeClustering(n_clusters=k,metric="euclidean",linkage="average"),X),
        ("DBSCAN","DBSCAN","density_space",DBSCAN(eps=eps,min_samples=m),D),
        ("HDBSCAN","HDBSCAN","density_space",HDBSCAN(min_cluster_size=max(5,min(30,n//10)),min_samples=m),D),
        ("OPTICS","OPTICS","density_space",OPTICS(min_samples=m,xi=0.05),D),
        ("GMM","GMM","pca",GaussianMixture(n_components=k,covariance_type="diag",reg_covar=1e-5,random_state=seed),P),
    ]
    reports, assignments, fitted = [], {}, {}
    for name,algo,rep,model,Z in candidates:
        # Mean-pooled Word2Vec can produce zero vectors; KMeans tolerates them.
        start = time.perf_counter()
        labels = model.fit_predict(Z)
        report = {"model":name,"algorithm":algo,"representation":rep,"seconds":time.perf_counter()-start,
                  **metrics(X,labels,seed)}
        report["stability_ari"] = np.nan
        if algo == "KMeans":
            second = KMeans(n_clusters=model.n_clusters,n_init=10,random_state=seed+1).fit_predict(Z)
            report["stability_ari"] = float(adjusted_rand_score(labels,second))
        reports.append(report); assignments[name] = labels
        fitted[name] = model
    comparison = pd.DataFrame(reports)
    eligible = comparison[(comparison.coverage>=0.5)&comparison.silhouette.notna()].copy()
    if eligible.empty:
        selected = comparison.loc[comparison.algorithm=="KMeans","model"].iloc[0]
    else:
        # Penalize rejected documents, rather than silently rewarding high-noise detector.
        selected = eligible.assign(selection_score=eligible.silhouette-0.25*eligible.noise_ratio).sort_values("selection_score",ascending=False).iloc[0].model
    comparison["selected"] = comparison.model==selected
    joblib.dump(fitted[selected],path/"selected_cluster_model.joblib")
    np.save(path/"cluster_labels.npy",assignments[selected])
    labels_df = df[["document_id"]].copy()
    for name,labels in assignments.items():
        labels_df[name] = labels
    # Probability values are GMM membership confidences, not supervised class probabilities.
    gmm = fitted["GMM"].predict_proba(P)
    gmm_df = df[["document_id"]].assign(gmm_component=np.argmax(gmm,axis=1),gmm_membership=gmm.max(axis=1))
    return comparison,labels_df,assignments[selected],selected,gmm_df
