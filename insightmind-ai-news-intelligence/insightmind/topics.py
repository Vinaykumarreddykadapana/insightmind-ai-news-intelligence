"""LDA, NMF, optional BERTopic, topic diversity and document co-occurrence NPMI."""
from itertools import combinations
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer

def npmi_score(binary, indices):
    n = binary.shape[0]
    if len(indices)<2:
        return np.nan
    columns = binary[:,indices].tocsc()
    amounts = np.asarray(columns.sum(axis=0)).ravel()
    co = (columns.T @ columns).toarray()
    vals=[]
    for i,j in combinations(range(len(indices)),2):
        if co[i,j]==0:
            vals.append(-1.0); continue
        joint=co[i,j]/n
        if joint>=1:
            vals.append(0.0); continue
        vals.append(float(np.log(joint/((amounts[i]/n)*(amounts[j]/n)))/-np.log(joint)))
    return float(np.mean(vals))

def topic_rows(name, weights, terms, binary):
    rows=[]
    for t,w in enumerate(weights):
        idx=np.argsort(w)[-8:][::-1]
        words=[str(terms[i]) for i in idx]
        rows.append({"model":name,"topic_id":t,"keywords":" | ".join(words),"npmi":npmi_score(binary,idx)})
    return rows

def discover(df,f,path,seed=42,advanced=False):
    B,T=f["B"],f["T"]
    k=min(12,max(2,len(df)//15),B.shape[1]-1,T.shape[1]-1)
    lda=LatentDirichletAllocation(n_components=k,learning_method="online",max_iter=12,random_state=seed)
    nmf=NMF(n_components=k,init="nndsvda",max_iter=300,random_state=seed)
    L=lda.fit_transform(B)
    N=nmf.fit_transform(T)
    lda_labels,nmf_labels=L.argmax(axis=1),N.argmax(axis=1)
    # Binary occurrence matrices use integer arithmetic, not boolean dot products.
    binary_b=B.sign().astype(np.int64)
    binary_t=T.sign().astype(np.int64)
    rows=topic_rows("LDA",lda.components_,f["bow"].get_feature_names_out(),binary_b)
    rows+=topic_rows("NMF",nmf.components_,f["tfidf"].get_feature_names_out(),binary_t)
    assignment=df[["document_id"]].assign(lda_topic=lda_labels,nmf_topic=nmf_labels)
    selected="NMF"
    labels=nmf_labels
    joblib.dump(lda,path/"lda.joblib"); joblib.dump(nmf,path/"nmf.joblib")
    np.save(path/"lda_mixture.npy",L); np.save(path/"nmf_weights.npy",N)
    if advanced:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
        import umap, hdbscan
        n=len(df)
        embedder=SentenceTransformer(str(path/"sentence_model"),device="cpu")
        model=BERTopic(embedding_model=embedder,
            umap_model=umap.UMAP(n_neighbors=min(15,n-1),n_components=min(5,n-2),metric="cosine",random_state=seed,n_jobs=1),
            hdbscan_model=hdbscan.HDBSCAN(min_cluster_size=max(5,min(30,n//10)),min_samples=max(3,min(10,n//30)),prediction_data=True),
            vectorizer_model=CountVectorizer(stop_words="english",ngram_range=(1,2),min_df=1),
            calculate_probabilities=False,verbose=True)
        tags,_=model.fit_transform(df.semantic_text.tolist(),embeddings=f["reference"])
        tags=np.asarray(tags)
        assignment["bertopic_topic"]=tags
        topics=model.get_topics()
        # Independent raw-text document-occurrence vocabulary to calculate coherence.
        raw_vec=CountVectorizer(stop_words="english",ngram_range=(1,2),min_df=1)
        raw_binary=raw_vec.fit_transform(df.semantic_text).sign().astype(np.int64)
        for t, terms in topics.items():
            if t == -1: continue
            words=[w for w,_ in terms if w][:8]
            idx=[raw_vec.vocabulary_[w] for w in words if w in raw_vec.vocabulary_]
            rows.append({"model":"BERTopic","topic_id":int(t),"keywords":" | ".join(words),"npmi":npmi_score(raw_binary,idx)})
        # Lightweight save for reproducibility; original assignment is retained independently.
        model.save(str(path/"bertopic_model"),serialization="safetensors",save_ctfidf=True,save_embedding_model=False)
        if len(set(tags)-{-1})>=2 and np.mean(tags!=-1)>=0.5:
            selected,labels="BERTopic",tags
    keywords=pd.DataFrame(rows)
    comparison=[]
    for name,grp in keywords.groupby("model"):
        terms=[w for v in grp.keywords for w in v.split(" | ") if w]
        arr=assignment[{"LDA":"lda_topic","NMF":"nmf_topic","BERTopic":"bertopic_topic"}[name]]
        comparison.append({"model":name,"topics":len(grp),"mean_npmi":float(grp.npmi.mean()),
                           "topic_diversity":len(set(terms))/max(1,len(terms)),"coverage":float((arr!=-1).mean()),"selected":name==selected})
    return assignment,keywords,pd.DataFrame(comparison),np.asarray(labels),selected
