"""Outliers, near-duplicates, representative articles and temporal topic analysis."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import normalize
import joblib

def detect_anomalies(df, P, path, seed):
    models={"isolation_forest":IsolationForest(contamination=0.03,random_state=seed,n_jobs=1),
            "lof":LocalOutlierFactor(n_neighbors=min(20,len(P)-1),contamination=0.03),
            "one_class_svm":OneClassSVM(nu=0.03,kernel="rbf",gamma="scale")}
    output=df[["document_id"]].copy()
    for name,model in models.items():
        labels=model.fit_predict(P)
        scores=-model.negative_outlier_factor_ if name=="lof" else -model.score_samples(P)
        output[name+"_flag"]=labels==-1
        output[name+"_score"]=scores
        joblib.dump(model,path/f"{name}.joblib")
    return output

def duplicate_candidates(df,f,path,threshold=0.90,k=10):
    vectors=f["reference"] if f["backend"]=="transformer" else f["T"]
    top=min(k+1,len(df))
    if f["backend"]=="transformer":
        import faiss
        v=np.ascontiguousarray(vectors,dtype="float32")
        faiss.normalize_L2(v)
        index=faiss.IndexFlatIP(v.shape[1]); index.add(v)
        scores,indices=index.search(v,top)
        faiss.write_index(index,str(path/"news.faiss"))
    else:
        distances,indices=NearestNeighbors(n_neighbors=top,metric="cosine",algorithm="brute",n_jobs=1).fit(vectors).kneighbors(vectors)
        scores=1-distances
    pairs={}
    ids=df.document_id.tolist()
    for i,(srow,irow) in enumerate(zip(scores,indices)):
        for score,j in zip(srow,irow):
            if j<0 or i==j or score<threshold: continue
            a,b=sorted((ids[i],ids[j]))
            pairs[(a,b)]=max(float(score),pairs.get((a,b),0.0))
    return pd.DataFrame([{"document_id_1":a,"document_id_2":b,"similarity":v} for (a,b),v in sorted(pairs.items())],
                        columns=["document_id_1","document_id_2","similarity"])

def summaries(df,labels,X,keywords,selected):
    rows=[]
    for topic in sorted(set(labels)-{-1}):
        idx=np.flatnonzero(labels==topic)
        Z=normalize(X[idx])
        center=normalize(Z.mean(axis=0).reshape(1,-1))[0]
        ranking=idx[np.argsort(Z@center)[::-1]][:3]
        name=keywords.loc[(keywords.model==selected)&(keywords.topic_id==topic),"keywords"]
        for rank,i in enumerate(ranking,1):
            r=df.iloc[i]
            rows.append({"topic_id":int(topic),"topic_keywords":name.iloc[0] if len(name) else "",
                         "document_count":len(idx),"rank":rank,"document_id":r.document_id,
                         "representative_title":r.title,"representative_description":r.description,"link":r.link})
    return pd.DataFrame(rows,columns=["topic_id","topic_keywords","document_count","rank","document_id","representative_title","representative_description","link"])

def trends(df,labels):
    table=df[["publication_month"]].assign(topic_id=labels).dropna(subset=["publication_month"])
    columns=["publication_month","topic_id","document_count","month_total","topic_share","share_change_pp"]
    if table.empty:
        return pd.DataFrame(columns=columns),pd.DataFrame(columns=["publication_month","previous_month","js_distance","month_total"])
    counts=table.groupby(["publication_month","topic_id"]).size().unstack(fill_value=0).sort_index()
    totals=counts.sum(axis=1)
    share=counts.div(totals,axis=0)
    # Only consecutive months: a missing month is not evidence of zero news.
    periods=pd.PeriodIndex(counts.index,freq="M")
    changes=share.diff()*100
    drift=[]
    for i in range(1,len(counts)):
        if periods[i].ordinal-periods[i-1].ordinal!=1 or min(totals.iloc[i],totals.iloc[i-1])<10:
            changes.iloc[i]=np.nan
            continue
        drift.append({"publication_month":counts.index[i],"previous_month":counts.index[i-1],
                      "js_distance":float(jensenshannon(share.iloc[i-1],share.iloc[i],base=2)),"month_total":int(totals.iloc[i])})
    rows=[]
    for month in counts.index:
        for topic in counts.columns:
            rows.append({"publication_month":month,"topic_id":int(topic),"document_count":int(counts.loc[month,topic]),
                         "month_total":int(totals.loc[month]),"topic_share":float(share.loc[month,topic]),
                         "share_change_pp":float(changes.loc[month,topic])})
    return pd.DataFrame(rows,columns=columns),pd.DataFrame(drift,columns=["publication_month","previous_month","js_distance","month_total"])
