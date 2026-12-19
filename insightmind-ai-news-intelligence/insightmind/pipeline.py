"""Run the entire experiment, persist aligned artifacts, and produce dashboard tables."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import uuid
import pandas as pd
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from .data import preprocess,experiment_sample
from .features import make_features,MODEL_NAME
from .clustering import benchmark
from .topics import discover
from .intelligence import detect_anomalies,duplicate_candidates,summaries,trends

@dataclass
class Config:
    max_documents:int=3000
    seed:int=42
    advanced:bool=False
    embedding_model:str=MODEL_NAME
    duplicate_threshold:float=0.90
    tsne:bool=True

def run_pipeline(raw:pd.DataFrame, output_dir, config:Config|None=None):
    config=config or Config()
    if not 20<=config.max_documents<=5000:
        raise ValueError("Choose max_documents from 20 to 5000 to keep quadratic algorithms bounded.")
    if not 0<config.duplicate_threshold<=1:
        raise ValueError("duplicate_threshold must be in (0,1].")
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    # A fresh directory prevents older artifacts from silently mixing with this run.
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    run=root/run_id; run.mkdir()
    path=run/"models"; path.mkdir()
    tables=run/"tables"; tables.mkdir()
    clean,duplicates,quality=preprocess(raw.reset_index(drop=True))
    df=experiment_sample(clean,config.max_documents,config.seed)
    quality["experiment_documents"]=len(df)
    quality["sample_fraction"]=len(df)/len(clean)
    fingerprint=hashlib.sha256("\n".join(df.document_id+"|"+df.semantic_text).encode()).hexdigest()
    with threadpool_limits(limits=2):
        f=make_features(df,path,config.seed,config.advanced,config.embedding_model,config.tsne)
        comparison,all_clusters,clusters,cluster_model,gmm=benchmark(f,df,path,config.seed)
        all_topics,keywords,topic_metrics,topics,topic_model=discover(df,f,path,config.seed,config.advanced)
        anomaly=detect_anomalies(df,f["pca"],path,config.seed)
        near_dups=duplicate_candidates(df,f,path,config.duplicate_threshold)
        extracts=summaries(df,topics,f["reference"],keywords,topic_model)
        trend,drift=trends(df,topics)
    df=df.assign(cluster_id=clusters,topic_id=topics,projection_x=f["viz"][:,0],projection_y=f["viz"][:,1])
    df=df.merge(anomaly,on="document_id",validate="one_to_one")
    df=df.merge(gmm,on="document_id",validate="one_to_one")
    df=df.sort_values("row_id").reset_index(drop=True)
    output={"cleaned_news":clean,"duplicate_news":duplicates,"experiment_documents":df,
            "news_clusters":df,"cluster_assignments":all_clusters,"model_comparison":comparison,
            "topic_assignments":all_topics,"topic_keywords":keywords,"topic_model_comparison":topic_metrics,
            "topic_summaries":extracts,"topic_trends":trend,"topic_drift":drift,
            "anomalous_news":anomaly,"semantic_duplicates":near_dups,
            "data_quality_metrics":pd.DataFrame([quality])}
    for name,table in output.items():
        table.to_csv(tables/f"{name}.csv",index=False)
    manifest={"run_id":run_id,"dataset_fingerprint":fingerprint,"config":asdict(config),"documents":len(df),
              "available_cleaned_documents":len(clean),"selected_cluster_model":cluster_model,"selected_topic_model":topic_model,
              "search_backend":f["backend"],"projection":"UMAP" if config.advanced else "PCA",
              "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__},
              "tables":list(output)}
    (run/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (root/"LATEST").write_text(run_id,encoding="utf-8")
    return run,output,manifest

def log_mlflow(output,manifest,run,experiment_name):
    import mlflow
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=manifest["run_id"]):
        mlflow.log_params({"dataset_fingerprint":manifest["dataset_fingerprint"],"documents":manifest["documents"],
                           "selected_cluster_model":manifest["selected_cluster_model"],"selected_topic_model":manifest["selected_topic_model"],
                           **manifest["config"]})
        selected=output["model_comparison"].query("selected == True").iloc[0]
        for key in ["silhouette","davies_bouldin","calinski_harabasz","coverage","noise_ratio","stability_ari"]:
            if pd.notna(selected[key]): mlflow.log_metric(key,float(selected[key]))
        for name in ["manifest.json","tables/model_comparison.csv","tables/topic_model_comparison.csv","tables/data_quality_metrics.csv"]:
            mlflow.log_artifact(str(run/name))
        return mlflow.active_run().info.run_id
