# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — InsightMind end-to-end pipeline
# MAGIC Run all cells. Baseline uses Databricks' existing numerical / sklearn environment if suitable.
# MAGIC If imports fail, install the baseline requirements in this notebook and explicitly restart Python.
# MAGIC For advanced mode install the advanced dependencies in this notebook before Run All.
# MAGIC See README for the exact install commands.

# COMMAND ----------
import os,sys
from pathlib import Path
repo=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"insightmind"/"pipeline.py").exists()),None)
assert repo is not None,"Open this notebook inside the imported Git folder."
sys.path.insert(0,str(repo))

# COMMAND ----------
dbutils.widgets.text("catalog","insightmind")
dbutils.widgets.text("source_path","")
dbutils.widgets.text("source_cap","20000")
dbutils.widgets.text("max_documents","3000")
dbutils.widgets.dropdown("advanced","false",["false","true"])
dbutils.widgets.dropdown("tsne","true",["false","true"])
dbutils.widgets.text("embedding_model","sentence-transformers/all-MiniLM-L6-v2")
dbutils.widgets.dropdown("mlflow_tracking","false",["false","true"])
dbutils.widgets.text("mlflow_experiment","/Shared/InsightMind_Experiments")
from insightmind.databricks_io import validate_catalog,ingest,publish
from insightmind.pipeline import Config,run_pipeline,log_mlflow
catalog=validate_catalog(dbutils.widgets.get("catalog"))
raw_path=dbutils.widgets.get("source_path") or f"/Volumes/{catalog}/bronze/raw_files/bbc_news.csv"
source_cap=int(dbutils.widgets.get("source_cap"))
assert 20<=source_cap<=50000
config=Config(max_documents=int(dbutils.widgets.get("max_documents")),
              advanced=dbutils.widgets.get("advanced")=="true",
              tsne=dbutils.widgets.get("tsne")=="true",
              embedding_model=dbutils.widgets.get("embedding_model"))
artifact_root=f"/Volumes/{catalog}/features/artifacts/runs"

# COMMAND ----------
# Bronze: ingests the complete CSV, then bounds the deterministic driver corpus.
raw,total=ingest(spark,catalog,raw_path,source_cap=source_cap)
print(f"Bronze: {total:,}; driver corpus: {len(raw):,}")
display(raw.head(5))

# COMMAND ----------
# Silver -> features -> clustering -> topics -> news intelligence.
run,tables,manifest=run_pipeline(raw,artifact_root,config)
print(manifest)
display(tables["data_quality_metrics"])
display(tables["model_comparison"])
display(tables["topic_model_comparison"])

# COMMAND ----------
# Publish latest snapshot to Unity Catalog.
publish(spark,catalog,tables,manifest["run_id"],total,source_cap)
display(spark.table(f"{catalog}.gold.news_clusters").select("title","cluster_id","topic_id").limit(20))

# COMMAND ----------
# Optional MLflow tracking; errors are reported separately after the published pipeline.
if dbutils.widgets.get("mlflow_tracking")=="true":
    try:
        print("MLflow run:",log_mlflow(tables,manifest,run,dbutils.widgets.get("mlflow_experiment")))
    except Exception as exc:
        print("MLflow tracking failed (pipeline tables already published):",repr(exc))

# COMMAND ----------
# Validate unique IDs, alignment and nonempty outputs.
assert len(tables["news_clusters"])==manifest["documents"]
assert tables["news_clusters"].document_id.is_unique
assert tables["model_comparison"].selected.sum()==1
assert tables["topic_model_comparison"].selected.sum()==1
print("Completed run:",run)
