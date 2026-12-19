# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Inspect results, test retrieval, export private app bundle
# MAGIC Run after a successful pipeline. Use a specific run ID to reproduce a historical run.

# COMMAND ----------
from pathlib import Path
import sys,json,shutil,tempfile
repo=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"insightmind"/"search.py").exists()),None)
assert repo is not None
sys.path.insert(0,str(repo))
from insightmind.databricks_io import validate_catalog
from insightmind.search import SearchEngine

dbutils.widgets.text("catalog","insightmind")
dbutils.widgets.text("run_id","")
dbutils.widgets.text("query","artificial intelligence and technology")
dbutils.widgets.dropdown("export_private_bundle","false",["false","true"])
catalog=validate_catalog(dbutils.widgets.get("catalog"))
root=Path(f"/Volumes/{catalog}/features/artifacts/runs")
run_id=dbutils.widgets.get("run_id") or (root/"LATEST").read_text().strip()
assert "/" not in run_id and ".." not in run_id
run=root/run_id

# COMMAND ----------
engine=SearchEngine(run)
display(engine.search(dbutils.widgets.get("query"),10))
print("Retrieval backend:",engine.backend)

# COMMAND ----------
display(spark.table(f"{catalog}.gold.model_comparison"))
display(spark.table(f"{catalog}.gold.topic_model_comparison"))
display(spark.table(f"{catalog}.gold.topic_summaries").limit(30))
display(spark.table(f"{catalog}.gold.topic_trends"))

# COMMAND ----------
# This includes BBC text and trained artifacts. Download privately, never commit it to public GitHub.
if dbutils.widgets.get("export_private_bundle")=="true":
    with tempfile.TemporaryDirectory() as tmp:
        archive=shutil.make_archive(str(Path(tmp)/run_id),"zip",root_dir=run)
        destination=root.parent/f"{run_id}.zip"
        shutil.copyfile(archive,str(destination))
        print("Private bundle:",destination)
