# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Unity Catalog setup
# MAGIC Use the default widget, or enter a writable catalog if custom catalog creation is restricted.

# COMMAND ----------
import os,sys
from pathlib import Path
repo=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"insightmind"/"databricks_io.py").exists()),None)
assert repo is not None, "Open this source notebook inside the imported Git folder."
sys.path.insert(0,str(repo))
from insightmind.databricks_io import setup

dbutils.widgets.text("catalog","insightmind")
catalog=dbutils.widgets.get("catalog")
setup(spark,catalog)
display(spark.sql(f"SHOW SCHEMAS IN {catalog}"))

# COMMAND ----------
# MAGIC %md
# MAGIC Upload the downloaded (unzipped) BBC RSS CSV to:
# MAGIC `/Volumes/<catalog>/bronze/raw_files/bbc_news.csv`.
# MAGIC Do not upload copyrighted source content to a public GitHub repository.

# COMMAND ----------
display(dbutils.fs.ls(f"/Volumes/{catalog}/bronze/raw_files"))
