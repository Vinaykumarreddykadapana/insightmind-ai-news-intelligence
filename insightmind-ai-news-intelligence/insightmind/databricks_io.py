"""Spark I/O kept separate from the local ML code. Import inside Databricks only."""
import re
import pandas as pd
import numpy as np

def validate_catalog(catalog):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",catalog):
        raise ValueError("Use a simple existing catalog name: letters, digits and underscores.")
    return catalog

def setup(spark,catalog):
    validate_catalog(catalog)
    # Existing catalogs should not require CREATE CATALOG grants.
    existing={r[0] for r in spark.sql("SHOW CATALOGS").collect()}
    if catalog not in existing:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS `{catalog}`")
    for schema in ["bronze","silver","features","gold","monitoring"]:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS `{catalog}`.bronze.raw_files")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS `{catalog}`.features.artifacts")

def ingest(spark,catalog,source_path,source_cap=20000):
    from pyspark.sql import functions as F
    catalog=validate_catalog(catalog)
    if not source_path.startswith("/Volumes/"):
        raise ValueError("Upload your BBC CSV to a Unity Catalog volume first.")
    raw=spark.read.options(header=True,multiLine=True,quote='"',escape='"',encoding="UTF-8").csv(source_path)
    raw=raw.toDF(*[c.strip().lower() for c in raw.columns])
    needed=["title","pubdate","guid","link","description"]
    if not set(needed)<=set(raw.columns):
        raise ValueError(f"Expected {needed}; got {raw.columns}")
    raw=raw.select(*needed)
    (raw.withColumn("ingested_at",F.current_timestamp()).write.format("delta").mode("overwrite")
     .option("overwriteSchema","true").saveAsTable(f"{catalog}.bronze.raw_news"))
    stored=spark.table(f"{catalog}.bronze.raw_news").select(*needed)
    total=stored.count()
    # Limit driver memory deterministically; actual corpus is recorded separately.
    fingerprint=F.sha2(F.concat_ws("||",*[F.coalesce(F.col(c),F.lit("")) for c in needed]),256)
    sample=stored.orderBy(fingerprint,*needed).limit(source_cap).toPandas()
    return sample,total

def write_table(spark,df,table):
    from pyspark.sql.types import StructType,StructField,LongType,DoubleType,BooleanType,TimestampType,StringType
    types=[]
    numeric_float={"similarity","topic_share","share_change_pp","js_distance","npmi","mean_npmi","topic_diversity","coverage",
        "noise_ratio","silhouette","davies_bouldin","calinski_harabasz","stability_ari","seconds","sample_fraction"}
    numeric_int={"document_count","month_total","topic_id","cluster_id","rank","row_id"}
    def infer(c):
        s=df[c]
        if pd.api.types.is_datetime64_any_dtype(s.dtype): return TimestampType()
        if pd.api.types.is_bool_dtype(s.dtype) or c.endswith("_flag") or c=="selected": return BooleanType()
        if c in numeric_int or pd.api.types.is_integer_dtype(s.dtype): return LongType()
        if c in numeric_float or pd.api.types.is_float_dtype(s.dtype): return DoubleType()
        return StringType()
    for c in df.columns: types.append(StructField(c,infer(c),True))
    def convert(v,dtype):
        if pd.isna(v): return None
        if isinstance(dtype,TimestampType):
            ts=pd.Timestamp(v)
            if ts.tzinfo is not None: ts=ts.tz_convert("UTC").tz_localize(None)
            return ts.to_pydatetime()
        if isinstance(dtype,BooleanType): return bool(v)
        if isinstance(dtype,LongType): return int(v)
        if isinstance(dtype,DoubleType): return float(v)
        return str(v)
    rows=[tuple(convert(v,t.dataType) for v,t in zip(row,types)) for row in df.itertuples(index=False,name=None)]
    frame=spark.createDataFrame(rows,schema=StructType(types))
    frame.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(table)

def publish(spark,catalog,tables,run_id,source_total,source_cap):
    catalog=validate_catalog(catalog)
    # Gold is a latest successful snapshot; each file run retains history separately.
    for name,df in tables.items():
        schema=("silver" if name in {"cleaned_news","duplicate_news"} else
                "features" if name=="experiment_documents" else
                "monitoring" if name in {"data_quality_metrics","topic_drift"} else "gold")
        frame=df.copy()
        if name=="data_quality_metrics":
            frame["bronze_total_rows"]=source_total
            frame["source_cap"]=source_cap
            frame["bronze_coverage"]=len(tables["cleaned_news"])/max(1,source_total)
        frame["run_id"]=run_id
        write_table(spark,frame,f"{catalog}.{schema}.{name}")
