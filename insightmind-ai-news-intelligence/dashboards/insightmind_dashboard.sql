-- Databricks SQL dashboard datasets (run each query separately).
-- Replace insightmind with your catalog. Gold tables are latest snapshots.

-- overview
SELECT COUNT(*) AS analysed_documents,
       COUNT(DISTINCT CASE WHEN cluster_id >= 0 THEN cluster_id END) AS clusters,
       COUNT(DISTINCT CASE WHEN topic_id >= 0 THEN topic_id END) AS topics,
       SUM(CASE WHEN isolation_forest_flag THEN 1 ELSE 0 END) AS unusual_documents,
       (SELECT COUNT(*) FROM insightmind.gold.semantic_duplicates) AS near_duplicate_pairs
FROM insightmind.gold.news_clusters;

-- topics: bar
SELECT n.topic_id,
       COALESCE(k.keywords, 'Unassigned') AS keywords,
       COUNT(*) AS document_count
FROM insightmind.gold.news_clusters n
LEFT JOIN insightmind.gold.topic_keywords k
  ON k.topic_id=n.topic_id AND k.model IN (
    SELECT model FROM insightmind.gold.topic_model_comparison WHERE selected=true
  )
GROUP BY n.topic_id,k.keywords ORDER BY document_count DESC;

-- semantic map: scatter x/y, topic_id color
SELECT document_id,title,topic_id,projection_x,projection_y,cluster_id
FROM insightmind.gold.news_clusters;

-- temporal share: line, topic_id color; ratio includes unassigned
SELECT publication_month,topic_id,document_count,topic_share*100 AS share_pct,share_change_pp
FROM insightmind.gold.topic_trends ORDER BY publication_month,topic_id;

-- model benchmarking: bar/table
SELECT model,algorithm,representation,silhouette,davies_bouldin,calinski_harabasz,
       coverage,noise_ratio,stability_ari,seconds,selected
FROM insightmind.gold.model_comparison ORDER BY selected DESC,silhouette DESC NULLS LAST;

-- topic model comparison
SELECT * FROM insightmind.gold.topic_model_comparison;

-- representative examples
SELECT * FROM insightmind.gold.topic_summaries ORDER BY topic_id,rank;

-- anomalies
SELECT title,description,link,topic_id,isolation_forest_score,lof_flag,one_class_svm_flag
FROM insightmind.gold.news_clusters WHERE isolation_forest_flag
ORDER BY isolation_forest_score DESC;

-- candidates, not verified duplicates
SELECT d.similarity,a.title AS title_1,b.title AS title_2,a.link AS link_1,b.link AS link_2
FROM insightmind.gold.semantic_duplicates d
JOIN insightmind.gold.news_clusters a ON d.document_id_1=a.document_id
JOIN insightmind.gold.news_clusters b ON d.document_id_2=b.document_id ORDER BY similarity DESC;

-- data quality
SELECT * FROM insightmind.monitoring.data_quality_metrics;

-- distribution drift
SELECT * FROM insightmind.monitoring.topic_drift ORDER BY publication_month;
