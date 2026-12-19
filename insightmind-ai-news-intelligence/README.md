# InsightMind AI
### Semantic News Intelligence & Unsupervised Knowledge Discovery

An original, GitHub-ready Python and Databricks Free Edition project that discovers topics in unlabeled BBC News RSS headlines and descriptions. It implements a complete CPU baseline and an optional modern NLP pipeline. No external LLM API, GPU, paid cloud subscription or labelled training set is required for the baseline.

**Dataset:** [BBC News RSS (gpreda, Kaggle)](https://www.kaggle.com/datasets/gpreda/bbc-news). The version is updated over time and contains `title`, `pubDate`, `guid`, `link`, `description`, not the older labelled 2,225-article dataset. It does not contain full article bodies. BBC retains ownership of the content; obtain it yourself and keep it, derived text exports and model files private unless you have redistribution rights. This repository's MIT license applies to original code and synthetic examples, not BBC content or third-party pretrained models.

## Architecture

```mermaid
flowchart TD
    A[BBC RSS CSV in Unity Catalog Volume] --> B[Bronze Delta: all raw rows]
    B --> C[Bounded reproducible corpus]
    C --> D[Silver: normalize, date parse, deduplicate]
    D --> E[Fixed experimental sample + document ID mapping]
    E --> F[BoW / TF-IDF / SVD]
    E --> G[Optional Word2Vec / transformer / UMAP]
    F --> H[Clustering + evaluation]
    G --> H
    F --> I[LDA + NMF]
    G --> IA[Optional BERTopic]
    H --> J[Outliers, duplicate candidates, search]
    I --> K[Topic keywords, extracts, trends and drift]
    IA --> K
    J --> L[Gold Delta + versioned model artifacts]
    K --> L
    L --> M[SQL Dashboard]
    L --> N[Private Streamlit app]
    L --> O[Optional MLflow metrics]
```

## Start here — run on Databricks Free Edition

Databricks Free Edition is serverless-only, quota-limited and may restrict networking, installs or availability of some services. See [official limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations). Start with 1,000 or 3,000 documents and CPU baseline. The pipeline supports up to 5,000 experiment documents to limit quadratic clustering cost. No Vector Search endpoint or serving resource is needed.

### 1. Put the repository on GitHub

1. Extract the project ZIP on your computer and open the folder `insightmind-ai-news-intelligence` in VS Code.
2. Create an **empty repository** named `insightmind-ai-news-intelligence` on your GitHub account. Do not initialize it with a README.
3. In VS Code's terminal, run the following. Replace YOUR_USERNAME with your actual GitHub username:

```bash
git init
git add .
git commit -m "Initial InsightMind AI pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/insightmind-ai-news-intelligence.git
git push -u origin main
```

If you prefer private development, create a private repository. Do not commit your CSV, tokens, model binaries or generated artifact folder. The included .gitignore helps, but inspect `git status` before committing.

### 2. Bring code into Databricks

In your Databricks Free Edition workspace, choose **Workspace → Create → Git folder** (UI labels may vary). Enter your GitHub repo URL, select GitHub and any required account connection. For a private repo, configure Git credentials using the workspace's supported connection flow, not hardcoded tokens. Open the imported folder and its `notebooks` directory.

The three `.py` files contain Databricks source-notebook markers and will be recognized as source notebooks when imported/synced. Keep the repository layout intact, because notebooks load modules from the repo root. See [workspace module imports](https://docs.databricks.com/aws/en/ldp/import-workspace-files). If Git folders are unavailable, import the notebook source files and the `insightmind` package to an equivalent Workspace folder structure, or run the local CLI in VS Code.

### 3. Create catalog and volume

Open `notebooks/00_setup`, connect to serverless compute, choose the `catalog` widget (default `insightmind`) and Run All. If you cannot create a new catalog, choose a writable catalog that already exists and re-run setup.

The notebook creates schemas bronze, silver, features, gold, monitoring plus volumes:

| Volume | Purpose |
|---|---|
| /Volumes/insightmind/bronze/raw_files | Input CSV |
| /Volumes/insightmind/features/artifacts | Versioned output runs and private app exports |

The empty-input volume listing is expected before upload.

### 4. Download and upload data

Download the selected [Kaggle dataset](https://www.kaggle.com/datasets/gpreda/bbc-news), unzip it and locate the CSV (rename to `bbc_news.csv` if required). Navigate to Catalog → your catalog → bronze → raw_files → Upload to this volume.

Expected path:

```text
/Volumes/insightmind/bronze/raw_files/bbc_news.csv
```

If using a different catalog/filename, set the corresponding widget in the pipeline notebook. The source does not download Kaggle data automatically, eliminating account credential and download issues.

### 5. Check Python packages

Open `notebooks/01_run_pipeline`. Run the imports. Baseline requires Python 3.10+, pandas 2.1+, sklearn 1.3+ and the libraries in requirements.txt. If imports fail or your runtime version is older, add the following notebook cell at the top, run it, then restart Python before executing notebook imports.

```python
%pip install "numpy>=1.26,<3" "pandas>=2.1,<3" "scipy>=1.11,<2" "scikit-learn>=1.3,<2" "joblib>=1.3,<2" "threadpoolctl>=3.2,<4"
```

Next cell:

```python
dbutils.library.restartPython()
```

Packages are scoped to your notebook/compute environment. On serverless, saved notebook environments and restored jobs may need the same requirements configured. Do not blindly upgrade dependencies that are already compatible.

### 6. Run all phases

In `01_run_pipeline`, set:

| Widget | Recommended first run |
|---|---|
| catalog | insightmind (or your writable catalog) |
| source_path | empty for default volume path |
| source_cap | 20000 |
| max_documents | 1000 (then 3000) |
| advanced | false |
| tsne | true; false for a faster run |
| mlflow_tracking | false initially |

Click **Run All**. The complete input CSV is stored in Bronze. The deterministic hash-ordered driver corpus is capped before pandas collection, then cleaned and sampled reproducibly. The Gold tables describe the experiment sample, not necessarily all BBC RSS posts. Dates and exact duplicates are tracked at driver-corpus scope. Check monitoring.data_quality_metrics for the coverage. No labels are fabricated.

The optional MLflow switch logs selected-model metrics plus benchmark and manifest CSV/JSON artifacts into your workspace experiment. Set the experiment to a writable workspace location. Tracking errors are printed separately from completed table publication. This is experiment tracking and filesystem model persistence, not managed model serving.

### 7. Enable the advanced NLP stack

Start with a successful baseline. On **01_run_pipeline**, add a package cell (or configure notebook environment dependencies):

```python
%pip install "sentence-transformers>=3,<6" "gensim>=4.3.3,<5" "umap-learn>=0.5.6,<0.6" "hdbscan>=0.8.38,<0.9" "bertopic>=0.16,<0.18" "faiss-cpu>=1.8,<2"
```

Restart Python. Set `advanced=true`, `max_documents=1000` and optionally `tsne=false`. Run All. This trains CBOW and Skip-gram, downloads/loads the CPU MiniLM model, computes fixed 384-dimensional normalized embeddings, performs UMAP, trains BERTopic, benchmarks K-Means for all representations and uses a FAISS index for duplicate candidates. The advanced search engine uses exact transformer cosine search.

If Hugging Face downloads are blocked, download the pretrained model yourself on a trusted machine using its official model card ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) and save it in a Unity Catalog volume; set `embedding_model` to that folder path. Do not commit the model to GitHub. If pip installation fails, remain in baseline mode. The advanced dependencies and Databricks execution have not been integration-tested here; workspace package versions, permissions and networking may require adjustment.

### 8. Inspect the actual tables

Run `notebooks/02_explore_and_export` and use the query widget. For transformer runs, this notebook also needs `sentence-transformers` installed. It reads the persisted selected run and displays real retrieval results and SQL tables. TF-IDF baseline retrieval is lexical, not transformer-semantic. The advanced backend provides contextual similarity.

Example SQL (replace catalog as necessary):

```sql
SELECT * FROM insightmind.gold.model_comparison
ORDER BY selected DESC, silhouette DESC;
```

| Table (catalog prefix omitted) | Contents |
|---|---|
| bronze.raw_news | Complete CSV snapshot |
| silver.cleaned_news | Eligible cleaned records from bounded driver corpus |
| silver.duplicate_news | Exact duplicate records, survivors and reasons |
| features.experiment_documents | Selected corpus, IDs, row mapping, model assignments |
| gold.news_clusters | Latest assignment, topic, projection, and anomaly flags |
| gold.cluster_assignments | All clustering labels by document |
| gold.model_comparison | Cluster quality, coverage, stability, duration |
| gold.topic_assignments | LDA/NMF/optional BERTopic assignments |
| gold.topic_keywords | Top terms and per-topic coherence |
| gold.topic_model_comparison | Topic coherence, diversity and coverage |
| gold.topic_summaries | Representative original extracts, not generated text |
| gold.topic_trends | Observed monthly topic share and change |
| gold.anomalous_news | Anomaly detector scores and flags |
| gold.semantic_duplicates | Similarity-based candidate pairs |
| monitoring.data_quality_metrics | Input counts, quality and sample coverage |
| monitoring.topic_drift | Adjacent-month topic distribution distance |

### 9. Build the SQL dashboard

Open **SQL → Dashboards → Create dashboard**. Title it **InsightMind AI – Global News Intelligence**.

Use `dashboards/insightmind_dashboard.sql`. Each commented query is a separate dashboard dataset; paste each query into a new dataset, then build visuals:

- Overview: counters for documents, topics, anomalies, candidate pairs.
- Topic explorer: horizontal bar with discovered keywords and document count.
- Semantic map: scatter plot using projection_x/y, colored by topic_id.
- Trends: line chart of share_pct across publication_month, split by topic_id.
- Benchmarks: comparison table; silhouette vs coverage scatter if supported.
- Review: representative article extracts, anomaly and candidate duplicate tables.

This repository ships dashboard SQL and setup instructions, not a deployed dashboard object. Build the visuals in your workspace.

### 10. Run the Streamlit application

In `02_explore_and_export`, set `export_private_bundle=true`. The last cell writes a ZIP in your artifacts volume. Download your run ZIP privately and extract it into a folder such as `outputs/my-run/` (directly containing manifest.json).

On your computer, using VS Code terminal from the repo root:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
# Transformer runs also require: python -m pip install sentence-transformers
streamlit run app/streamlit_app.py
```

Enter the run directory in the sidebar. The app shows actual counts, topic keywords, a document projection, query retrieval, trends, candidate anomalies and duplicates, and benchmark results. It does not need a live Databricks connection; it uses a private exported run. The artifact bundle must stay private and should never be added to GitHub. The app is not a hosted public service and will stop when your local process stops. Deploy to Databricks Apps only if your workspace supports it and appropriate resource permissions are configured.

### 11. Schedule the Databricks Job

Open **Jobs & Pipelines → Create Job**. Name: `InsightMind_BBC_News_Pipeline`.

- Add one notebook task, `run_insightmind`, selecting `notebooks/01_run_pipeline` in the imported Git folder.
- Use serverless compute with the compatible notebook environment. Enter the widget parameters above as task parameters.
- Use a manual trigger first; then optionally a daily/weekly schedule within Free Edition quotas.
- Configure no concurrent runs (max concurrent runs = 1), because tables represent the latest snapshot.
- Update the CSV in the volume before the next run to refresh the archive. This is a reproducible snapshot batch pipeline, not automatic BBC scraping or append-only ingestion.

Each run trains on a newly sampled corpus, writes an independent run directory with manifest and artifacts, and overwrites the latest Delta table snapshots. The notebook verifies outputs. It is not a transaction across all Delta tables; for stronger production behavior, publish versioned tables and switch a run pointer only after every table validates. Topic IDs may change on retraining—do not compare the same numeric topic across separate runs without aligning topics. Drift here compares months *within a single model run*.

## Fully offline local CPU smoke test

The included synthetic CSV is original fictional demonstration data; no BBC text is included. It verifies the real pipeline, not just UI placeholders.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m insightmind --csv examples/synthetic_news.csv --output outputs --max-documents 90 --no-tsne
python -m pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```

Use your privately downloaded CSV for a real local baseline:

```bash
python -m insightmind --csv data/bbc_news.csv --output outputs --max-documents 3000
```

For local advanced mode install requirements-advanced.txt, then append `--advanced` to the CLI command. `--embedding-model` may be a downloaded model directory.

## Code organization

```text
insightmind/
  data.py           Validation, normalization, stable IDs, dates, dedup
  features.py       Sparse NLP, SVD, PCA, optional t-SNE/Word2Vec/UMAP/transformer
  clustering.py     Seven cluster algorithms, K-Means tuning, coverage, stability
  topics.py         LDA, NMF, optional BERTopic, NPMI and diversity
  intelligence.py   Anomaly detection, duplicates, representative extracts, trends/drift
  search.py         Aligned artifact loading and query retrieval
  pipeline.py       Versioned workflow, manifest and optional MLflow
  databricks_io.py   Spark, Unity Catalog and Delta snapshot I/O
notebooks/          Import-ready Databricks setup, pipeline, validation/export notebooks
dashboards/         SQL datasets for dashboard
app/                Streamlit
examples/           Original synthetic input and generator (not BBC content)
tests/              Unit and full baseline integration tests
docs/               Algorithm learning guide
.github/workflows/  CI for the baseline
```

## Evaluation and honest portfolio reporting

- Baseline supports TF-IDF/SVD, PCA, t-SNE, all seven clustering algorithms, LDA, NMF, NPMI/diversity, three anomaly detectors, exact and threshold-based duplicate candidate discovery (exact brute-force top-k neighbors), lexical search, trend analysis, and saved artifacts. Advanced mode adds Word2Vec, pretrained contextual embeddings, UMAP, BERTopic, and FAISS.
- No supervised label metrics or accuracy claim. K-Means repeat-seed ARI is a stability measure only. Models use a common embedding reference for silhouette, with explicit coverage/noise; DB/CH use Euclidean distance. See [learning guide](docs/LEARNING_GUIDE.md).
- Near-duplicates are candidate pairs from top-k neighbours, not guaranteed exhaustive. Outliers are not necessarily misinformation. Topic summaries are representative input extracts, not generated conclusions.
- The source CSV changes over time; resulting topics and metrics will differ. The manifest records sample content fingerprint, config and core software versions. It is not a complete dependency lock.
- Baseline integration tests were executed successfully on the original 90-document fixture using sklearn 1.8.0, pandas 2.2.3 and Python 3.12. The real BBC CSV, optional advanced stack, Streamlit rendering and Databricks serverless execution require verification in your environment.

### Resume entry (use after implementation)

**InsightMind AI – Semantic News Intelligence & Unsupervised Knowledge Discovery**  
Python · Databricks · PySpark · Delta Lake · scikit-learn · NLP · MLflow · Streamlit

- Designed a medallion lakehouse pipeline processing BBC RSS headlines and descriptions, with deterministic sampling, data validation and versioned model artifacts.
- Benchmarked seven clustering methods, comparing sparse NLP and contextual transformer representations (when advanced mode is completed) with cluster quality, stability and coverage metrics.
- Developed topic discovery, document retrieval, near-duplicate review, anomaly detection and monthly topic trend analysis; integrated results into a Databricks SQL dashboard and private Streamlit app.

Add actual document count, topic count, runtime and measured metrics only after running your own dataset.

## Attribution

Original project code: MIT. Dataset and third-party model contents have their own terms. No raw BBC articles or labels are redistributed in this repository.
