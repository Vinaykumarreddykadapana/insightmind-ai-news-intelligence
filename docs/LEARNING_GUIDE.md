# Learning and interview guide

Follow the modules in order: data.py, features.py, clustering.py, topics.py, intelligence.py, search.py, pipeline.py. Each method operates on the same deterministic experiment sample.

| Concept | Implementation | Hands-on exercise |
|---|---|---|
| Text normalisation and stop words | data.tokenize | Compare vocabulary size before/after adding generic news terms. Preserve names and negation in transformer input. |
| Count matrix and n-grams | CountVectorizer | Compare unigrams and bigrams. Inspect sparse shape and most frequent columns. |
| TF-IDF | TfidfVectorizer | Explain why rare terms receive more weight; contrast lexical with contextual search. |
| Word2Vec | CBOW / Skip-gram in advanced features | Inspect nearest words via model.wv.most_similar. Explain mean pooling's loss of order. |
| SVD | TruncatedSVD | Change to 32/64/128 components, inspect explained_variance_ratio_. |
| PCA | PCA | Discuss centering and variance; compare this with sparse SVD. |
| UMAP and t-SNE | advanced UMAP, optional t-SNE | Compare projections across seeds; projections can distort global distances. |
| K-Means | fixed range of k | Plot silhouette versus k per representation and discuss inertia and stability. |
| Hierarchical | average-link agglomeration | Compare average, complete and single linkage on a small subset. |
| Density clustering | DBSCAN, HDBSCAN, OPTICS | Change min_samples and min_cluster_size; inspect noise/coverage tradeoffs. |
| GMM | GaussianMixture | Explain soft membership and EM's E/M steps; compare diagonal and full covariance. |
| LDA | Count matrix | Compare topic distributions for a mixed story; perplexity is not topic coherence. |
| NMF | TF-IDF matrix | Explain nonnegative factorisation and mixed topic weights. |
| BERTopic | embeddings + UMAP + HDBSCAN + c-TF-IDF | Inspect representative docs and unassigned stories. |
| Anomalies | Isolation Forest, LOF, One-Class SVM | Compare flag overlaps, inspect outliers manually; contamination is assumed, not a true error rate. |
| Duplicate detection | NearestNeighbors / FAISS | Label 30 candidate pairs, adjust threshold; measure candidate precision. |
| Retrieval | exact cosine | Write 10 queries, manually mark relevant docs; compute Precision@5 and MRR. |
| Trends | monthly count/share and drift | Explain denominator effects, sampling, missing months and topic ID changes on retraining. |

## Evaluation protocol

No categories are present in the specified RSS dataset. Do not report supervised accuracy, F1, ARI vs true labels, or claim state-of-the-art results. The implemented ARI is K-Means seed stability only. Internal silhouette uses the common reference representation; noise points are excluded, so report coverage alongside it. Davies-Bouldin and Calinski-Harabasz use Euclidean distance. Candidate selection uses silhouette minus a noise penalty with minimum 50% coverage; it is a heuristic. The baseline topic default is NMF. Advanced BERTopic is chosen if it has at least two topics and 50% assigned coverage, not because it necessarily wins on coherence.

NPMI uses document co-occurrences (pairwise PMI normalised by negative log joint probability; absent pairs get -1). Topic diversity is unique words / total top words. BERTopic evaluates surface words; NMF/LDA evaluate their preprocessed vocabulary, so NPMI is diagnostic rather than a strict identical-preprocessing comparison. Manually inspect a representative sample of topics before using any operational labels. A headline/description extract is not an abstractive summary, and an unusual topic does not imply unreliable news.
