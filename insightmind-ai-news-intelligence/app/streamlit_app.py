"""Private artifact-backed app. Run from the repository root."""
import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import plotly.express as px
from insightmind.search import SearchEngine

st.set_page_config(page_title="InsightMind AI",page_icon="🧠",layout="wide")
st.title("InsightMind AI")
st.caption("Semantic news intelligence · Unsupervised learning")
with st.sidebar:
    st.header("Knowledge base")
    root=st.text_input("Run directory or outputs folder",os.environ.get("INSIGHTMIND_RUN","outputs"))
    path=Path(root).expanduser()
    if (path/"LATEST").exists(): path=path/(path/"LATEST").read_text().strip()
    st.caption("Use a private exported run. Load only artifacts you created; joblib files are executable on load.")
    page=st.radio("Explore",["Overview","Search","Topic explorer","Trends","Anomalies & duplicates","Model comparison"])
if not (path/"manifest.json").exists():
    st.info("Run the pipeline first. Enter the extracted run directory (the folder containing manifest.json).")
    st.stop()
@st.cache_data
def read_table(path,name):
    return pd.read_csv(Path(path)/"tables"/f"{name}.csv")
@st.cache_resource
def get_engine(path):
    return SearchEngine(path)
manifest=json.loads((path/"manifest.json").read_text())
news=read_table(str(path),"news_clusters")
keywords=read_table(str(path),"topic_keywords")
selected=manifest["selected_topic_model"]
labels=keywords[keywords.model==selected]
topic_names={int(r.topic_id):r.keywords for r in labels.itertuples()}
topic_names[-1]="Unassigned"
news["topic_label"]=news.topic_id.map(topic_names).fillna(news.topic_id.astype(str))
with st.sidebar:
    st.caption(f"Run: {manifest['run_id']}")
    st.caption(f"Search: {manifest['search_backend']}")
    st.caption(f"Topics: {selected}")
if page=="Overview":
    a,b,c,d=st.columns(4)
    a.metric("Documents",len(news)); b.metric("Topics",news.query("topic_id >= 0").topic_id.nunique())
    c.metric("Clusters",news.query("cluster_id >= 0").cluster_id.nunique())
    d.metric("Outliers",int(news.isolation_forest_flag.sum()))
    st.caption(f"Analysis covers {len(news):,} sampled documents out of {manifest['available_cleaned_documents']:,} eligible driver-corpus records.")
    left,right=st.columns([1,1])
    counts=news.groupby("topic_label").size().reset_index(name="documents").sort_values("documents",ascending=False).head(18)
    left.plotly_chart(px.bar(counts,x="documents",y="topic_label",orientation="h",title="Largest discovered topics"),use_container_width=True)
    right.plotly_chart(px.scatter(news,x="projection_x",y="projection_y",color="topic_id",hover_name="title",title=f"{manifest['projection']} document projection"),use_container_width=True)
    st.dataframe(read_table(str(path),"data_quality_metrics"),use_container_width=True)
elif page=="Search":
    st.subheader("Search the collection")
    if manifest["search_backend"]=="tfidf": st.info("Baseline retrieval uses TF-IDF keyword similarity. Enable advanced mode for contextual transformer retrieval.")
    with st.form("search"):
        query=st.text_input("Search query",placeholder="Artificial intelligence and employment")
        k=st.slider("Results",3,20,8)
        submitted=st.form_submit_button("Search")
    if submitted:
        results=get_engine(str(path)).search(query,k)
        if results.empty: st.info("No positive-similarity matches in the indexed corpus.")
        for row in results.itertuples():
            st.markdown("**"+str(row.title)+"**")
            st.write(row.description)
            st.caption(f"Cosine similarity {row.similarity:.3f} · {row.publication_month} · Topic {row.topic_id}")
            if str(row.link).startswith(("https://","http://")): st.link_button("Read original",row.link)
            st.divider()
elif page=="Topic explorer":
    st.subheader("Discovered themes")
    options=sorted(news.topic_id.unique())
    t=st.selectbox("Topic",options,format_func=lambda v:f"{v}: {topic_names.get(v,'Unknown')}")
    st.metric("Documents",int((news.topic_id==t).sum()))
    summaries=read_table(str(path),"topic_summaries")
    st.write("Representative headlines and extracts")
    st.dataframe(summaries[summaries.topic_id==t][["rank","representative_title","representative_description","link"]],hide_index=True,use_container_width=True)
    st.dataframe(news[news.topic_id==t][["title","description","publication_month","link"]],hide_index=True,use_container_width=True)
elif page=="Trends":
    st.subheader("Monthly topic share")
    data=read_table(str(path),"topic_trends")
    st.caption("Shares include unassigned documents. Missing months and months with too few records are not treated as zero growth; trends describe this sampled archive.")
    if data.empty: st.info("No valid publication dates.")
    else:
        data["topic"]=data.topic_id.map(topic_names).fillna(data.topic_id.astype(str))
        data["share_pct"]=100*data.topic_share
        st.plotly_chart(px.line(data,x="publication_month",y="share_pct",color="topic",markers=True,labels={"share_pct":"Share (%)"}),use_container_width=True)
        st.dataframe(data.sort_values(["publication_month","share_change_pp"],ascending=[False,False]),use_container_width=True)
        st.subheader("Distribution drift")
        st.dataframe(read_table(str(path),"topic_drift"),use_container_width=True)
elif page=="Anomalies & duplicates":
    st.subheader("Unusual articles")
    st.caption("Flags are unsupervised review candidates, not evidence of misinformation or fraud.")
    model=st.selectbox("Detector",["isolation_forest","lof","one_class_svm"])
    candidates=news[news[model+"_flag"]].sort_values(model+"_score",ascending=False)
    st.dataframe(candidates[["title","description","link",model+"_score"]],use_container_width=True,hide_index=True)
    st.subheader("Near-duplicate candidates")
    pairs=read_table(str(path),"semantic_duplicates")
    title_lookup=news.set_index("document_id").title
    if not pairs.empty:
        pairs=pairs.assign(title_1=pairs.document_id_1.map(title_lookup),title_2=pairs.document_id_2.map(title_lookup))
        st.dataframe(pairs[["title_1","title_2","similarity"]].sort_values("similarity",ascending=False),use_container_width=True,hide_index=True)
    else: st.info("No candidates at the configured similarity threshold.")
    st.subheader("Exact duplicates excluded before training")
    st.dataframe(read_table(str(path),"duplicate_news"),use_container_width=True,hide_index=True)
else:
    st.subheader("Clustering benchmark")
    st.caption("Common-space silhouette excludes noise; review coverage and stability before selecting a model.")
    comparisons=read_table(str(path),"model_comparison")
    st.plotly_chart(px.scatter(comparisons,x="coverage",y="silhouette",color="algorithm",hover_name="model",title="Quality versus coverage"),use_container_width=True)
    st.dataframe(comparisons.sort_values("silhouette",ascending=False),use_container_width=True,hide_index=True)
    st.subheader("Topic model comparison")
    st.dataframe(read_table(str(path),"topic_model_comparison"),use_container_width=True,hide_index=True)
