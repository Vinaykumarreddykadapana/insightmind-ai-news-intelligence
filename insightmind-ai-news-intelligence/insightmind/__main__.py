import argparse
import pandas as pd
from .pipeline import Config,run_pipeline

def main():
    p=argparse.ArgumentParser(description="Run InsightMind on a BBC RSS CSV.")
    p.add_argument("--csv",required=True)
    p.add_argument("--output",default="outputs")
    p.add_argument("--max-documents",type=int,default=3000)
    p.add_argument("--advanced",action="store_true")
    p.add_argument("--embedding-model",default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--no-tsne",action="store_true")
    p.add_argument("--duplicate-threshold",type=float,default=0.90)
    a=p.parse_args()
    raw=pd.read_csv(a.csv,dtype=str,keep_default_na=False)
    run,_,manifest=run_pipeline(raw,a.output,Config(max_documents=a.max_documents,advanced=a.advanced,
        embedding_model=a.embedding_model,tsne=not a.no_tsne,duplicate_threshold=a.duplicate_threshold))
    print("Completed:",run)
    print("Search backend:",manifest["search_backend"])

if __name__=="__main__":
    main()
