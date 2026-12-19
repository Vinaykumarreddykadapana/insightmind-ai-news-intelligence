import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from insightmind.data import preprocess
from insightmind.pipeline import Config, run_pipeline
from insightmind.search import SearchEngine
from insightmind.intelligence import trends

FIXTURE=Path(__file__).resolve().parents[1]/"examples/synthetic_news.csv"

class TestPipeline(unittest.TestCase):
    def test_preprocess(self):
        raw=pd.read_csv(FIXTURE)
        cleaned,duplicates,quality=preprocess(raw)
        self.assertEqual(len(cleaned),90)
        self.assertEqual(len(duplicates),1)
        self.assertEqual(quality["invalid_text_rows"],1)
        self.assertTrue(cleaned.document_id.is_unique)
        self.assertEqual(quality["invalid_dates"],0)
    def test_bad_schema(self):
        with self.assertRaises(ValueError): preprocess(pd.DataFrame({"heading":["hello"]}))
    def test_trend_denominator(self):
        df=pd.DataFrame({"publication_month":["2025-01"]*12+["2025-02"]*12})
        table,drift=trends(df,np.array([0]*6+[-1]*6+[0]*9+[-1]*3))
        self.assertTrue(np.allclose(table.groupby("publication_month").topic_share.sum(),1))
        self.assertEqual(len(drift),1)
        self.assertAlmostEqual(table.query("publication_month=='2025-02' and topic_id==0").share_change_pp.iloc[0],25.0)
    def test_baseline_integration(self):
        raw=pd.read_csv(FIXTURE)
        with tempfile.TemporaryDirectory() as dest:
            run,tables,manifest=run_pipeline(raw,dest,Config(max_documents=70,tsne=False))
            self.assertEqual(manifest["documents"],70)
            self.assertEqual(len(tables["news_clusters"]),70)
            self.assertEqual(tables["news_clusters"].document_id.nunique(),70)
            self.assertTrue(tables["model_comparison"].selected.sum()==1)
            self.assertTrue(tables["topic_model_comparison"].selected.sum()==1)
            self.assertEqual(len(tables["cluster_assignments"]),70)
            self.assertTrue((run/"manifest.json").is_file())
            self.assertEqual((Path(dest)/"LATEST").read_text(),run.name)
            engine=SearchEngine(run)
            result=engine.search("artificial intelligence software",5)
            self.assertGreater(len(result),0)
            self.assertIn("Technology",result.iloc[0].title)
            self.assertTrue(engine.search("zzzzxxnotvocab").empty)
            self.assertTrue(np.allclose(tables["topic_trends"].groupby("publication_month").topic_share.sum(),1))

if __name__=="__main__": unittest.main()
