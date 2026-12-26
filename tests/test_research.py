from html.parser import HTMLParser
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from experiment import load_data, split_data, FEATURES, NUMERIC, preprocessor

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values=[]
        self.ids=set()
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if "id" in attrs: self.ids.add(attrs["id"])
        for key in ("href","src"):
            if key in attrs: self.values.append(attrs[key])

class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_data()
        cls.train,cls.val,cls.test=split_data(cls.df)
        cls.s=json.loads((ROOT/"results/summary.json").read_text())

    def test_original_data(self):
        self.assertEqual(self.df.shape,(731,16))
        self.assertEqual(str(self.df.dteday.min().date()),"2011-01-01")
        self.assertEqual(str(self.df.dteday.max().date()),"2012-12-31")
        self.assertEqual(self.df.dteday.nunique(),731)
        self.assertTrue((self.df.cnt==self.df.casual+self.df.registered).all())

    def test_temporal_split_and_excluded_features(self):
        self.assertEqual(tuple(map(len,(self.train,self.val,self.test))),(438,146,147))
        self.assertLess(self.train.dteday.max(),self.val.dteday.min())
        self.assertLess(self.val.dteday.max(),self.test.dteday.min())
        self.assertFalse(set(FEATURES)&{"cnt","casual","registered","instant","dteday"})

    def test_preprocessor_train_only_and_pca(self):
        prep=preprocessor().fit(self.train[FEATURES])
        np.testing.assert_allclose(prep.named_transformers_["numeric"].mean_,self.train[NUMERIC].mean())
        reduced=preprocessor(2).fit(self.train[FEATURES])
        self.assertEqual(reduced.named_transformers_["numeric"].named_steps["pca"].n_components_,2)
        self.assertEqual(len(reduced.transform(self.val[FEATURES])),146)

    def test_validation_only_winner_and_metric_accuracy(self):
        models=self.s["models"]
        self.assertEqual(self.s["champion"],min(models,key=lambda x:x["validation"]["rmse"])["model"])
        pred=pd.read_csv(ROOT/"results/test_predictions.csv")
        self.assertEqual(len(pred),147)
        np.testing.assert_allclose(pred.actual,self.test.cnt)
        for r in models:
            self.assertAlmostEqual(root_mean_squared_error(pred.actual,pred[r["model"]]),r["test"]["rmse"],places=7)
        self.assertEqual(sum(x["count"] for x in self.s["clustering"]["profiles"]),438)

    def test_pages_and_figures(self):
        for name in ("index","proposal","midterm","final","reproduce"):
            path=ROOT/"docs"/f"{name}.html"
            parser=Links()
            parser.feed(path.read_text())
            self.assertIn("main",parser.ids)
            for ref in parser.values:
                if ref.startswith(("https://","http://","mailto:")): continue
                target,sep,anchor=ref.partition("#")
                dest=(path.parent/target).resolve() if target else path
                self.assertTrue(dest.exists(),f"broken {path.name}: {ref}")
                if anchor and dest.suffix==".html":
                    sub=Links(); sub.feed(dest.read_text())
                    self.assertIn(anchor,sub.ids)
        self.assertTrue((ROOT/"docs/.nojekyll").exists())

    def test_notebook_syntax(self):
        notebook=json.loads((ROOT/"notebooks/bike_sharing_research.ipynb").read_text())
        self.assertEqual(notebook["nbformat"],4)
        for i,c in enumerate(notebook["cells"]):
            if c["cell_type"]=="code":
                compile("".join(c["source"]),f"cell {i}","exec")

if __name__=="__main__":
    unittest.main()
