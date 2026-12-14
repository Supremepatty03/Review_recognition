import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.data import clean_frames
from src.embeddings import split_tokens,aggregate
from src.evaluation import evaluate,plots


class PipelineTests(unittest.TestCase):
    def test_strategies(self):
        ids=list(range(13))
        self.assertEqual(split_tokens(ids,'truncation',5,10),[ids[:5]])
        self.assertEqual(split_tokens(ids,'full_context',5,10),[ids[:10]])
        self.assertEqual(split_tokens(ids,'chunking',5,10),[ids[:5],ids[5:10],ids[10:]])
        self.assertEqual(split_tokens([],'chunking',5,10),[[]])

    def test_average(self):
        x=aggregate(np.array([[1.,0.],[0.,1.],[0.,1.]],dtype=np.float32),np.array([0,0,1]),2)
        np.testing.assert_allclose(x,[[2**-.5,2**-.5],[0,1]],rtol=1e-6)

    def test_dedup(self):
        frames={'train':pd.DataFrame({'text':['A','B','C'],'label':[0,1,2]}),'test':pd.DataFrame({'text':[' a ','B','D',''],'label':[0,0,2,1]})}
        _,clean,stats=clean_frames(frames)
        self.assertEqual(set(clean.text),{'A','C','D'})
        self.assertEqual(stats['cross_split_duplicate_groups'],2)
        self.assertEqual(stats['conflicting_groups'],1)

    def test_evaluation(self):
        n=27; labels=np.tile(np.arange(3),9)
        data=pd.DataFrame({'row_id':[str(i) for i in range(n)],'text':['example']*n,'label':labels,'tokens':np.tile([100,400,700],9),'split':['train']*15+['validation']*6+['test']*6})
        x=np.eye(3)[labels].astype(np.float32)
        stats={'embedding_seconds':1.,'texts_per_second':27.}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); a,b=evaluate(x,data,'bge-m3','truncation',stats,out,42)
            self.assertEqual(a[-1]['accuracy'],1.)
            self.assertEqual(sum(r['n'] for r in b),6)
            plots(pd.DataFrame(a),pd.DataFrame(b),out)
            self.assertTrue((out/'paired_errors.csv').exists())
            self.assertTrue((out/'f1_macro_by_length.png').exists())

if __name__=='__main__': unittest.main()
