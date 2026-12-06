"""Built-in quick checks. Run: python -m unittest test_stage61 -v"""
import unittest
import numpy as np
import torch

from stage61_sweep import (
    build_model, classification_metrics, select_threshold, split_by_subject
)

class TestStage61(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_subject_disjoint_split(self):
        subjects=np.array([f'S{i:02d}' for i in range(25) for _ in range(4)])
        y=np.array([i%2 for i in range(25) for _ in range(4)])
        tr=split_by_subject(y,subjects,42)
        groups=[set(subjects[tr[k]]) for k in ('train','val','test')]
        self.assertFalse(groups[0]&groups[1]);self.assertFalse(groups[0]&groups[2]);self.assertFalse(groups[1]&groups[2])
        self.assertEqual(sum(len(v) for v in tr.values()),len(y))

    def test_metrics(self):
        m=classification_metrics(np.array([0,0,1,1]),np.array([.1,.8,.3,.9]),.5)
        self.assertAlmostEqual(m['balanced_accuracy'],.5)
        self.assertEqual([m[k] for k in ('tn','fp','fn','tp')],[1,1,1,1])
        single=classification_metrics(np.array([0,0]),np.array([.1,.2]),.5)
        self.assertIsNone(single['balanced_accuracy'])
        self.assertIsNone(single['roc_auc'])

    def test_threshold_uses_supplied_labels(self):
        y=np.array([0,0,1,1,0,0,1,1])
        p=np.array([.05,.15,.70,.75,.2,.25,.8,.9])
        src=np.array(['a']*4+['b']*4)
        choice,achieved=select_threshold(y,p,src,'source_macro',.5)
        self.assertTrue(achieved)
        self.assertAlmostEqual(choice['objective'],1.)
        self.assertGreaterEqual(choice['sensitivity'],.5)
        self.assertLessEqual(choice['threshold'],.7)

    def test_models_compatible_with_stage6_shape(self):
        xs=[torch.randn(2,1,3840),torch.randn(2,1,240),
            torch.randn(2,1,240),torch.randn(2,3,1920)]
        for name in ('fusion','residual','multiscale'):
            model=build_model(name)
            out=model(*xs)
            self.assertEqual(tuple(out.shape),(2,),name)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(out,torch.tensor([0.,1.]))
            loss.backward()
            self.assertTrue(any(p.grad is not None for p in model.parameters()))

if __name__=='__main__':unittest.main()
