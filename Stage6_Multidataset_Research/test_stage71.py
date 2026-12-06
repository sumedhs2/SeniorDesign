import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from stage71_config import resolve
from stage71_ablation import TRIALS, concatenate_ssl
from stage7_pipeline import PhysioEncoder


class Stage71Tests(unittest.TestCase):
    def test_resolved_no_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'paths.json'
            path.write_text(json.dumps({'project_root':tmp,'ubfc':'datasets/raw/ubfc_phys','labeled_windows':['data/a.npz']}))
            v=resolve(path)
            self.assertEqual(v['ubfc'],str(Path(tmp)/'datasets/raw/ubfc_phys'))
            self.assertEqual(v['labeled_windows'],[str(Path(tmp)/'data/a.npz')])
    def test_ssl_modalities(self):
        train=[torch.randn(2,*s) for s in [(1,3840),(1,240),(1,240),(3,1920)]]
        ubfc=[torch.randn(3,*s) for s in [(1,3840),(1,240),(1,240),(3,1920)]]
        streams,mask=concatenate_ssl(train,(ubfc,torch.tensor([[1,1,0,0]]*3,dtype=torch.float32)))
        self.assertEqual(tuple(streams[0].shape),(5,1,3840))
        self.assertEqual(mask[0].tolist(),[1.,1.,1.,1.])
        self.assertEqual(mask[-1].tolist(),[1.,1.,0.,0.])
    def test_expected_trials(self):
        self.assertEqual(len(TRIALS),5)
        self.assertNotIn(('residual','ssl'),TRIALS)
    def test_model_ssl_loss_finite(self):
        model=PhysioEncoder('hybrid',d=32,layers=1)
        x=[torch.rand(2,*s) for s in [(1,3840),(1,240),(1,240),(3,1920)]]
        mask=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.float32)
        loss=model.masked_loss(x,mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

if __name__=='__main__':unittest.main()
