import tempfile
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Stage6_Multidataset_Research"))
import numpy as np
import torch
from stage7_pipeline import PhysioEncoder, load_ubfc_pairs, build_ssl_from_ubfc, normalize_streams, split_train_val, load_labeled
from ubfc_firefox_download_stage7 import retry_after, valid, entries

class Stage7Tests(unittest.TestCase):
    def test_models(self):
        n=2
        x=[torch.randn(n,1,3840),torch.rand(n,1,240),torch.randn(n,1,240),torch.randn(n,3,1920)]
        mask=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.float32)
        for arch in ('transformer','hybrid'):
            m=PhysioEncoder(arch,d=32,heads=4,layers=1)
            out=m(x,mask)
            self.assertEqual(tuple(out.shape),(2,))
            loss=m.masked_loss(x,mask);self.assertTrue(torch.isfinite(loss))
            loss.backward();self.assertIsNotNone(m.proj[0].weight.grad)

    def test_loader_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'s1';folder.mkdir()
            np.savetxt(folder/'bvp_s1_T1.csv',np.sin(np.arange(11520)*.04))
            np.savetxt(folder/'eda_s1_T1.csv',np.full(720,2.0))
            # Unpaired task should be excluded, not treated as negative.
            np.savetxt(folder/'bvp_s1_T2.csv',np.ones(11520))
            pairs=load_ubfc_pairs(tmp)
            self.assertEqual(len(pairs),3)
            tensors,mask=build_ssl_from_ubfc(pairs)
            self.assertEqual(tensors[0].shape,(3,1,3840))
            self.assertTrue((mask[:,2:]==0).all())

    def test_splits(self):
        source=np.array(['WESAD']*12+['induced']*12+['CATSA']*12)
        subject=np.array([f'{source[i]}_{i//2}' for i in range(36)])
        target=np.array([i%2 for i in range(36)])
        data={'source':source,'subject':subject,'target':target}
        tr,va,te=split_train_val(data,'CATSA',42)
        self.assertTrue(set(subject[te]).isdisjoint(set(subject[tr])))
        self.assertTrue(set(subject[te]).isdisjoint(set(subject[va])))

    def test_downloader(self):
        self.assertEqual(retry_after('120'),120)
        self.assertIsNone(retry_after(None))
        self.assertTrue(valid('bvp_s1_T1.csv',b'1\n2\n3\n'))
        self.assertFalse(valid('bvp_s1_T1.csv',b'<html>login</html>'))
        self.assertEqual(len(entries(1)),8)

if __name__=='__main__':unittest.main()
