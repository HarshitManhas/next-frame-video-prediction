import unittest
import json
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from frames import PEOPLE, windows, dataset, HEIGHT, WIDTH, PAST, FUTURE
from forecast import (OUT, METHODS, MODELS, DEVICE, blocks, combine, rollout, load_model,
                      validation_rmse, PatchForecaster, score_frames, summarize)
from unittest.mock import patch
from predict import read_past

class Benchmark(unittest.TestCase):
    def test_subject_and_time_boundaries(self):
        m=pd.read_csv(OUT/'windows.csv')
        self.assertTrue(m.id.is_unique)
        self.assertEqual(len(m),2391)
        self.assertTrue((m.groupby('person').split.nunique()==1).all())
        for name,people in PEOPLE.items():
            self.assertEqual(sorted(m[m.split==name].person.unique()),sorted(people))
        self.assertTrue((m.last_input-m.start+1==PAST).all())
        self.assertTrue((m.last_target-m.last_input==FUTURE).all())
        self.assertTrue((m.last_target<=m.available_end).all())
        x,record=next(windows('person02_walking_d1',np.arange(20),[(1,25)]))
        np.testing.assert_array_equal(x,np.arange(5,15))
        self.assertEqual(record['available_end'],20)

    def test_patch_order(self):
        x=torch.arange(3*HEIGHT*WIDTH).reshape(3,1,HEIGHT,WIDTH)
        self.assertTrue(torch.equal(combine(blocks(x).squeeze(2)),x[:,0]))

    def test_constant_video(self):
        x=np.full((1,PAST,HEIGHT,WIDTH),125,np.uint8)
        for model in ['Repeat','Flow']+[PatchForecaster(m).to(DEVICE) for m in MODELS]:
            np.testing.assert_array_equal(rollout(x,model),x)
        with self.assertRaises(ValueError):
            rollout(x[:,:4],'Repeat')

    def test_no_teacher_forcing(self):
        x=np.zeros((1,PAST,HEIGHT,WIDTH),np.uint8)
        seen=[]
        def next_step(history,model):
            seen.append(history[0,:,0,0].tolist())
            return history[:,-1]+1
        with patch('forecast.predict_step',side_effect=next_step):
            y=rollout(x,'Repeat')
        self.assertEqual(seen[-1],[0,1,2,3,4])
        self.assertEqual(y[0,:,0,0].tolist(),[1,2,3,4,5])
        self.assertFalse(x.any())

    def test_video_reads_only_context(self):
        with patch('predict.cv2.VideoCapture') as capture:
            cam=capture.return_value
            cam.get.return_value=25.
            cam.read.side_effect=[(True,np.full((96,128,3),i,np.uint8)) for i in range(5)]
            observed=read_past('demo.mp4')
            self.assertEqual(cam.read.call_count,5)
            self.assertEqual(observed[:,0,0].tolist(),list(range(5)))
            cam.release.assert_called_once()

    def test_errors_and_mask(self):
        actual=np.zeros((1,5,1,2),np.uint8)
        actual[:,:,:,0]=12
        pred=np.zeros_like(actual)
        tab=summarize(score_frames(pred,actual,pred[:,0],'Repeat',['a']))
        np.testing.assert_allclose(tab.rmse,np.sqrt(72))
        np.testing.assert_allclose(tab.changed_mae,12)
        np.testing.assert_allclose(tab.mae,6)

    def test_selection_and_aggregates(self):
        h=pd.read_csv(OUT/'history.csv')
        self.assertEqual(json.loads((OUT/'config.json').read_text())['selected'],
                         h.loc[h.val_rmse.idxmin(),'method'])
        s=pd.read_csv(OUT/'errors.csv')
        self.assertEqual(len(s),863*6*5)
        self.assertFalse(s.duplicated(['method','id','step']).any())
        self.assertEqual(set(s.person),set(PEOPLE['test']))
        expected=pd.read_csv(OUT/'metrics.csv')
        pd.testing.assert_frame_equal(summarize(s),expected,check_dtype=False,rtol=1e-5)

    def test_replay_examples(self):
        with np.load(OUT/'examples.npz',allow_pickle=False) as samples:
            for name in METHODS:
                y=rollout(samples['past'],load_model(name))
                self.assertEqual(y.shape,(18,5,48,64))
                self.assertEqual(y.dtype,np.uint8)
                # Very small floating-point differences can change byte rounding.
                self.assertLess(np.abs(y.astype(float)-samples[name]).mean(),.1)

    @unittest.skipUnless(Path('data/kth_5plus5_48x64.npz').exists(),'Requires KTH frame cache')
    def test_validation_replay(self):
        clips,meta=dataset()
        valid=clips[meta.split=='validation']
        h=pd.read_csv(OUT/'history.csv')
        for name in MODELS:
            score=validation_rmse(load_model(name),valid)
            self.assertAlmostEqual(score,h[h.method==name].val_rmse.min(),delta=.002)

if __name__=='__main__':
    unittest.main()
