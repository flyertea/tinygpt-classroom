"""執行 python -m unittest -v 即可核對關鍵教學假設。"""
import tempfile, unittest
from pathlib import Path
from train import ROOT, BOS, EOS, PAD, TinyGPT, torch, loss_for, fit, generate, restore
from evaluate import test_report
from experiment import export

class ModelTests(unittest.TestCase):
    def test_no_peeking(self):
        model=TinyGPT(12).eval()
        pair=torch.tensor([[1,4,6,8,10],[1,4,6,9,11]])
        out=model(pair)
        torch.testing.assert_close(out[0,:3],out[1,:3],rtol=0,atol=1e-6)

    def test_padding(self):
        model=TinyGPT(12).eval()
        row=torch.tensor([[BOS,7,8,EOS]])
        padded=torch.tensor([[BOS,7,8,EOS,PAD,PAD]])
        torch.testing.assert_close(loss_for(model,row),loss_for(model,padded))

    def test_saved_example(self):
        result=test_report(ROOT/'example')
        self.assertEqual(result['distinct_prompts'],4)
        self.assertEqual(result['best']['hits'],4)
        self.assertLess(result['best']['loss'],result['initial']['loss'])
        with self.assertRaises(ValueError):
            generate(restore(ROOT/'example'),'🌱')

    def test_training_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            history=fit(steps=12,output=folder,report=lambda _:None)['history']
            self.assertLess(history[-1]['train'],history[0]['train'])
            self.assertTrue(export(folder).is_file())
            self.assertEqual(restore(folder,True)[2],0)

if __name__=='__main__':
    unittest.main()
