"""Compare Wasm logits, summed cross entropy and gradients with PyTorch."""
import sys,subprocess,tempfile,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import ROOT,restore,loss_for,BOS,EOS
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    for initial in (True,False):
        m,a,_=restore(ROOT/'example',initial)
        ids=torch.tensor([[BOS]+a.encode('下雨天，小明出門前會帶雨傘，再走到車站。')+[EOS]])
        torch.cat([x.flatten() for x in m.parameters()]).detach().numpy().tofile(root/'params')
        ids.int().numpy().tofile(root/'ids')
        loss=loss_for(m,ids,'sum')
        loss.backward()
        ref=torch.cat([x.grad.flatten() for x in m.parameters()]).numpy()
        out=m(ids[:,:-1])[0,-1].detach().numpy()
        val=subprocess.check_output(['node','-e',"""
const fs=require('fs'),d=process.argv[1]+'/',m=new WebAssembly.Module(fs.readFileSync('engine.wasm'));
const e=new WebAssembly.Instance(m,{env:{logarithm:Math.log,exponential:Math.exp}}).exports;
let mem=e.memory.buffer,n=e.setup(154),ids=fs.readFileSync(d+'ids'),t=ids.length/4-1;
Buffer.from(mem,e.weights(),n*4).set(fs.readFileSync(d+'params'));Buffer.from(mem,e.tokens(),ids.length).set(ids);
e.pass(t,0);fs.writeFileSync(d+'logits',Buffer.from(mem,e.scores(),154*4));
console.log(e.pass(t,2));fs.writeFileSync(d+'grads',Buffer.from(mem,e.gradients(),n*4));
""",d])
        g=np.fromfile(root/'grads',np.float32)
        diff=max(abs(np.fromfile(root/'logits',np.float32)-out))
        print('loss error',abs(float(val)-loss.item()),'max logit error',diff,'relative gradient error',np.linalg.norm(g-ref)/np.linalg.norm(ref))
        assert abs(float(val)-loss.item())<.001 and diff<.001 and np.linalg.norm(g-ref)/np.linalg.norm(ref)<.001
