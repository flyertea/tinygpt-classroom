"""Check every visible attention entry in both layers and all heads against PyTorch."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import restore, ROOT, BOS


@torch.no_grad()
def reference(model, ids):
    x = model.word(ids) + model.position(torch.arange(len(ids)))
    n = len(ids)
    results = []
    for ix, block in enumerate(model.blocks):
        normalized = block.norm1(x)
        q, k, v = [a.reshape(n, 4, 16).transpose(0, 1) for a in block.qkv(normalized).chunk(3, -1)]
        raw = q @ k.transpose(-1, -2)
        mask = torch.ones(n,n,dtype=torch.bool).triu(1)
        alpha = torch.softmax((raw/4).masked_fill(mask, -torch.inf), -1)
        out = alpha @ v
        for h in range(4):
            results.append(dict(input=x, normalized=normalized, Q=q[h], K=k[h], V=v[h],
                raw=raw[h], scaled=raw[h]/4, weights=alpha[h], output=out[h]))
        x = block(x[None])[0]
    return results


def compare(actual, expected):
    errors = {}
    for key, ref in expected.items():
        if key in ('raw', 'scaled', 'weights'):
            assert [len(row) for row in actual[key]] == list(range(1,len(ref)+1))
            values = np.concatenate(actual[key])
            truth = ref.tril().numpy()[np.tril_indices(len(ref))]
        else:
            values, truth = np.array(actual[key]), ref.numpy()
        errors[key] = np.max(np.abs(values-truth))
        assert errors[key] < 3e-5, (key, errors[key])
    for name in ('Q','K','V'):
        proj = actual['projections'][name]
        comp = np.array(actual['normalized']) @ np.array(proj['weight']).T + proj['bias']
        np.testing.assert_allclose(comp, actual[name], atol=5e-6)
    return errors


def main():
    # Evaluate the page's real data extraction code, without the DOM.
    js = (HERE/'shared.js').read_text()+'\n'+(HERE/'attention.js').read_text().split('const attUI=')[0]
    js += """
const fs=require('fs'), n=+process.argv[1], ids=JSON.parse(process.argv[2]);
const m=engine(fs.readFileSync('engine.wasm').toString('base64')).init(n);
Buffer.from(m.w.buffer,m.w.byteOffset,m.w.byteLength).set(fs.readFileSync(process.argv[3]));
console.log(JSON.stringify(Array.from({length:8},(_,j)=>captureHead(m,ids,j>>2,j%4))));
"""
    with tempfile.TemporaryDirectory() as temp:
        param=Path(temp)/'weights'
        for initial in (True,False):
            model,alphabet,_=restore(ROOT/'example',initial)
            ids=[BOS]+alphabet.encode('下雨天，小明出門前會帶雨傘。')
            torch.cat([p.flatten() for p in model.parameters()]).detach().numpy().tofile(param)
            actual=json.loads(subprocess.check_output(['node','-e',js,str(len(alphabet.tokens)),json.dumps(ids),str(param)],cwd=HERE))
            expected=reference(model,torch.tensor(ids))
            errors=[compare(a,b) for a,b in zip(actual,expected,strict=True)]
            print('initial' if initial else 'trained', {k:float(max(e[k] for e in errors)) for k in errors[0]})
    for path in sys.argv[1:]:
        data=json.loads(Path(path).read_text())
        model,_,_=restore(ROOT/'example',data['step']==0)
        expected=reference(model,torch.tensor(data['ids']))[(data['layer']-1)*4+data['head']-1]
        print(path, 'maximum absolute error',max(compare(data,expected).values()))


if __name__=='__main__':
    main()
