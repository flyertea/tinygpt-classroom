"""Verify end-to-end browser traces against the original classroom checkpoints."""
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import ROOT, restore


@torch.no_grad()
def check(path):
    actual = json.loads(Path(path).read_text(encoding='utf-8'))
    model, alphabet, step = restore(ROOT/'example', actual['step']==0)
    assert step == actual['step'] and actual['vocabulary'][4:] == alphabet.tokens[4:]
    ids = torch.tensor(actual['ids'])
    assert actual['position'] == len(ids)-1
    errors = {}

    def compare(key, value, ref):
        ref = ref.detach().double()
        got = torch.tensor(value,dtype=torch.float64)
        assert got.shape == ref.shape, key
        err = (ref-got).abs().max().item()
        errors[key] = err
        assert err < 3e-5, (key,err)

    word = model.word(ids)
    position = model.position(torch.arange(len(ids)))
    compare('word',actual['word'],word[-1])
    compare('pos',actual['pos'],position[-1])
    x = word+position
    for layer,block in enumerate(model.blocks):
        b = actual['layers'][layer]
        def comp(label,t):
            compare(f'{layer}.{label}',b[label],t[-1])
        comp('input',x)
        normalized = block.norm1(x)
        comp('norm1',normalized)
        q,k,v = [z.reshape(len(ids),4,16).transpose(0,1) for z in block.qkv(normalized).chunk(3,dim=-1)]
        weights = torch.softmax((q@k.transpose(-1,-2)/4).masked_fill(torch.ones(len(ids),len(ids),dtype=torch.bool).triu(1),-torch.inf),dim=-1)
        y = weights@v
        for h in range(4):
            compare(f'{layer}.H{h}.weights',b['heads'][h]['weights'],weights[h,-1])
            compare(f'{layer}.H{h}.output',b['heads'][h]['output'],y[h,-1])
        joined = y.transpose(0,1).reshape(len(ids),64)
        comp('joined',joined)
        projection = block.mix(joined)
        comp('projected',projection)
        r = x+projection
        comp('residual1',r)
        norm2 = block.norm2(r)
        comp('norm2',norm2)
        expanded = block.ffn[0](norm2)
        comp('expanded',expanded)
        activated = block.ffn[1](expanded)
        comp('activated',activated)
        contracted = block.ffn[2](activated)
        comp('contracted',contracted)
        comp('residual2',r+contracted)
        x = block(x[None])[0]
    compare('finalNorm',actual['finalNorm'],model.out[0](x)[-1])
    logits=model(ids[None])[0,-1]
    compare('logits',actual['logits'],logits)
    for key in ('full','generation'):
        scores=logits.clone().double()
        if key=='generation':
            scores[[0,1,3]]=-torch.inf
        compare(key,actual[key]['probabilities'],scores.softmax(0))
    print(Path(path).name,'compared',len(errors),'arrays, max abs',max(errors.values()),
          'probability error',max(errors['full'],errors['generation']))


if __name__=='__main__':
    for file in sys.argv[1:] or [ROOT/'example/transformer-600.json']:
        check(file)
