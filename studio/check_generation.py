"""Check a Generate.html trace against the example checkpoint and torch.softmax."""
from pathlib import Path
import sys
import json
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import ROOT, restore, BOS


def random_value(seed, offset):
    """Reproduce the classroom page's 32-bit seeded sampler."""
    mask=2**32-1
    t=(seed+0x6D2B79F5*(1+offset)) & mask
    t=((t^(t>>15))*(t|1)) & mask
    t^=(t+((t^(t>>7))*(t|61))) & mask
    return ((t^(t>>14)) & mask)/2**32


@torch.no_grad()
def check(file):
    record=json.loads(Path(file).read_text(encoding='utf-8'))
    assert record['format']=='TinyGPT-sampling-1'
    model,vocab,step=restore(ROOT/'example',record['modelStep']==0)
    assert step==record['modelStep'] and record['vocabulary'][4:]==vocab.tokens[4:]
    prefix=record['prompt']
    preview=[record['preview']] if record['preview'] else []
    errors=[]
    records=record['steps']+preview
    for i,trace in enumerate(records):
        T,K,P,u=[trace[key] for key in ('T','K','P','u')]
        assert trace['prefix']==prefix and 0<=u<1
        if not trace['manual']:
            assert u==random_value(record['seed'],trace['drawIndex'])
        logits=model(torch.tensor([[BOS]+vocab.encode(prefix)]))[0,-1].double()
        logits[[0,1,3]]=-torch.inf
        ids=logits.argsort(descending=True,stable=True)[:-3]
        scores=logits[ids]
        raw=scores.softmax(0)
        temp=(scores/T).softmax(0) if T else torch.zeros_like(scores)
        if not T:
            temp[0]=1
        n=min(K or len(ids),len(ids)) if T else 1
        topk=temp.clone()
        topk[n:]=0
        topk/=topk.sum()
        cumulative=topk.cumsum(0)
        count=n if P==1 else min(n,1+int((cumulative[:n]<P).sum()))
        final=topk.clone()
        final[count:]=0
        final/=final.sum()
        assert trace['keptK']==n and trace['keptP']==count
        assert [r['id'] for r in trace['ranked']]==ids.tolist()
        for name,correct in [('z',scores),('raw',raw),('temp',temp),('k',topk),('cumulative',cumulative),('final',final)]:
            browser=torch.tensor([r[name] for r in trace['ranked']],dtype=torch.float64)
            diff=(browser-correct).abs().max().item()
            assert diff<.00003,(name,diff)
            if name!='z':
                errors.append(diff)
        which=min(count-1,int((final.cumsum(0)<=u).sum()))
        assert trace['chosen']==ids[which].item()
        assert trace['ranked'][which]['lo']<=u<trace['ranked'][which]['hi']
        if i<len(record['steps']):
            if trace['chosen']==2:
                assert i==len(records)-1
            else:
                prefix+=vocab.tokens[trace['chosen']]
    assert prefix==record['text']
    print(Path(file).name, len(records),'draws, max distribution error',max(errors,default=0))


if __name__=='__main__':
    for f in sys.argv[1:] or [ROOT/'example/generation-600.json']:
        check(f)
