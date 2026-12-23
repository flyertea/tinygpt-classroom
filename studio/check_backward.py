"""Compare exported classroom gradients against torch.autograd and an independent AdamW step."""
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import ROOT, restore


def traced(model, ids):
    n = len(ids)
    x = model.word(ids)+model.position(torch.arange(n))
    saved = []
    for block in model.blocks:
        norm = block.norm1(x)
        qkv = block.qkv(norm)
        q,k,v = [part.reshape(n,4,16).transpose(0,1) for part in qkv.chunk(3,dim=-1)]
        joined = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(0,1).reshape(n,64)
        mid = x + block.mix(joined)
        norm2 = block.norm2(mid)
        hidden = block.ffn[0](norm2)
        gelu = block.ffn[1](hidden)
        out = mid + block.ffn[2](gelu)
        nodes = dict(input=x, dNorm1=norm, dqkv=qkv, dJoined=joined, mid=mid,
                     dNorm2=norm2,dHidden=hidden,dGelu=gelu,out=out)
        for v in nodes.values():
            v.retain_grad()
        saved.append(nodes)
        x=out
    final = model.out[0](x)
    logits=model.out[1](final)
    final.retain_grad()
    logits.retain_grad()
    return saved,final,logits


def check(file):
    data=json.loads(Path(file).read_text())
    model,vocab,step=restore(ROOT/'example',data['modelStep']==0)
    assert data['modelStep']==step and vocab.tokens[4:]==data['vocabulary'][4:]
    ids=torch.tensor(data['ids'])
    focus=data['focus']
    def loss(z):
        terms=F.cross_entropy(z,ids[1:],reduction='none')
        return terms[focus] if focus>=0 else terms.mean()
    opt=torch.optim.AdamW(model.parameters(), lr=data['learningRate'],weight_decay=.01,foreach=False)
    errors={}
    def compare(key,a,b):
        a=torch.as_tensor(a,dtype=torch.float64)
        b=torch.as_tensor(b,dtype=torch.float64)
        assert a.shape==b.shape
        errors[key]=float((a-b).detach().abs().max())
    for t in range(1,data['step']+1):
        opt.zero_grad()
        nodes,h,z=traced(model,ids[:-1])
        L=loss(z)
        L.backward()
        if t==data['step']:
            compare('loss',data['loss'],L)
            compare('logits',data['logits'],z)
            compare('probabilities',data['probabilities'],z.softmax(-1))
            compare('dLogits',data['dLogits'],z.grad)
            compare('dFinal',data['dFinal'],h.grad)
            for i,layer in enumerate(nodes):
                for key,value in layer.items():
                    compare(f'd{i+1}.{key}',data['layers'][i][key],value.grad)
            all_params=torch.cat([p.detach().flatten() for p in model.parameters()])
            all_grads=torch.cat([p.grad.flatten() for p in model.parameters()])
            for key,row in data['parameters'].items():
                j=row['offset']
                compare('before.'+key,row['before'],all_params[j:j+64])
                compare('grad.'+key,row['g'],all_grads[j:j+64])
        # The classroom engine uses norm clipping to exactly 1 (no extra epsilon).
        norm=torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()]))
        for p in model.parameters():
            p.grad.div_(norm.clamp(min=1))
        opt.step()
    with torch.no_grad():
        compare('size',data['gradientNorm'],norm)
        compare('after.loss',data['lossAfter'],loss(model(ids[None,:-1])[0]))
        new=torch.cat([p.flatten() for p in model.parameters()])
        for key,row in data['parameters'].items():
            j=row['offset']
            compare('after.'+key,row['after'],new[j:j+64])
    print(Path(file).name,'checks',len(errors),'largest errors',sorted(errors.items(),key=lambda x:-x[1])[:4])
    # Very small gradients can produce different steps when Adam divides by near-zero moments.
    if data['step']==1:
        assert max(v for k,v in errors.items() if not k.startswith('after.'))<.0001, errors
        assert max(v for k,v in errors.items() if k.startswith('after.'))<.0001, errors
    else:
        assert max(errors.values())<.002, errors


if __name__=='__main__':
    for f in sys.argv[1:] or [ROOT/'example/backward-600.json']:
        check(f)
