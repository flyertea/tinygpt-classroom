"""從隨機權重開始訓練。執行 python train.py --steps 600。"""
from pathlib import Path
import argparse, json, time, random
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from model import TinyGPT, Alphabet, SPECIAL, CONTEXT, BOS, EOS, PAD, UNK

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(4)

def read_lines(path):
    lines = [s.strip() for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not lines or any(len(s) >= CONTEXT for s in lines):
        raise ValueError("每個檔案至少要有一句，每行須為 1 至 47 個字元。")
    if len(lines) != len(set(lines)):
        raise ValueError("同一檔案有重複的句子，請移除重複行。")
    return lines

def dataset(train_file, valid_file):
    train, valid = read_lines(train_file), read_lines(valid_file)
    if set(train) & set(valid):
        raise ValueError("訓練集和驗證集有相同句子，請分開。")
    chars = sorted(set(''.join(train)))
    unknown = set(''.join(valid)) - set(chars)
    if unknown:
        raise ValueError("驗證集含訓練集未見過的字，請先調整句子：" + ''.join(sorted(unknown)))
    alphabet = Alphabet(chars)
    def pack(lines):
        samples = [torch.tensor([BOS] + alphabet.encode(s) + [EOS]) for s in lines]
        return pad_sequence(samples, batch_first=True, padding_value=PAD)
    return chars, pack(train), pack(valid)

def loss_for(net, rows, reduction='mean'):
    # 輸入「起點 小 明」，目標「小 明 終點」。每一格的標籤向左移一格。
    x, y = rows[:, :-1], rows[:, 1:]
    logits = net(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                           ignore_index=PAD, reduction=reduction)

@torch.no_grad()
def evaluate(net, rows):
    net.eval()
    total = sum(loss_for(net, part, 'sum').item() for part in rows.split(64))
    count = (rows[:, 1:] != PAD).sum().item()
    return round(total / count, 5)

def fit(steps=600, seed=42, device='cpu', output=ROOT/'runs'/'latest',
        train_file=ROOT/'train.txt', valid_file=ROOT/'valid.txt',
        report=None, stop=None):
    if steps < 1:
        raise ValueError("訓練步數至少為 1。")
    chars, train, valid = dataset(train_file, valid_file)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = TinyGPT(len(chars) + len(SPECIAL)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    # 驗證使用整個驗證集，訓練曲線使用固定的最多 192 條樣本。
    subset = train[torch.randperm(len(train))[:192]].to(device)
    valid = valid.to(device)
    meta = dict(params=sum(p.numel() for p in net.parameters()), seed=seed, device=device,
                vocab=len(chars)+len(SPECIAL), train_lines=len(train), valid_lines=len(valid),
                target=steps, best_step=0, history=[], torch=str(torch.__version__))
    best = float("inf")
    start = time.monotonic()
    def save(name, step):
        # 權重不包括 Python 物件或訓練原文。
        tmp = output/(name+'.tmp')
        torch.save(dict(weights=net.state_dict(), chars=chars, step=step), tmp)
        tmp.replace(output/(name+'.pt'))
    for step in range(steps+1):
        if step:
            net.train()
            rows = train[torch.randint(len(train), (32,))].to(device)
            loss = loss_for(net, rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        halted = stop is not None and stop.is_set()
        if step % max(1, steps//20) == 0 or step == steps or halted:
            a, b = evaluate(net, subset), evaluate(net, valid)
            meta['history'].append(dict(step=step, train=a, valid=b))
            if step == 0:
                save('initial', step)
            if b < best:
                best, meta['best_step'] = b, step
                save('best', step)
            meta['seconds'] = round(time.monotonic()-start, 2)
            tmp = output/'metrics.tmp'
            tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp.replace(output/'metrics.json')
            if report:
                report(meta)
            else:
                print(f"{step:4d}  train {a:.4f}  valid {b:.4f}  {meta['seconds']}s", flush=True)
        if halted:
            break
    return meta

def restore(folder, initial=False):
    path = Path(folder)/('initial.pt' if initial else 'best.pt')
    state = torch.load(path, map_location='cpu', weights_only=True)
    vocab = Alphabet(state['chars'])
    net = TinyGPT(len(vocab.tokens))
    net.load_state_dict(state['weights'])
    return net.eval(), vocab, state['step']

@torch.inference_mode()
def generate(model, prompt, temperature=0.8, seed=42, limit=32):
    net, vocab, step = model
    ids = [BOS] + vocab.encode(prompt)
    if UNK in ids:
        raise ValueError("詞表未收錄：" + ''.join(sorted(set(prompt)-set(vocab.ids))))
    if len(ids)>CONTEXT:
        raise ValueError("提示請勿超過 47 個字元。")
    rng = random.Random(seed)
    trace, result = [], prompt
    for _ in range(min(limit, CONTEXT+1-len(ids))):
        scores = net(torch.tensor([ids]))[0,-1]
        scores[[BOS, PAD, UNK]] = -torch.inf
        probs = (scores/temperature).softmax(0)
        idx = rng.choices(range(len(probs)), weights=probs.tolist())[0]
        top = probs.topk(min(5,len(probs)-3)).indices.tolist()
        trace.append(dict(token=vocab.tokens[idx], id=idx, probability=probs[idx].item(),
                          top=[[vocab.tokens[i],probs[i].item()] for i in top]))
        if idx == EOS:
            break
        ids.append(idx)
        result += vocab.tokens[idx]
    return dict(text=result, prompt=prompt, ids=vocab.encode(prompt), trace=trace, step=step)

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--steps',type=int,default=600)
    cli.add_argument('--seed',type=int,default=42)
    cli.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    cli.add_argument('--output',type=Path,default=ROOT/'runs'/'latest')
    cli.add_argument('--train',type=Path,default=ROOT/'train.txt')
    cli.add_argument('--valid',type=Path,default=ROOT/'valid.txt')
    args = cli.parse_args()
    fit(args.steps,args.seed,args.device,args.output,args.train,args.valid)
