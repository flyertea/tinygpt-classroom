"""只在選好權重後才讀取獨立測試集。對比同一個「帶」字之前的不同天氣。"""
from collections import Counter
from train import ROOT, read_lines, restore, generate, evaluate, BOS, EOS, torch
import json, argparse

def test_report(folder):
    train, valid, test = [read_lines(ROOT/f'{s}.txt') for s in ('train','valid','test')]
    assert not (set(train)&set(valid) or set(test)&(set(train)|set(valid)))
    # 基線只看緊接「帶」字的詞元頻率，沒有天氣線索。
    counts = Counter(s.split('會帶')[1][0] for s in train if '會帶' in s)
    prefixes = {}
    for s in test:
        lead, rest = s.split("會帶")
        prompt = lead+"會帶"
        assert not any(line.startswith(prompt) for line in train+valid)
        prefixes[prompt] = rest.split("，")[0]
    stats = {'test_sentences':len(test), 'distinct_prompts':len(prefixes),
             'bigram_counts':dict(counts), 'bigram_choice':counts.most_common(1)[0][0]}
    for stage in ('initial','best'):
        net, alphabet, step = model = restore(folder, stage=='initial')
        rows = torch.tensor([[BOS]+alphabet.encode(s)+[EOS] for s in test])
        examples = []
        for prompt, item in sorted(prefixes.items()):
            r = generate(model,prompt,1.0,42)
            token,p = r["trace"][0]["top"][0]
            examples.append(dict(prompt=prompt,expected=item,top=token,prob=round(p,6),
                                 correct=(token==item[0]),sample=r["text"]))
        stats[stage] = dict(step=step, loss=evaluate(net,rows), cases=examples,
                            hits=sum(x['correct'] for x in examples))
    return stats

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--folder', default=ROOT/'example')
    print(json.dumps(test_report(cli.parse_args().folder),ensure_ascii=False,indent=2))
