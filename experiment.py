"""雙擊 Mac 啟動檔或執行 python experiment.py，完成後可離線試用新模型。"""
import argparse, base64, json, time, webbrowser
from pathlib import Path
from model import WIDTH, HEADS, LAYERS, CONTEXT
from train import fit, restore, ROOT

def export(folder):
    """把權重與訓練紀錄放進一個 HTML 檔案。瀏覽器可自行完成前向運算。"""
    folder = Path(folder).resolve()
    info = json.loads((folder/'metrics.json').read_text())
    info.update(width=WIDTH, heads=HEADS, layers=LAYERS, context=CONTEXT)
    for key in ('initial', 'best'):
        model, vocab, step = restore(folder, initial=key=='initial')
        info['tokens'] = vocab.tokens
        info[key] = {k: base64.b64encode(v.cpu().numpy().astype('<f4').tobytes()).decode()
                     for k,v in model.state_dict().items()}
    page = (ROOT/'web'/'template.html').read_text(encoding='utf-8')
    js = (ROOT/'web'/'infer.js').read_text(encoding='utf-8')
    # JSON 以 ASCII 寫入，另轉義 <，避免訓練字元影響 HTML。
    safe = json.dumps(info, ensure_ascii=True).replace('<', r'\u003c')
    page = page.replace('/*ENGINE*/', js).replace('/*DATA*/', safe)
    path = folder/'TinyGPT.html'
    path.write_text(page, encoding='utf-8')
    return path

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--steps',type=int,default=600)
    cli.add_argument('--seed',type=int,default=42)
    cli.add_argument('--no-open',action='store_true')
    cli.add_argument('--export',type=Path,help='匯出現有模型資料夾，略過訓練')
    args = cli.parse_args()
    folder = args.export
    if folder is None:
        folder = ROOT/'runs'/time.strftime('%Y%m%d-%H%M%S')
        folder.mkdir(parents=True,exist_ok=False)
        fit(steps=args.steps,seed=args.seed,output=folder)
    html = export(folder)
    print('模型實驗頁已儲存於', html)
    if not args.no_open:
        webbrowser.open(html.as_uri())
