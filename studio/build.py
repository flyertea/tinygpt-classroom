"""Build the single, offline classroom page from the existing PyTorch example."""
from pathlib import Path
import json,base64,re
here=Path(__file__).resolve().parent
root=here.parent
src=(root/'example/TinyGPT.html').read_text()
cfg=json.loads(re.search(r'const cfg=(.*?);\n',src).group(1))
for k in ['initial','best']:
    cfg[k]=base64.b64encode(b''.join(base64.b64decode(b) for b in cfg[k].values())).decode()
cfg['wasm']=base64.b64encode((here/'engine.wasm').read_bytes()).decode()
cfg['data']=(root/'train.txt').read_text()
cfg['worker']=(here/'shared.js').read_text()+'\n'+(here/'worker.js').read_text()
html=(here/'page.html').read_text()
html=html.replace('/*SHARED*/',(here/'shared.js').read_text()).replace('/*APP*/',(here/'app.js').read_text())
html=html.replace('<!--EMBED-->',(here/'embedding.html').read_text()).replace('/*EMBEDCSS*/',(here/'embedding.css').read_text()).replace('/*EMBEDJS*/',(here/'embedding.js').read_text())
html=html.replace('<!--ATTENTION-->',(here/'attention.html').read_text()).replace('/*ATTCSS*/',(here/'attention.css').read_text()).replace('/*ATTJS*/',(here/'attention.js').read_text())
html=html.replace('<!--TF-->',(here/'transformer.html').read_text()).replace('/*TFCSS*/',(here/'transformer.css').read_text()).replace('/*TFJS*/',(here/'transformer.js').read_text())
html=html.replace('<!--BP-->',(here/'backward.html').read_text()).replace('/*BPCSS*/',(here/'backward.css').read_text()).replace('/*BPJS*/',(here/'backward.js').read_text())
html=html.replace('<!--GEN-->',(here/'generate.html').read_text()).replace('/*GENCSS*/',(here/'generate.css').read_text()).replace('/*GENJS*/',(here/'generate.js').read_text())
html=html.replace('__PAYLOAD__',json.dumps(cfg,ensure_ascii=False).replace('<',r'\u003c'))
(root/'Train.html').write_text(html,encoding='utf-8')

(root/'Embedding.html').write_text(html.replace('<html lang="zh-Hant">','<html lang="zh-Hant" data-vectors>',1),encoding='utf-8')
(root/'Attention.html').write_text(html.replace('<html lang="zh-Hant">','<html lang="zh-Hant" data-attention>',1),encoding='utf-8')
(root/'Transformer.html').write_text(html.replace('<html lang="zh-Hant">','<html lang="zh-Hant" data-tf>',1),encoding='utf-8')
(root/'Backward.html').write_text(html.replace('<html lang="zh-Hant">','<html lang="zh-Hant" data-bp>',1),encoding='utf-8')
(root/'Generate.html').write_text(html.replace('<html lang="zh-Hant">','<html lang="zh-Hant" data-gen>',1),encoding='utf-8')
