'use strict';
const $=id=>document.getElementById(id);
const bundle=JSON.parse($('payload').textContent);
const workerURL=URL.createObjectURL(new Blob([bundle.worker],{type:'text/javascript'}));
const rain='下雨天，小明出門前會帶';
const corpus={
 full:[bundle.data,rain,'雨傘','雨衣'],
 rain:[['小明','小安','阿欣','阿朗','小雨','小樂'].flatMap(x=>['下雨天，'+x+'出門前會帶雨傘。','大晴天，'+x+'出門前會帶水壺。','大風天，'+x+'出門前會帶外套。']).join('\n'),rain,'雨傘','雨衣'],
 food:[['小明','小安','阿欣','阿朗','小雨','小樂'].flatMap(x=>[x+'早餐喜歡吃蘋果。',x+'午餐喜歡吃香蕉。',x+'晚餐喜歡吃西瓜。']).join('\n'),'小明早餐喜歡吃','蘋果','橙'],
 ratio:[['小明帶雨傘。','小明帶雨傘。','小明帶雨傘。','小明帶雨衣。'].join('\n'),'小明帶雨','',''],
 empty:['','','','']
};
const format=n=>n.toLocaleString('en-US');
const special=['〈填充〉','〈開頭〉','〈結尾〉','〈未知〉'];
const to64=w=>{let s='',a=new Uint8Array(w.buffer,w.byteOffset,w.byteLength);for(let i=0;i<a.length;i+=16384)s+=String.fromCharCode(...a.subarray(i,i+16384));return btoa(s)};
const from64=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);

function instantiate(chars){
 const net=engine(bundle.wasm).init(chars.length+4);
 net.names=special.concat(chars);
 net.index=new Map(chars.map((c,i)=>[c,i+4]));
 return net;
}
function setWeight(net,w){
 if(!w||w.length!==net.w.length)throw Error('詞表與權重長度不符。');
 net.w.set(w);
}
function point(step,train,valid,ms,w){return {step,train,valid,ms,w}}
function example(){
 const list=bundle.history.map(h=>point(h.step,h.train,h.valid,null,null));
 list[0].w=from64(bundle.initial);list.at(-1).w=from64(bundle.best);list.at(-1).ms=bundle.seconds*1000;
 return {text:bundle.data,info:{chars:bundle.tokens.slice(4),train:bundle.train_lines,valid:bundle.valid_lines,steps:bundle.target,seed:42,lr:.003,example:true},list};
}
let work=null,busy=false,paused=false,run=example(),prior=null,net,ref,idx=0,refs=[],following=true;
function label(q,status){$('state').textContent=q;$('state').classList.toggle('busy',!!status);if(!$('lab').hidden)labUI.refresh();if(!$('att').hidden)attUI.refresh();if(!$('tf').hidden)tfUI.refresh();if(!$('bp').hidden)bpUI.refresh();if(!$('gen').hidden)genUI.refresh()}
function feedback(t){$('feedback').textContent=t;$('labError').textContent=t;$('attError').textContent=t;$('tfError').textContent=t;$('bpError').textContent=t;$('gError').textContent=t}
function settings(){
 const steps=+$('steps').value,seed=+$('seed').value,lr=+$('lr').value;
 if(!Number.isInteger(steps)||steps<1||steps>3000)throw Error('步數須為 1 至 3,000 的整數。');
 if(!$('seed').value||!Number.isInteger(seed)||seed<0||seed>999999)throw Error('種子須為 0 至 999999 的整數。');
 return {steps,lr,seed};
}
function updateText(){
 let t=$('corpus').value,lines=t.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
 $('count').textContent=format(lines.length)+' 句　/　'+format(new Set(lines.join('')).size)+' 種字元';
 $('editNote').textContent=t!==run.text?'語料已修改。按「開始訓練」後，預測才會使用新語料。':'每行一句，最多 47 個字元。可直接編輯，或用上方欄位替換詞語。';
}
function snapshot(){
 let item=run.list[idx];
 return {w:item.w,chars:run.info.chars,step:item.step};
}
function loadNet(){
 net=instantiate(run.info.chars);$('compareWith').options[1].disabled=!prior;
 $('compareWith').value=prior?'previous':'start';changeRef();
}
function changeRef(){
 const prev=$('compareWith').value==='previous'&&prior;
 ref=instantiate(prev?prior.chars:run.info.chars);setWeight(ref,prev?prior.w:run.list[0].w);
 $('refName').textContent=prev?'上一輪':'起點';
 $('pastLabel').textContent=(prev?'上一輪 · 第 '+prior.step+' 步':'起點 · 第 0 步')+' 接寫';
}
function controls(){
 for(let id of ['steps','lr','seed','speed','source','corpus','import','change','defaults','run','open','find','to'])$(id).disabled=busy;
 $('pause').disabled=!busy;$('pause').textContent=paused?'繼續':'暫停';$('stop').hidden=!busy;
 $('save').disabled=busy&&!paused;
 $('run').textContent=busy?'正在訓練…':'▶　開始訓練';
 $('timeline').disabled=busy&&!paused;
}
function show(i){
 idx=i;let s=run.list[i],a=run.info;
 if(!s.w)return;
 setWeight(net,s.w);
 $('step').innerHTML=format(s.step)+'<em> / '+format(a.steps)+'</em>';
 $('loss').textContent=s.train.toFixed(3);$('valid').textContent=s.valid===null?'—':s.valid.toFixed(3);
 $('time').textContent=s.ms===null?'—':(s.ms/1000).toFixed(1)+' 秒';
 $('chartMeta').textContent='訓練 '+format(a.train)+' 句　'+(a.valid?'驗證 '+format(a.valid)+' 句':'無可分出的驗證句')+'　/　'+(a.example?'PyTorch 示例，網頁重訓時重新劃分資料':'每批 8 句，損失越低越好');
 $('footer').textContent='TinyGPT　/　'+format(net.w.length)+' 個參數　/　2 層，4 個注意力頭　/　'+net.names.length+' 個詞元';
 refs=run.list.flatMap((p,j)=>p.w?[j]:[]);
 $('scrub').hidden=refs.length<2;
 $('timeline').max=refs.length-1;$('timeline').value=refs.indexOf(idx);
 $('chosen').textContent='第 '+s.step+' 步';
 $('newLabel').textContent='目前 · 第 '+s.step+' 步接寫';
 $('latest').disabled=idx===run.list.length-1;
 draw();forecast();labUI.refresh();attUI.refresh();tfUI.refresh();bpUI.refresh();genUI.refresh();
}
function stopTraining(status){
 if(work)work.terminate();
 work=null;busy=false;paused=false;controls();label(status);
}
function start(){
 let conf,data;
 try{conf=settings();data=parseData($('corpus').value)}catch(e){feedback(e.message);return}
 const text=$('corpus').value;
 if(Array.from($('prompt').value).some(c=>!data.chars.includes(c))||!$('prompt').value)autoPrompt();
 feedback('');busy=true;paused=false;controls();label('準備權重',true);
 let pending;
 try{pending=new Worker(workerURL);work=pending}
 catch(e){feedback('瀏覽器無法啟動背景運算，請在新版 Chrome 中開啟此檔案。');stopTraining('已停止');return}
 pending.onerror=e=>{if(work===pending){feedback('無法啟動訓練。請使用支援 WebAssembly SIMD 的新版瀏覽器。');stopTraining('已停止')}};
 pending.onmessage=({data})=>{
  if(work!==pending)return;
  if(data.error){feedback(data.error);stopTraining('已停止');return}
  if(data.info){prior=snapshot();run={text,info:data.info,list:[]};following=true;}
  run.list.push(point(data.step,data.train,data.valid,data.ms,data.weights));
  if(data.info){loadNet();updateText();if(matchMedia('(max-width:900px)').matches)$('training').scrollIntoView({block:'start'})}
  if(!paused||following)show(run.list.length-1);
  if(data.step===conf.steps){stopTraining('訓練完成');show(run.list.length-1)}
  else if(!paused)label('訓練中',true);
 };
 pending.postMessage({...conf,text,code:bundle.wasm,delay:+$('speed').value});
}
function draw(){
 const c=$('chart'),w=c.clientWidth,h=c.clientHeight;if(!w)return;
 const ratio=window.devicePixelRatio||1;c.width=w*ratio;c.height=h*ratio;
 const ctx=c.getContext('2d');ctx.scale(ratio,ratio);
 const log=run.list, max=Math.max(1,Math.ceil(Math.max(...log.map(v=>Math.max(v.train,v.valid||0))))),end=run.info.steps;
 const x=t=>32+(w-56)*t/end,y=v=>h-29-(h-43)*v/max;
 ctx.font='12px -apple-system, sans-serif';ctx.textAlign='right';
 for(let j=0;j<=4;j++){let n=max*j/4;ctx.strokeStyle='#e4eaf2';ctx.beginPath();ctx.moveTo(32,y(n));ctx.lineTo(w-22,y(n));ctx.stroke();ctx.fillStyle='#627289';ctx.fillText(+n.toFixed(2),25,y(n)+4)}
 ctx.textAlign='center';const ticks=Math.min(end,w<440?4:6);
 for(let i=0;i<=ticks;i++){let t=Math.round(i*end/ticks);ctx.fillText(t+(i===ticks?' 步':''),x(t),h-6)}
 for(let [key,col] of [['train','#415dda'],['valid','#c76924']]){
  if(log[0][key]===null)continue;
  let path=new Path2D();log.forEach(v=>path.lineTo(x(v.step),y(v[key])));
  if(key==='train'){
   let area=new Path2D(path);area.lineTo(x(log.at(-1).step),y(0));area.lineTo(x(0),y(0));area.closePath();
   const grad=ctx.createLinearGradient(0,0,0,h);grad.addColorStop(0,'#415dda30');grad.addColorStop(1,'#415dda06');ctx.fillStyle=grad;ctx.fill(area);
  }
  ctx.strokeStyle=col;ctx.lineWidth=2.4;ctx.setLineDash(key==='valid'?[6,4]:[]);ctx.stroke(path);ctx.setLineDash([]);
  let r=log[idx];ctx.fillStyle=col;ctx.beginPath();ctx.arc(x(r.step),y(r[key]),3.6,0,7);ctx.fill();
 }
 if(idx!==log.length-1){ctx.strokeStyle='#64748b';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(log[idx].step),y(0));ctx.lineTo(x(log[idx].step),14);ctx.stroke()}
}
function predict(n,ids,temp=1){
 n.ids.set(ids);n.e.pass(ids.length,0);let max=-Infinity;
 for(let k=2;k<n.scores.length;k++)if(k!==3)max=Math.max(max,n.scores[k]);
 let p=Array.from(n.scores,(s,i)=>(i===2||i>=4)?Math.exp((s-max)/temp):0);
 let z=p.reduce((s,x)=>s+x,0);return p.map(x=>x/z);
}
function encode(n,q){return [1,...Array.from(q,c=>n.index.get(c)??3)]}
function write(n,ids,temp=0){
 let seq=ids.slice(),out='';
 while(seq.length<=48&&seq.length-ids.length<16){
  const p=predict(n,seq,temp||1);
  let id=0;
  if(temp){let r=Math.random();for(let i=0;i<p.length;i++){r-=p[i];if(r<0){id=i;break}}}
  else{for(let i=1;i<p.length;i++)if(p[i]>p[id])id=i}
  if(id<4)break;
  out+=n.names[id];seq.push(id);
 }
 return out||'〈結尾〉';
}
function element(parent,tag,cls,txt){let el=document.createElement(tag);el.className=cls;el.textContent=txt??'';parent.append(el);return el}
function highlight(id,q,out){let p=$(id);p.textContent=q;element(p,'b','',out)}
function pct(p){return p==null?'—':p<.0005?'<0.1%':(p*100).toFixed(1)+'%'}
function forecast(){
 $('sampled').replaceChildren();$('bars').replaceChildren();$('warning').textContent='';
 const q=$('prompt').value,a=encode(net,q),b=encode(ref,q);
 $('sample').disabled=a.includes(3);
 document.querySelectorAll('#prompts button').forEach(btn=>btn.classList.toggle('chosen',btn.dataset.prompt===q));
 if(a.includes(3)){
  $('warning').textContent='目前模型未學過「'+Array.from(new Set(Array.from(q).filter(c=>!net.index.has(c)))).join('、')+'」。試按「從語料取句」或修改語料後重新訓練。';
  $('newText').textContent='詞表缺字';$('pastText').textContent=b.includes(3)?'詞表缺字':q+write(ref,b);return;
 }
 const p=predict(net,a),old=b.includes(3)?null:predict(ref,b);
 const top=p.map((_,i)=>i).filter(i=>i===2||i>3).sort((i,j)=>p[j]-p[i]).slice(0,4).map(i=>net.names[i]);
 if(old){
  const favorite=ref.names[old.indexOf(Math.max(...old))];
  if(!top.includes(favorite))top.splice(3,1,favorite);
 }
 for(let token of top){
  const i=token===special[2]?2:net.index.get(token);
  let oldP=old?.[ref.index.get(token)??(i===2?2:-1)];
  let row=element($('bars'),'div','rank'),button=element(row,'button','',i===2?'結尾':token===' '?'␣':token);
  button.disabled=i==null||i===2||q.length+token.length>47;button.onclick=()=>{$('prompt').value+=token;forecast()};
  let tracks=element(row,'div','tracks'),nums=element(row,'div','numbers');
  for(let [j,t] of [p[i],oldP].entries()){
   let tr=element(tracks,'div','track'),fill=element(tr,'div',j?'fill old':'fill');fill.style.width=(t||0)*100+'%';
   element(nums,'div','',pct(t));
  }
 }
 if(old)highlight('pastText',q,write(ref,b));else $('pastText').textContent='對照模型的詞表沒有這些字。';
 highlight('newText',q,write(net,a));
}
function autoPrompt(){
 let first=$('corpus').value.split(/\r?\n/).map(s=>s.trim()).find(Boolean)||'';
 $('prompt').value=Array.from(first).slice(0,Math.min(14,Math.floor(Array.from(first).length*.6))).join('');
 forecast();
}
function prompts(){
 $('prompts').replaceChildren();
 let opts=$('source').value==='full'?['下雨天','大晴天','寒冷天','大風天','電腦室','放學後'].map((s,i)=>[s,i<4?s+rain.slice(3):i===4?'今天，小安在電腦室':'放學後，']):[];
 if(!opts.length){
  for(let line of $('corpus').value.split('\n').filter(s=>s.trim()).slice(0,16)){
   let prefix=Array.from(line.trim()).slice(0,Math.min(9,Math.ceil(Array.from(line.trim()).length*.6))).join('');
   if(!opts.some(o=>o[1]===prefix))opts.push([prefix,prefix]);if(opts.length===3)break;
  }
 }
 for(let [title,p] of opts){let b=element($('prompts'),'button','',title);b.dataset.prompt=p;b.onclick=()=>{$('prompt').value=p;forecast()}}
}
function download(file,text,type){
 let url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');
 a.download=file;a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
}
function save(){
 let s=run.list[idx];
 const data={format:'TinyGPT-class-1',text:run.text,info:run.info,prompt:$('prompt').value,
  history:run.list.slice(0,idx+1).map(({w,...r})=>r),initial:to64(run.list[0].w),weights:to64(s.w)};
 download('TinyGPT-step-'+s.step+'.json',JSON.stringify(data),'application/json');
}
function loadFile(data){
 if(data.format!=='TinyGPT-class-1'||typeof data.text!=='string'||!Array.isArray(data.history)||!data.history.length||data.history.length>100)throw Error('請選擇由訓練室匯出的實驗檔。');
 const {chars}=parseData(data.text),a=data.info;
 if(JSON.stringify(chars)!==JSON.stringify(a.chars)||!Number.isInteger(a.steps)||a.steps<1||a.steps>3000||![a.train,a.valid,a.seed,a.lr].every(Number.isFinite))throw Error('實驗設定或詞表與語料不符。');
 let list=data.history.map(({step,train,valid,ms})=>{
  if(!Number.isInteger(step)||step<0||step>a.steps||!Number.isFinite(train)||train<0||train>100||valid!==null&&!Number.isFinite(valid)||ms!==null&&!Number.isFinite(ms))throw Error('訓練紀錄不完整。');
  return point(step,train,valid,ms,null);
 });
 const check=instantiate(chars);
 list[0].w=from64(data.initial);list.at(-1).w=from64(data.weights);
 for(let w of [list[0].w,list.at(-1).w]){
  if(w.length!==check.w.length||w.some(x=>!Number.isFinite(x)||Math.abs(x)>100))throw Error('模型權重有誤。')
 }
 prior=snapshot();run={text:data.text,info:a,list};$('corpus').value=data.text;$('source').value=data.text===bundle.data?'full':'empty';
 $('steps').value=a.steps;$('seed').value=a.seed;$('lr').value=a.lr;
 $('prompt').value=String(data.prompt||'').slice(0,47);
 loadNet();updateText();prompts();show(list.length-1);label('已載入實驗');feedback('');
}
function askReplace(){
 return $('corpus').value===run.text||!$('corpus').value.trim()||confirm('目前有尚未訓練的修改，確定用新語料取代嗎？');
}
let previousPreset='full';
$('source').onchange=()=>{
 if(!askReplace()){$('source').value=previousPreset;return}
 previousPreset=$('source').value;let [text,q,fr,to]=corpus[previousPreset];$('corpus').value=text;$('prompt').value=q;$('find').value=fr;$('to').value=to;
 updateText();prompts();forecast();feedback('');
 if(!text)$('corpus').focus();
};
$('corpus').oninput=()=>{updateText();feedback('');$('source').value=previousPreset='empty';prompts()};
$('change').onclick=()=>{
 let f=$('find').value,t=$('to').value,a=$('corpus').value;
 if(!f||f===t){feedback('請輸入不同的尋找和替換文字。');return}
 let parts=a.split(f);if(parts.length===1){feedback('語料內找不到「'+f+'」。');return}
 $('corpus').value=parts.join(t);updateText();$('editNote').textContent='已替換 '+(parts.length-1)+' 處，按「開始訓練」更新模型。';
 feedback('');let i=$('corpus').value.indexOf(t);$('corpus').scrollTop=Math.max(0,$('corpus').value.slice(0,i).split('\n').length-3)*28.5;
 if($('source').value!=='full')prompts();
};
$('defaults').onclick=()=>{$('steps').value=360;$('seed').value=42;$('lr').value='0.003';$('speed').value=170;feedback('')};
$('run').onclick=start;
$('pause').onclick=()=>{
 if(!busy||!work)return;
 paused=!paused;work.postMessage({cmd:paused?'pause':'resume'});
 if(!paused){following=true;show(run.list.length-1)}
 label(paused?'已暫停':'訓練中',true);controls()
};
$('stop').onclick=()=>{stopTraining('已結束，保留最新快照');show(run.list.length-1)};
$('timeline').oninput=()=>{following=false;show(refs[+$('timeline').value])};
$('latest').onclick=()=>{following=true;show(run.list.length-1)};
$('compareWith').onchange=()=>{changeRef();forecast()};
$('prompt').oninput=forecast;$('auto').onclick=autoPrompt;
$('temp').oninput=()=>{$('tempVal').textContent=(+$('temp').value).toFixed(1)};
$('sample').onclick=()=>{let q=$('prompt').value;highlight('sampled',q,write(net,encode(net,q),+$('temp').value))};
$('save').onclick=save;$('open').onclick=()=>$('modelFile').click();$('import').onclick=()=>$('txtFile').click();
$('download').onclick=()=>download('TinyGPT-corpus.txt',$('corpus').value,'text/plain;charset=utf-8');
for(let id of ['txtFile','modelFile'])$(id).onchange=async e=>{
 let file=e.target.files[0];e.target.value='';if(!file||busy)return;
 try{
  if(file.size>(id==='txtFile'?1200000:6000000))throw Error('檔案太大，請使用較小的文字檔或本頁匯出的實驗。');
  let text=await file.text();if(busy||!askReplace())return;
  if(id==='modelFile'){loadFile(JSON.parse(text));previousPreset=$('source').value}
  else{if(text.includes('\uFFFD'))throw Error('請使用 UTF-8 文字檔。');$('corpus').value=text;$('corpus').oninput();autoPrompt()}
 }catch(e){feedback('無法匯入。'+e.message)}
};
$('guide').onclick=()=>$('help').showModal();$('close').onclick=()=>$('help').close();
window.addEventListener('resize',draw);
/*ATTJS*/
/*TFJS*/
/*BPJS*/
/*GENJS*/
/*EMBEDJS*/
try{$('corpus').value=run.text;loadNet();updateText();prompts();show(run.list.length-1);controls()}
catch(e){feedback('請改用支援 WebAssembly SIMD 的新版瀏覽器。'+e.message)}

if(net){
 const att=location.hash==='#attention'||(!location.hash&&document.documentElement.hasAttribute('data-attention'));
 const tf=location.hash==='#transformer'||(!location.hash&&document.documentElement.hasAttribute('data-tf'));
 const bp=location.hash==='#backward'||(!location.hash&&document.documentElement.hasAttribute('data-bp'));
 const gen=location.hash==='#generate'||(!location.hash&&document.documentElement.hasAttribute('data-gen'));
 labUI.toggle(!gen&&!bp&&!tf&&!att&&(location.hash==='#vectors'||document.documentElement.hasAttribute('data-vectors')),att,tf,bp,gen);
}
