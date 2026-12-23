// Sort by descending score, breaking ties by token ID. Exclude PAD/BOS/UNK.
// The sampler is deterministic given the logits, settings and draw in [0,1).
function sampleTrace(scores,T,K,P,u){
 if(!Number.isFinite(T)||T<0||!Number.isInteger(K)||K<0||!(P>0&&P<=1)||!(u>=0&&u<1))throw Error('抽樣參數超出範圍');
 const ranked=Array.from(scores,(z,id)=>({id,z})).filter(x=>x.id===2||x.id>=4).sort((a,b)=>b.z-a.z||a.id-b.id);
 const max=ranked[0].z;
 let rawSum=0,tempSum=0;
 for(let [i,x] of ranked.entries()){
  x.rank=i+1;x.raw=Math.exp(x.z-max);rawSum+=x.raw;
  x.temp=T===0?Number(i===0):Math.exp((x.z-max)/T);tempSum+=x.temp;
 }
 const keptK=T===0?1:Math.min(K||ranked.length,ranked.length);
 let massK=0;
 for(let x of ranked){
  x.raw/=rawSum;x.temp/=tempSum;
  if(x.rank<=keptK)massK+=x.temp;
 }
 let cumulative=0,keptP=keptK;
 for(let x of ranked){
  x.k=x.rank<=keptK?x.temp/massK:0;
  cumulative+=x.k;
  x.cumulative=x.rank>=keptK?1:Math.min(1,cumulative);
  if(P<1&&x.cumulative>=P&&x.rank<keptP)keptP=x.rank
 }
 const massP=ranked[keptP-1].cumulative;
 let edge=0,chosen=null;
 for(let x of ranked){
  x.final=x.rank<=keptP?x.k/massP:0;
  x.lo=edge;
  edge=x.rank>=keptP?1:Math.min(1,edge+x.final);
  x.hi=edge;
  if(chosen===null&&u<edge)chosen=x;
 }
 return {T,K,P,u,max,rawSum,tempSum,keptK,keptP,massK,massP,ranked,chosen:chosen.id}
}
const genUI=(()=>{
 const example={classroom:'今天，小明在電腦室',rain:'下雨天，小明出門前會帶',place:'下雨天，小明出門前會帶雨傘，再走到',blank:''};
 let stage=0,model=null,base=null,history=[],drawIndex=0,manual=null,selected=null,expanded=false,auto=null,result=null,context='',done='',valid=false;
 const buttons=Array.from($('gPipeline').children),colors=['#354dc0','#047765','#98501d','#7852ad','#316991','#a83d5b','#58647e'];
 const set=(id,t)=>$(id).textContent=t,clear=id=>{let el=$(id);el.replaceChildren();return el};
 const add=(el,tag,text='',cls='')=>element(el,tag,cls,text);
 const label=id=>id===2?'結尾':net.names[id]===' '?'␣':net.names[id];
 const fmt=(v,p=5)=>v!==0&&Math.abs(v)<10**(1-p)?v.toExponential(3):v.toFixed(p);
 const percent=x=>x===0?'0%':x===1?'100%':x<.00005?'<0.01%':x>.99995?'>99.99%':(x*100).toFixed(2)+'%';
 const idList=s=>encode(net,s);
 const settings=()=>({T:+$('gTemp').value,K:+$('gK').value,P:+$('gP').value});
 function atDraw(n){
  const next=rng(+$('gSeed').value);let u=next();
  for(let i=0;i<n;i++)u=next();return u
 }
 function nextScores(s){
  const ids=idList(s);
  if(ids.length>48||ids.includes(3))throw Error('前文超出範圍或含有未知字元。');
  net.ids.set(ids);net.e.pass(ids.length,0);
  return Array.from(net.scores)
 }
 function stop(){
  if(auto!==null)clearTimeout(auto);auto=null;set('gAuto','▶ 連續生成')
 }
 function reset(){
  stop();history=[];drawIndex=0;manual=null;selected=null;done='';expanded=false;
  $('gRace').hidden=true
 }
 function chosen(r){return r.ranked.find(x=>x.id===r.chosen)}
 function changedModel(){
  const item=run.list[idx];
  if(!item?.w||!net)return false;
  if(base!==item||model!==run){
   if(model!==run){
    const cap=net.names.length-3;
    $('gK').max=$('gKNum').max=cap;
    $('gK').value=Math.min(+$('gK').value,cap);$('gKNum').value=$('gK').value;
    set('gKMax','最多 '+cap+' 個');
    if(idList($('gText').value).includes(3))$('gText').value=fromCorpus();
    model=run
   }
   base=item;reset();return true
  }
  return false
 }
 function fromCorpus(){
  let s=run.text.split(/\r?\n/).map(t=>t.trim()).find(Boolean)||'';
  return Array.from(s).slice(0,Math.floor(Array.from(s).length*.55)).join('')
 }
 function refresh(){
  if($('gen').hidden||!net||!run.list[idx]?.w)return;
  const changed=changedModel(),locked=busy&&!paused;
  set('gBase',(busy?(paused?'暫停':'訓練中'):run.info.example?'示例':'本輪')+' · 第 '+base.step+' 步');
  $('gRange').max=refs.length-1;$('gRange').value=refs.indexOf(idx);
  $('gRange').disabled=locked||refs.length<2;$('gStart').disabled=locked||idx===0;$('gEnd').disabled=idx===run.list.length-1;
  $('gHold').hidden=!busy;set('gHold',paused?'繼續訓練':'暫停訓練');
  if(changed||!valid)render();
  controls();
 }
 function controls(){
  const locked=busy&&!paused;
  for(const id of ['gCommit','gAuto','gCompare'])$(id).disabled=!!done||locked;
  for(const id of ['gTemp','gK','gKNum','gP','gDraw','gU','gDefaults'])$(id).disabled=!!done;
  $('gUndo').disabled=!history.length;
  $('gDraw').disabled=$('gU').disabled=!!done||result?.T===0;
  if(locked)set('gStatus','按「暫停訓練」固定當前權重後，就能逐字生成。')
 }
 function render(){
  const prompt=$('gText').value,seed=+$('gSeed').value;
  const unseen=[...new Set(Array.from(prompt).filter(c=>!net.index.has(c)))];
  const error=Array.from(prompt).length>47?'前文最多 47 個字元。':unseen.length?'目前詞表沒有「'+unseen.join('、')+'」。請選「從語料取句」或加入新語料後重訓。':$('gSeed').value===''||!Number.isInteger(seed)||seed<0||seed>999999?'種子須為 0 至 999999 的整數。':'';
  set('gWarn',error);valid=!error;$('gValid').hidden=!valid;
  if(!valid){stop();return}
  context=prompt+history.filter(h=>h.chosen!==2).map(h=>net.names[h.chosen]).join('');
  if(done)result=history.at(-1);
  else{
   const {T,K,P}=settings(),u=manual??atDraw(drawIndex);
   result={...sampleTrace(nextScores(context),T,K,P,u),prefix:context,drawIndex,manual:manual!==null}
  }
  const r=result,win=chosen(r);
  if(!r.ranked.some(x=>x.id===selected))selected=win.id;
  const sentence=clear('gSentence');
  add(sentence,'span',prompt||'〈開頭〉');
  history.forEach((h,i)=>{
   let b=add(sentence,'button',h.chosen===2?'〈結尾〉':label(h.chosen),'gPast');b.title='回到第 '+(i+1)+' 步之前';b.onclick=()=>rewind(i)
  });
  if(!done){add(sentence,'em','→');add(sentence,'span',label(win.id)+'　'+percent(win.final),'gPreview')}
  set('gStatus',done?done+'　下方保留最後一次抽樣。按「退一步」可重新選擇。':'已接寫 '+history.filter(h=>h.chosen!==2).length+' 個詞元。綠框為下一個候選，按「生成一個詞元」才會加入前文。');
  set('gTVal',r.T===0?'貪心':r.T.toFixed(2));set('gPVal',r.P.toFixed(2));
  set('gTempNote',r.T===0?'直接取分數最高的一項，跳過隨機抽樣。':'首選「'+label(r.ranked[0].id)+'」由 '+percent(r.ranked[0].raw)+' 變為 '+percent(r.ranked[0].temp)+'。');
  set('gKNote',r.T===0?'貪心模式只保留一個候選。':'保留 '+r.keptK+' 項，共佔 '+percent(r.massK)+'。重新分配至總和為 1。');
  set('gPNote','按機率由高至低，前 '+r.keptP+' 項累積至 '+percent(r.massP)+'。共留下 '+r.keptP+' 項。');
  $('gU').value=r.u;
  set('gCommit',r.chosen===2&&!done?'接受結尾':'生成一個詞元');
  stageView();bucket();logView();controls();if($('gRepeat').open)frequency();
  if(!$('gRace').hidden&&!done)compare()
 }
 function table(root,headers,rows,classes=[],focus=-1){
  const box=add(root,'div','','gScroll'),t=add(box,'table'),head=add(add(t,'thead'),'tr');
  headers.forEach((s,i)=>add(head,'th',s,i===focus?'gFocus':''));
  const body=add(t,'tbody');
  rows.forEach((r,j)=>{
   const tr=add(body,'tr','',classes[j]||'');
   r.forEach((x,i)=>{
    const cell=add(tr,'td','',i===focus?'gFocus':'');
    if(typeof x==='function')x(cell);else cell.textContent=x
   })
  });return box
 }
 function bar(v,cls='',off=''){
  return cell=>{
   if(off){cell.classList.add('gOff');cell.textContent=off;return}
   const span=add(cell,'span','','gDist '+cls);
   add(span,'i').style.width=v*100+'%';cell.append(percent(v));
   if(cls==='last')cell.classList.add('gOn')
  }
 }
 function stageView(){
  const r=result,win=chosen(r),s=r.ranked.find(x=>x.id===selected)||win;
  buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===stage)));
  $('gBack').disabled=!stage;set('gCount',stage+1+' / 5');
  set('gNext',['調溫 →','篩選 K →','累積 P →','抽樣 →','重新演示 ↺'][stage]);
  const visible=expanded?r.ranked.slice():r.ranked.slice(0,6);
  if(!expanded)for(let x of [s,win])if(!visible.includes(x))visible.push(x);
  visible.sort((a,b)=>a.rank-b.rank);
  const classes=visible.map(x=>(x===s?'gSelected ':'')+(x===win?'gWinner':''));
  const container=$('gTable'),scroll=container.querySelector('.gScroll')?.scrollTop||0;
  const box=table(clear('gTable'),['排名 · 詞元','Logit','原機率','溫度後','Top-K 後','累積','最終機率'],visible.map(x=>[
    cell=>{cell.append(x.rank+' ');const b=add(cell,'button',label(x.id));b.onclick=()=>{selected=x.id;stageView()};b.title='ID '+x.id+'，查看此項的計算'},
    fmt(x.z,3),bar(x.raw,'raw'),bar(x.temp),bar(x.k,'',x.rank>r.keptK?'剔除':''),
    x.rank>r.keptK?'—':percent(x.cumulative),bar(x.final,'last',x.rank>r.keptP?'剔除':'')
  ]),classes,[2,3,4,5,6][stage]);
  if(expanded)box.scrollTop=scroll;
  set('gMore',expanded?'收起候選':'查看全部 '+r.ranked.length+' 項');
  set('gTitle',['模型分數 → Softmax','溫度改變機率的集中程度','Top-K 按排名篩選','Top-P 按累積機率篩選','用一個數選出下一個詞元'][stage]);
  const token='「'+label(s.id)+'」',max=r.max;
  let desc,formula;
  if(stage===0){
   desc='每次接寫都會重新計算前文。候選依 Logit 由高至低排列，相同分數按 ID 由小至大。點表中的字可核對計算。';
   formula=token+'　exp('+fmt(s.z,4)+' − ('+fmt(max,4)+')) ÷ '+fmt(r.rawSum,6)+' ≈ '+percent(s.raw)
  }else if(stage===1){
   desc='正溫度 T 會把每個分數除以 T，再做 Softmax。低於 1 讓機率更集中，高於 1 讓分布更平坦。正溫度不會改變排名。';
   formula=r.T===0?'T = 0 採用貪心策略，直接選「'+label(win.id)+'」，不做除法。':token+'　exp(('+fmt(s.z,4)+' − ('+fmt(max,4)+')) ÷ '+r.T+') ÷ '+fmt(r.tempSum,6)+' ≈ '+percent(s.temp)
  }else if(stage===2){
   desc='本頁先做 Top-K，再做 Top-P。K = 0 表示不限制。保留的機率除以其總和，使下一步的累積機率由 0 到 1。';
   formula=token+'　排名 '+s.rank+(s.rank<=r.keptK?'，'+percent(s.temp)+' ÷ '+percent(r.massK)+' ≈ '+percent(s.k):'，未獲保留，機率變為 0。')
  }else if(stage===3){
   const prev=r.keptP===1?0:r.ranked[r.keptP-2].cumulative;
   desc='按 Top-K 後的機率累加，保留達到門檻所需的最少項數，包括跨過門檻的那一項。P = 1 時保留全部剩餘候選。';
   formula='前 '+(r.keptP-1)+' 項 '+percent(prev)+' → 前 '+r.keptP+' 項 '+percent(r.massP)+'，門檻 '+percent(r.P)+'\n'+token+(s.rank<=r.keptP?'　'+percent(s.k)+' ÷ '+percent(r.massP)+' ≈ '+percent(s.final):' 已被剔除，機率為 0。')
  }else{
   desc=r.T===0?'貪心模式直接選最高分。':'在 [0, 1) 均勻抽一個數。每段寬度等於候選機率，落在哪段就選哪一項。把新詞元加入前文，再執行一次模型。';
   formula=r.T===0?'選取「'+label(win.id)+'」。':fmt(win.lo,7)+' ≤ '+fmt(r.u,7)+' < '+fmt(win.hi,7)+'　→　「'+label(win.id)+'」'
  }
  set('gExplain',desc);set('gCalc',formula)
 }
 function bucket(){
  const r=result,w=chosen(r),box=clear('gSegments');
  for(const x of r.ranked.slice(0,r.keptP)){
   const labelText=label(x.id)+' '+percent(x.final),s=add(box,'span',x.final>.14?labelText:x.final>.06?label(x.id):'');
   s.style.flex='0 0 '+(100*x.final)+'%';s.style.background=colors[(x.rank-1)%colors.length];
   s.title=labelText+'　['+fmt(x.lo,6)+', '+fmt(x.hi,6)+')'
  }
  $('gMarker').hidden=r.T===0;$('gMarker').style.left=(100*r.u)+'%';
  set('gMatch',(r.T===0?'貪心選擇':(r.manual?'手動':'抽樣數')+' u = '+fmt(r.u,6))+'　→　「'+label(w.id)+'」');
  set('gInterval',r.T===0?'把溫度調至大於 0 即可抽樣。':'拖動滑桿試選其他區間。'+label(w.id)+' 的區間為 ['+fmt(w.lo,7)+', '+fmt(w.hi,7)+')，包括左端，不包括右端。')
 }
 function logView(){
  $('gHistory').hidden=!history.length;
  if(!history.length)return;
  table(clear('gHistoryData'),['步數','詞元','T','K','P','原機率','最終機率','抽樣數','區間'],history.map((h,i)=>{
   const w=chosen(h);
   return [cell=>{let b=add(cell,'button','↶ '+(i+1));b.onclick=()=>rewind(i)},label(w.id),h.T,h.K||'全部',h.P,percent(w.raw),percent(w.final),h.T===0?'—':fmt(h.u,6),'['+fmt(w.lo,5)+', '+fmt(w.hi,5)+')']
  }).reverse())
 }
 function setOptions(T,K,P){
  $('gTemp').value=T;$('gK').value=K;$('gKNum').value=$('gK').value;$('gP').value=P;
 }
 function rewind(i){
  const h=history[i];if(!h)return;
  stop();history=history.slice(0,i);setOptions(h.T,h.K,h.P);
  done='';drawIndex=h.drawIndex;manual=h.manual?h.u:null;selected=null;
  $('gRace').hidden=true;render()
 }
 function commit(){
  if(!valid||done||busy&&!paused||$('gen').hidden){stop();return}
  history.push(result);
  if(result.chosen===2)done='抽到結尾，生成完成。';
  else if(Array.from(context).length>=47)done='已使用全部 48 個輸入位置，沒有下一個位置。';
  if(done)stop();
  drawIndex++;manual=null;selected=null;expanded=false;$('gRace').hidden=true;
  render()
 }
 function play(){
  if(auto!==null){stop();return}
  set('gAuto','Ⅱ 暫停生成');
  function loop(){
   auto=-1;commit();
   if(auto!==null)auto=setTimeout(loop,950)
  }
  loop()
 }
 function compare(){
  if(done||busy&&!paused||!valid)return;
  $('gRace').hidden=false;
  const r=result;
  const variants=[['基準',1,0,1],['只降低溫度',.45,0,1],['只提高溫度',1.8,0,1],['只用 Top-K',1,2,1],['只用 Top-P',1,0,.6],['目前設定',r.T,r.K,r.P]];
  set('gRaceGuide','從「'+(context||'開頭')+'」出發，第一步固定 u = '+fmt(r.u,6)+'，之後每一步共用相同的抽樣數，最多接寫 14 個詞元。前文一旦不同，後續的模型分數也會改變。');
  const rows=variants.map(([title,T,K,P])=>{
   let prefix=context,out=[],first;
   for(let i=0;i<14&&Array.from(prefix).length<48;i++){
    const t=sampleTrace(nextScores(prefix),T,K,P,i?atDraw(drawIndex+i):r.u);
    if(!i)first=t;
    out.push(t.chosen);
    if(t.chosen===2)break;
    prefix+=net.names[t.chosen]
   }
   return [title,T,K||'全部',P,first.keptP,label(first.chosen)+' · '+percent(chosen(first).final),cell=>{
    for(let [i,id] of out.entries())add(cell,i?'span':'b',id===2?'〈結尾〉':label(id));
    if(out.at(-1)!==2)cell.append('…')
   }]
  });
  table(clear('gRaceData'),['策略','T','K','P','首步候選數','首步抽中','接寫結果'],rows,['','','','','','gSelected'])
 }
 // This experiment repeatedly samples the same categorical distribution.
 // Use a fresh generator so it never consumes the sequence used for writing.
 let trials=1000;
 function frequency(){
  const box=clear('gRepeatData'),r=result,next=rng(+$('gSeed').value);
  const kept=r.ranked.slice(0,r.keptP),counts=kept.map(()=>0);
  for(let i=0;i<trials;i++){
   let u=next(),left=0,right=kept.length-1;
   while(left<right){
    let mid=(left+right)>>1;
    if(u<kept[mid].hi)right=mid;else left=mid+1
   }
   counts[left]++
  }
  $('gTrials').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(+b.value===trials)));
  set('gRepeatNote','固定前文「'+(r.prefix||'開頭')+'」及目前分布，由種子 '+$('gSeed').value+' 重新取 '+trials+' 個均勻分布的抽樣數。每次只抽下一個詞元，不把它接回句子。');
  const info=kept.slice(0,10).map((x,i)=>[label(x.id),bar(x.final,'raw'),counts[i],bar(counts[i]/trials,'last')]);
  if(kept.length>10){
   const count=counts.slice(10).reduce((sum,x)=>sum+x,0);
   info.push(['其餘 '+(kept.length-10)+' 項',bar(1-kept[9].hi,'raw'),count,bar(count/trials,'last')])
  }
  table(box,['候選','理論機率','抽中次數','實測比例'],info)
 }
 $('gRepeat').ontoggle=()=>{if($('gRepeat').open&&valid){stop();frequency()}};
 $('gTrials').querySelectorAll('button').forEach(b=>b.onclick=()=>{stop();trials=+b.value;frequency()});

 function record(r){
  return {...r,chosenToken:net.names[r.chosen],ranked:r.ranked.map(x=>({...x,token:net.names[x.id]}))}
 }
 function exportData(){
  const content={format:'TinyGPT-sampling-1',modelStep:base.step,vocabulary:net.names,seed:+$('gSeed').value,
   prompt:$('gText').value,text:context,reason:done||null,steps:history.map(record),preview:done?null:record(result)};
  download('TinyGPT-generation-'+base.step+'.json',JSON.stringify(content),'application/json')
 }
 function chooseStage(i){stage=i;stageView()}
 for(const [i,b] of buttons.entries())b.onclick=()=>chooseStage(i);
 $('gNext').onclick=()=>chooseStage((stage+1)%5);$('gBack').onclick=()=>chooseStage(Math.max(0,stage-1));
 $('gMore').onclick=()=>{expanded=!expanded;stageView()};
 $('gU').oninput=()=>{stop();manual=+$('gU').value;selected=null;render()};
 $('gDraw').onclick=()=>{stop();manual=null;drawIndex++;selected=null;render()};
 $('gSeed').onchange=()=>{
  if(!Number.isInteger(+$('gSeed').value)||!$('gSeed').value||+$('gSeed').value<0||+$('gSeed').value>999999)$('gSeed').value=42;
  reset();render()
 };
 $('gTemp').oninput=$('gP').oninput=$('gK').oninput=()=>{stop();$('gKNum').value=$('gK').value;selected=null;render()};
 $('gKNum').onchange=()=>{stop();$('gK').value=Math.max(0,Math.round(+$('gKNum').value));$('gKNum').value=$('gK').value;selected=null;render()};
 $('gDefaults').onclick=()=>{stop();setOptions(1.2,4,.8);selected=null;render()};
 $('gCompare').onclick=()=>{stop();compare();$('gRace').scrollIntoView({block:'nearest'})};
 $('gClose').onclick=()=>$('gRace').hidden=true;
 $('gExport').onclick=exportData;
 $('gText').oninput=()=>{reset();render()};
 $('gExample').onchange=()=>{
  let key=$('gExample').value;if(!key)return;
  $('gText').value=key==='corpus'?fromCorpus():key==='prompt'?$('prompt').value:example[key];
  $('gExample').value='';reset();render()
 };
 $('gReset').onclick=()=>{reset();render()};$('gUndo').onclick=()=>rewind(history.length-1);
 $('gCommit').onclick=()=>{stop();commit()};$('gAuto').onclick=play;
 $('gStart').onclick=()=>{following=false;show(0)};$('gEnd').onclick=()=>$('latest').click();
 $('gRange').oninput=()=>{following=false;show(refs[+$('gRange').value])};$('gHold').onclick=()=>$('pause').click();
 return {refresh,stop}
})();
