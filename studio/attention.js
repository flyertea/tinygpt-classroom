// A view of the trained model's forward buffers. Keep the causal triangle only:
// the unused upper half in Wasm may contain data from an earlier pass.
function captureHead(net,ids,layer,head){
 const e=net.e,n=ids.length;
 net.ids.set(ids);
 if(e.pass(n,0)!==0)throw Error('無法計算，請檢查句子長度及詞表。');
 const read=(field,offset,length)=>Array.from(new Float32Array(e.memory.buffer,e.inspect(layer,field)+offset*4,length));
 const each=f=>Array.from({length:n},(_,i)=>f(i));
 const rows=(field,width)=>each(i=>read(field,i*width,width));
 const vectors=part=>each(i=>read(2,i*192+part*64+head*16,16));
 const tri=field=>each(i=>read(field,(i*4+head)*48,i+1));
 const maps=Array.from({length:3},(_,part)=>{
  const first=part*64+head*16;
  return {weight:Array.from({length:16},(_,r)=>read(6,(first+r)*64,64)),bias:read(6,192*64+first,16)};
 });
 const raw=tri(3);
 return {ids,layer:layer+1,head:head+1,input:rows(0,64),normalized:rows(1,64),
  projections:{Q:maps[0],K:maps[1],V:maps[2]},Q:vectors(0),K:vectors(1),V:vectors(2),
  raw,scaled:raw.map(row=>row.map(x=>x/4)),weights:tri(4),output:each(i=>read(5,i*64+head*16,16))};
}
const attUI=(()=>{
 const sentence='下雨天，小明出門前會帶雨傘。';
 const tabs=Array.from($('attTabs').children);
 let q=11,k=1,stage=0,dim=0,kind='Q',data=null,model=null,last=null,signature='',tokens=[],seq='',currentText='';
 const text=(id,t)=>$(id).textContent=t;
 const clear=id=>{let el=$(id);el.replaceChildren();return el};
 const fmt=(n,p=5)=>(Math.abs(n)<.5*10**-p?0:n).toFixed(p);
 const percent=n=>n===0?'0%':n===1?'100%':n<.00005?'<0.01%':n>.99995?'>99.99%':fmt(n*100,2)+'%';
 const token=i=>i===0?'始':tokens[i]===' '?'␣':tokens[i];
 const tag=i=>token(i)+' · '+i;
 const loc=i=>'「'+token(i)+'」位置 '+i;
 const visible=()=>k<=q;
 const weight=(i,j)=>j<=i?data.weights[i][j]:0;
 function preset(){
  const demo=Array.from(sentence).every(c=>net.index.has(c));
  $('attText').value=demo?sentence:run.text.split(/\r?\n/).map(s=>s.trim()).find(Boolean);
  q=demo?11:Array.from($('attText').value).length;k=Math.min(1,q);
 }
 function selectors(){
  for(let id of ['attQ','attK']){
   const el=clear(id);
   tokens.forEach((_,i)=>el.add(new Option(tag(i),i)));
  }
 }
 function refresh(){
  if($('att').hidden||!net||!run.list[idx]?.w)return;
  if(model!==run){
   model=run;
   if(!$('attText').value||Array.from($('attText').value).some(c=>!net.index.has(c)))preset();
   last=null;
  }
  const item=run.list[idx];
  text('attStep',(busy?(paused?'暫停':'訓練中'):run.info.example?'示例':'本輪')+' · 第 '+item.step+' 步');
  $('attRange').max=refs.length-1;$('attRange').value=refs.indexOf(idx);
  $('attRange').disabled=busy&&!paused||refs.length<2;
  $('attStart').disabled=idx===0||busy&&!paused;$('attEnd').disabled=idx===run.list.length-1;
  $('attPause').hidden=!busy;text('attPause',paused?'繼續':'暫停');
  seq=$('attText').value;
  const chars=Array.from(seq),missing=[...new Set(chars.filter(c=>!net.index.has(c)))];
  const warning=!chars.length?'請輸入一句話，或按「示例句」。':missing.length?'詞表中沒有「'+missing.join('、')+'」。請改用已學過的字，或先更新語料並重訓。':chars.length>47?'最多 47 個字元。':'';
  text('attWarning',warning);$('attPanels').hidden=!!warning;$('attExport').disabled=!!warning;
  if(warning)return;
  const key=JSON.stringify([seq,$('attLayer').value,$('attHead').value]);
  if(last!==item||signature!==key){
   let changed=seq!==currentText||!last;
   data=captureHead(net,encode(net,seq),+$('attLayer').value,+$('attHead').value);
   tokens=['〈開頭〉',...chars];q=Math.min(q,chars.length);k=Math.min(k,chars.length);
   if(changed)selectors();
   last=item;signature=key;currentText=seq;
   drawMap(changed);
  }
  render();
 }
 function drawMap(changed){
  const el=clear('attMap'),n=tokens.length;
  el.style.gridTemplateColumns='repeat('+(n+1)+',minmax(0,1fr))';
  el.style.setProperty('--min',((n+1)*18-2)+'px');el.style.setProperty('--max',((n+1)*42-2)+'px');
  element(el,'span','origin','Q/K');
  for(let j=0;j<n;j++)element(el,'span','ka',token(j)).title='來源 '+loc(j);
  for(let i=0;i<n;i++){
   element(el,'span','qa',token(i)).title='查詢 '+loc(i);
   for(let j=0;j<n;j++){
    const masked=j>i,a=weight(i,j),btn=element(el,'button',masked?'masked':'');
    const t=loc(i)+' → '+loc(j)+'　'+(masked?'被遮罩，權重 0':percent(a));
    btn.title=t;btn.setAttribute('aria-label',t);
    btn.dataset.q=i;btn.dataset.k=j;
    if(!masked)btn.style.background='rgb('+[39,65,185].map((c,m)=>Math.round([241,245,254][m]*(1-a)+c*a)).join(',')+')';
   }
  }
  if(changed)reveal()
 }
 function reveal(){
  const sc=$('mapScroll'),btn=$('attMap').querySelector('[data-q="'+q+'"][data-k="'+k+'"]');
  if(!btn)return;
  const r=btn.getBoundingClientRect(),p=sc.getBoundingClientRect();
  if(r.left<p.left+24||r.right>p.right)sc.scrollLeft+=r.left-p.left-p.width/2;
  if(r.top<p.top+24||r.bottom>p.bottom)sc.scrollTop+=r.top-p.top-p.height/2;
 }
 function render(){
  $('attQ').value=q;$('attK').value=k;
  const map=$('attMap');
  map.querySelectorAll('.active,.selected,.qrow').forEach(el=>el.classList.remove('active','selected','qrow'));
  map.querySelectorAll('.qa')[q].classList.add('active');map.querySelectorAll('.ka')[k].classList.add('active');
  map.querySelectorAll('[data-q="'+q+'"]').forEach(el=>el.classList.add('qrow'));
  map.querySelector('[data-q="'+q+'"][data-k="'+k+'"]').classList.add('selected');
  const a=data.weights[q],top=a.indexOf(Math.max(...a));
  text('attPct',percent(weight(q,k)));
  text('attSummary',visible()?(top===k?loc(q)+' 分給 '+loc(k)+' 的權重是 '+percent(a[k])+'，在這一行最高。':loc(q)+' 分給 '+loc(k)+' 的權重是 '+percent(a[k])+'。本行權重最高的是 '+loc(top)+'，佔 '+percent(a[top])+'。'):loc(k)+' 在查詢位置 '+q+' 之後。因果遮罩令它的權重為 0。');
  text('attNote','注意力權重決定這個頭從各位置取用多少 V。它和下一字的預測機率不同，也不能單靠它解釋模型的答案。');
  showStage()
 }
 const content=$('attContent');
 const explain=t=>text('attExplain',t);
 const formula=(t,to=content)=>element(to,'div','att-formula',t);
 const hint=t=>element(content,'div','att-note',t);
 function table(parent,head,rows,active,choose,causal=false){
  const box=element(parent,'div','att-table'),table=element(box,'table',''),tr=element(element(table,'thead',''),'tr','');
  for(let h of head)element(tr,'th','',h);
  const body=element(table,'tbody','');
  rows.forEach((cells,j)=>{
   const row=element(body,'tr',(j===active?'active ':'')+(causal&&j>q?'future':''));
   cells.forEach((c,col)=>{
    const cell=element(row,'td','');
    if(!col&&choose){let b=element(cell,'button','',c);b.onclick=()=>choose(j)}
    else if(typeof c==='function')c(cell);else cell.textContent=c;
   })
  });
  const row=body.children[active];
  if(row&&box.clientHeight&&row.getBoundingClientRect().bottom>box.getBoundingClientRect().bottom)box.scrollTop=row.getBoundingClientRect().top-box.getBoundingClientRect().top-box.clientHeight/2;
 }
 function vector(title,key,v,handler){
  const outer=element(content,'div','att-vector'),color=key==='Q'?'qcol':key==='K'?'kcol':'vcol';
  element(outer,'h3',color,title);
  const cells=element(outer,'div','att-values');
  let peak=Math.max(.00001,...v.map(Math.abs));
  const rgb=key==='Q'?'52,82,204':key==='K'?'0,121,105':'171,76,28';
  v.forEach((x,d)=>{
   let b=element(cells,'button',d===dim&&(key===kind||key==='Z')?'active':'',fmt(x,3));
   b.style.background='rgba('+rgb+','+(.055+.22*Math.abs(x)/peak)+')';b.title=key+' 第 '+(d+1)+' 維　'+x;
   b.setAttribute('aria-label',b.title);b.onclick=()=>handler(d)
  })
 }
 function projections(){
  explain((data.layer===1?'先將詞元向量和位置向量相加。':'這一層接收第 1 層的輸出。')+'每個位置的 64 維輸入經 LayerNorm 正規化，再用三組學到的權重和偏置產生 Q、K、V。每組 64 維分成 4 個頭，每個頭有 16 維。');
  const titles={Q:'查詢 Query　用來尋找匹配的資訊',K:'鍵 Key　用來與查詢比對',V:'值 Value　提供要加權的內容'};
  for(let key of ['Q','K','V']){
   const i=key==='Q'?q:k;
   vector(key+' · '+tag(i)+'　'+titles[key],key,data[key][i],d=>{kind=key;dim=d;showStage()})
  }
  const i=kind==='Q'?q:k,x=data.normalized[i],map=data.projections[kind],w=map.weight[dim],bias=map.bias[dim];
  const title=kind+' 的第 '+(dim+1)+' 維';
  formula(title+' = 64 組「輸入 × 權重」之和 ＋ 偏置\n= '+fmt(x[0],4)+' × ('+fmt(w[0],4)+') + … + ('+fmt(bias)+') ≈ '+fmt(data[kind][i][dim],7));
  const more=element(content,'details','');element(more,'summary','','點選上方數值，展開核對 '+title+' 的 64 項計算');
  table(more,['維','正規化前','正規化後','權重','乘積'],x.map((v,j)=>[j+1,fmt(data.input[i][j]),fmt(v),fmt(w[j]),fmt(v*w[j],7)]),-1);
 }
 function dot(){
  explain('把查詢 '+loc(q)+' 的 Q 和來源 '+loc(k)+' 的 K 對齊。每一維相乘，將 16 個乘積加起來。分數可以是負數，還未變成權重。');
  let sum=0;
  const rows=data.Q[q].map((v,j)=>{
   let x=data.K[k][j];sum+=v*x;
   return [j+1,fmt(v,6),fmt(x,6),fmt(v*x,6),fmt(sum,6)]
  });
  table(content,['維','Q','K','乘積','累加'],rows,dim,j=>{dim=j;showStage()});
  formula('第 '+(dim+1)+' 維　'+rows[dim][1]+' × ('+rows[dim][2]+') ≈ '+rows[dim][3]+'\nQ · K = Σ Qᵣ Kᵣ ≈ '+fmt(visible()?data.raw[q][k]:sum,7));
  hint(visible()?'點選維度編號，查看該項對點積的貢獻。由於浮點運算次序不同，累加末位可能略有差異。':'這是用真實 Q 和 K 試算的假設值。模型會跳過未來位置，這個值不參與注意力。')
 }
 function choose(j){k=j;render();reveal()}
 function mask(){
  explain('每個頭有 16 維。點積除以 √16 = 4，減少維度增多令分數差距過大的影響。生成時只能看自己和前文，所以把未來位置的分數視為負無窮大。');
  formula(visible()?'縮放分數 = Q · K ÷ √16\n'+fmt(data.raw[q][k],6)+' ÷ 4 ≈ '+fmt(data.scaled[q][k],6):'來源位置 '+k+' > 查詢位置 '+q+'\n遮罩後的分數 = −∞，因此 exp(−∞) = 0');
  table(content,['位置','點積','除以 4','遮罩後'],tokens.map((_,j)=>j>q?[tag(j),'跳過','跳過','−∞']:[tag(j),fmt(data.raw[q][j]),fmt(data.scaled[q][j]),fmt(data.scaled[q][j])]),k,choose,true);
  hint('只在第 '+q+' 行做比較。可用 '+(q+1)+' 個位置，遮住 '+(tokens.length-1-q)+' 個位置。模型在運算時直接跳過遮住的格子。')
 }
 function soft(){
  const scores=data.scaled[q],m=Math.max(...scores),exp=scores.map(s=>Math.exp(s-m)),total=exp.reduce((x,y)=>x+y,0);
  explain('Softmax 將同一行的分數換成總和為 1 的權重。先減去本行最大值 m 以保持數值穩定，再算 e 的次方，最後各自除以總和。');
  formula('m = '+fmt(m,6)+'　 Σ exp(s − m) ≈ '+fmt(total,6)+'\n'+(visible()?'exp('+fmt(scores[k],5)+' − ('+fmt(m,5)+')) ÷ '+fmt(total,5)+' ≈ '+percent(weight(q,k)):'exp(−∞) ÷ '+fmt(total,5)+' = 0'));
  table(content,['位置','分數 s','exp(s − m)','注意力權重'],tokens.map((_,j)=>[tag(j),j>q?'−∞':fmt(scores[j]),j>q?'0':fmt(exp[j]),cell=>{
    let t=element(cell,'span','mini');element(t,'i','').style.width=100*weight(q,j)+'%';cell.append(percent(weight(q,j)))
  }]),k,choose,true);
  hint('本行未取整的權重加總約為 '+fmt(data.weights[q].reduce((x,y)=>x+y,0),6)+'。未來位置不分到權重。')
 }
 function output(){
  explain('每個位置的 V 有 16 維。把同一個注意力權重乘到該位置的每一維，再按維度加總。點下方數值，逐一查看各位置的貢獻。');
  vector('此頭在 '+loc(q)+' 的 16 維輸出','Z',data.output[q],d=>{dim=d;showStage()});
  const val=data.V[k][dim],a=weight(q,k);
  formula('來源 '+tag(k)+'　'+fmt(a,6)+' × ('+fmt(val,6)+') ≈ '+fmt(a*val,6)+'\n第 '+(dim+1)+' 維輸出 = Σ 權重 × V 的第 '+(dim+1)+' 維 ≈ '+fmt(data.output[q][dim],7));
  table(content,['位置','權重','V 第 '+(dim+1)+' 維','加權貢獻'],tokens.map((_,j)=>[tag(j),fmt(weight(q,j),6),fmt(data.V[j][dim],6),fmt(weight(q,j)*data.V[j][dim],7)]),k,choose,true);
  hint('4 個頭的結果會拼成 64 維，經輸出投影後加回這一層的輸入，再進入後續計算。剛算出的 16 個數只屬於其中一個頭。')
 }
 function showStage(){
  const names=['Q、K、V 從哪裏來？','逐項計算點積','縮放分數與因果遮罩','用 Softmax 分配權重','加權合併 V'];
  tabs.forEach((el,i)=>el.setAttribute('aria-pressed',String(i===stage)));
  text('attHeading',names[stage]);text('attCount',(stage+1)+' / 5');
  $('attPrev').disabled=!stage;
  text('attNext',['計算點積 →','縮放與遮罩 →','計算權重 →','加權求和 →','重新演示 ↺'][stage]);
  content.replaceChildren();[projections,dot,mask,soft,output][stage]();
 }
 function go(n){stage=n;showStage();if($('attTabs').getBoundingClientRect().top<0)$('attRight').scrollIntoView({block:'start'})}
 tabs.forEach((el,i)=>el.onclick=()=>go(i));
 $('attPrev').onclick=()=>go(Math.max(0,stage-1));$('attNext').onclick=()=>go((stage+1)%5);
 $('attMap').onclick=e=>{if(!e.target.dataset.q)return;q=+e.target.dataset.q;choose(+e.target.dataset.k)};
 $('attQ').onchange=()=>{q=+$('attQ').value;render();reveal()};
 $('attK').onchange=()=>choose(+$('attK').value);
 $('attLayer').onchange=$('attHead').onchange=refresh;
 $('attText').oninput=refresh;
 $('attPreset').onclick=()=>{preset();refresh();reveal()};
 $('attPrompt').onclick=()=>{$('attText').value=$('prompt').value;q=Array.from($('attText').value).length;refresh();reveal()};
 $('attStart').onclick=()=>{following=false;show(0)};
 $('attEnd').onclick=()=>$('latest').click();
 $('attPause').onclick=()=>$('pause').click();
 $('attRange').oninput=()=>{following=false;show(refs[+$('attRange').value])};
 $('attExport').onclick=()=>download('TinyGPT-L'+data.layer+'-H'+data.head+'-step'+last.step+'.json',JSON.stringify({step:last.step,tokens,query:q,source:k,mask:'Only j <= i stored. Future scores are -Infinity and weights are zero.',...data}),'application/json');
 function inspect(prefix,l,h){
  $('attText').value=prefix;$('attLayer').value=l;$('attHead').value=h;
  q=Array.from(prefix).length;k=0;stage=0;refresh();
  if(prefix){k=data.weights[q].indexOf(Math.max(...data.weights[q]));render();reveal()}
 }
 return {refresh,inspect}
})();
