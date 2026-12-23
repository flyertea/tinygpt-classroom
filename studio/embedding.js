// Keep the lab on the exact weights selected by the training timeline.
const labUI=(()=>{
 let lesson=0,model=null,a=4,b=4,pos=1,dim=0,rows=[],lastA='',lastB='';
 const chars=s=>Array.from(s),name=i=>net.names[i]===' '?'␣':net.names[i],w=(i,weights=net.w)=>weights.subarray(i*64,i*64+64);
 const fix=(n,d=4)=>n==null?'未定義':(Math.abs(n)<.5*10**-d?0:n).toFixed(d);
 const put=(id,t)=>$(id).textContent=t;
 const blank=id=>{let el=$(id);el.replaceChildren();return el};
 function vecInfo(u,v){
  let aa=0,bb=0,d2=0,dot=0;
  for(let i=0;i<u.length;i++){aa+=u[i]**2;bb+=v[i]**2;d2+=(u[i]-v[i])**2;dot+=u[i]*v[i]}
  let ma=Math.sqrt(aa),mb=Math.sqrt(bb),cos=ma*mb?Math.max(-1,Math.min(1,dot/(ma*mb))):null;
  return {ma,mb,dot,d2,dist:Math.sqrt(d2),cos,angle:cos===null?null:180*Math.acos(cos)/Math.PI}
 }
 function findLine(i){
  const c=net.names[i];
  return rows.find(s=>s.includes('小明')&&s.includes(c))||rows.find(s=>s.includes(c))||c;
 }
 function useLine(){
  let line=findLine(a),k=chars(line).indexOf(net.names[a]);
  $('labText').value=chars(line).slice(0,k+1).join('');pos=k+1;
 }
 function prefix(){
  let line=findLine(a);$('prefix').value=line.slice(0,line.indexOf(net.names[a]));
 }
 function choose(i,j,loc){
  a=i;b=j;lastA=net.names[a];lastB=net.names[b];
  $('pickA').value=i;$('pickB').value=j;
  if(loc!=null)pos=loc;
  else{let k=chars($('labText').value).indexOf(lastA);if(k===-1)useLine();else pos=k+1}
  prefix();refresh()
 }
 function sync(){
  model=run;rows=run.text.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  a=net.index.get(lastA)??net.index.get('傘')??net.index.get(chars(rows[0])[0])??4;
  b=net.index.get(lastB)??net.index.get('巾')??net.index.get('衣')??(a===4&&net.names.length>5?5:4);
  if(a===b&&net.names.length>5)b=a===4?5:4;
  lastA=net.names[a];lastB=net.names[b];
  for(let id of ['pickA','pickB']){
   let select=blank(id);
   for(let j=4;j<net.names.length;j++)select.add(new Option(name(j)+' · '+j,j));
   select.value=id==='pickA'?a:b;
  }
  useLine();prefix()
 }
 function refresh(){
  if($('lab').hidden||!net||!run.list[idx]?.w)return;
  if(model!==run)sync();
  let step=run.list[idx].step;
  put('labStatus',(busy?(paused?'暫停':'訓練中'):run.info.example?'示例':'本輪')+' · 第 '+step+' 步');
  $('labRange').max=refs.length-1;$('labRange').value=refs.indexOf(idx);
  $('labRange').disabled=busy&&!paused||refs.length<2;
  $('rewind').disabled=idx===0||busy&&!paused;$('endStep').disabled=idx===run.list.length-1;
  $('hold').hidden=!busy;put('hold',paused?'繼續':'暫停');
  put('labTip',lesson===1&&$('space').value==='demo'?'二維練習只改變箭頭。切回「真實向量」即可比較所選的字。':['點選句子中的字來更換 A。切到「向量距離」可比較 A 和 B。','試試把 A 和 B 選成同一個字，再看距離和角度。','點選左欄的近鄰作為 B，看看它接在 A 後面的機率。'][lesson]);
  put('labInfo',(run.info.example?'示例只有起點與終點兩組權重。':'本輪可查看 '+refs.length+' 組權重。')+' 數值經四捨五入，計算使用未取整的權重。');
  put('nextLesson',['下一步　向量距離 →','下一步　近鄰與預測 →','回到詞嵌入 ↺'][lesson]);
  if(lesson===0)lookup();else if(lesson===1)math();else peers();
 }
 function split(){
  const s=chars($('labText').value),k=s.findIndex(c=>net.index.has(c));
  if(k<0){pos=0;refresh();return}
  const same=s.indexOf(net.names[a]),loc=same<0?k:same;
  choose(net.index.get(s[loc]),b,loc+1)
 }
 function lookup(){
  const t=chars($('labText').value),strip=blank('strip');let misses=0;
  t.forEach((c,j)=>{
   let id=net.index.get(c),button=element(strip,'button','tok'+(pos===j+1?' active':''),c===' '?'␣':c);
   element(button,'span','',id??'未知');button.title='位置 '+(j+1);
   if(id==null){misses++;button.disabled=true}else button.onclick=()=>choose(id,b,j+1)
  });
  put('stripNote',!pos?'請輸入詞表中的字。下方仍顯示所選的 A。':misses?'灰色字不在本輪詞表中，請加入語料後重訓。':'字下方是詞元編號（ID）。試點選句子中兩個相同的字。');
  let box=blank('lookup');
  for(let [label,value] of [['字元',name(a)],['詞元編號',a],['查表','第 '+(a+1)+' 列'],['取得向量','64 維']]){
   if(box.childNodes.length)element(box,'span','','→');
   const item=element(box,'div','');element(item,'small','',label);element(item,'strong','',value)
  }
  put('storage','本輪嵌入表有 '+net.names.length+' 列 × 64 欄，共 '+format(net.names.length*64)+' 個 32 位元浮點數。編號由 0 開始，0 至 3 留給特殊詞元。原始碼中可用 word.weight['+a+'] 取得這一列。');
  put('gridTitle','「'+name(a)+'」的 64 維向量');
  const grid=blank('matrix'),v=w(a);
  v.forEach((num,i)=>{
   let cell=element(grid,'button',dim===i?'active':'',fix(num,3));
   const factor=Math.min(1,Math.abs(num)/.11),rgb=num<0?[189,72,27]:[52,76,202];
   cell.style.background='rgb('+rgb.map(x=>Math.round(247+(x-247)*factor)).join(',')+')';
   cell.style.color=factor>.65?'white':'#152541';
   cell.title='第 '+(i+1)+' 維　'+num;cell.setAttribute('aria-label',cell.title);
   cell.onclick=()=>{dim=i;grid.querySelector('.active').classList.remove('active');cell.classList.add('active');detail()}
  });
  detail()
 }
 function detail(){
  const num=w(a)[dim],old=w(a,run.list[0].w)[dim];
  put('picked','第 '+(dim+1)+' 維　起點 '+fix(old,7)+' → 目前 '+fix(num,7)+'\n改變量 '+(num>old?'+':'')+fix(num-old,7)+'　｜　向量長度 '+fix(vecInfo(w(a),w(a)).ma,5));
  if(!pos){put('addition','請先點選一個字。');put('positionTip','');return}
  let p=w(net.names.length+pos)[dim];
  put('addition','第 '+(dim+1)+' 維　詞元向量 ＋ 位置 '+pos+' 的向量\n'+fix(num,7)+' + ('+fix(p,7)+') ≈ '+fix(Math.fround(num+p),7));
  const other=chars($('labText').value).findIndex((c,j)=>j+1!==pos&&c===net.names[a]);
  put('positionTip',other<0?'在句子中再輸入一次「'+name(a)+'」，比較兩個位置的結果。':'同一個「'+name(a)+'」在位置 '+(other+1)+' 加上位置向量後，第 '+(dim+1)+' 維是 '+fix(Math.fround(num+w(net.names.length+other+1)[dim]),7)+'。')
 }
 function plot(u,v,manual){
  const svg=blank('plane'),max=Math.max(...u.map(Math.abs),...v.map(Math.abs),.000001);
  const limit=manual?10:Math.ceil(max*1.18*100)/100,scale=132/limit;
  function shape(tag,attrs,label){
   let el=document.createElementNS('http://www.w3.org/2000/svg',tag);
   for(let k in attrs)el.setAttribute(k,attrs[k]);if(label!=null)el.textContent=label;svg.append(el);return el;
  }
  const line=(x1,y1,x2,y2,stroke,width=1,dash='')=>shape('line',{x1,y1,x2,y2,stroke,'stroke-width':width,'stroke-dasharray':dash});
  const text=(x,y,msg,fill='#566783')=>shape('text',{x,y,fill,'font-size':12,'text-anchor':'middle'},msg);
  const tick=t=>manual?t:fix(t,3);
  for(let i=-2;i<=2;i++){
   const col=i===0?'#8597b2':'#dfe6f1',d=i*66;
   line(68+d,28,68+d,292,col);line(68,160-d,332,160-d,col);
   text(200+d,310,tick(i*limit/2));text(40,164-d,tick(i*limit/2))
  }
  let xy=vec=>[200+scale*vec[0],160-scale*vec[1]],A=xy(u),B=xy(v);
  line(...A,...B,'#bf601f',2,'5 4');
  function arrow([x,y],color,letter,offset){
   let angle=Math.atan2(y-160,x-200),len=Math.hypot(x-200,y-160);
   line(200,160,x,y,color,2.6);
   if(len>10)shape('polygon',{points:'0,0 -10,4 -10,-4',fill:color,transform:'translate('+x+' '+y+') rotate('+(angle*180/Math.PI)+')'});
   shape('circle',{cx:x,cy:y,r:3.2,fill:color});text(x+offset,y-7,letter,color)
  }
  if(Math.hypot(...u)>Math.hypot(...v)){arrow(A,'#4055ca','A',-11);arrow(B,'#007b70','B',11)}
  else{arrow(B,'#007b70','B',11);arrow(A,'#4055ca','A',-11)}
  let box=blank('coords');[u,v].forEach((z,k)=>element(box,'span','',(k?'B':'A')+(manual?'':' '+name(k?b:a))+' ('+z.map(x=>manual?x:fix(x,5)).join(', ')+')'));
  const m=vecInfo(u,v);
  put('planeText','橙色虛線的長度是 '+fix(m.dist)+'。'+(manual?'改變 B 的長度或方向，觀察右方數值。':'這是平面上的距離。其餘 62 維的差異在圖中看不到。'))
 }
 function math(){
  const manual=$('space').value==='demo',x=+$('dx').value,y=+$('dy').value;
  $('axes').hidden=manual;$('play').hidden=!manual;
  $('pickA').disabled=$('pickB').disabled=$('swap').disabled=manual;
  const u=manual?[3,4]:w(a),v=manual?[+$('bx').value,+$('by').value]:w(b);
  plot(manual?u:[u[x],u[y]],manual?v:[v[x],v[y]],manual);
  put('plotHint',manual?'練習數據。固定 A = (3, 4)，用滑桿改變 B。這些數值與模型權重無關。':'從真實的 64 維中選兩維，把它們當成平面座標。換軸只會改變這幅圖。');
  put('mathTitle',manual?'用兩個數練習計算':'用全部 64 維計算');
  const m=vecInfo(u,v),old=vecInfo(w(a,run.list[0].w),w(b,run.list[0].w));
  for(let [id,key,d] of [['dist','dist',4],['similar','cos',4],['angle','angle',1]]){
   const output=z=>fix(z,d)+(d===1&&z!==null?'°':'');
   put(id,output(m[key]));put(id+'0',manual?'二維練習':'起點 '+output(old[key]))
  }
  const f=n=>manual?String(n):fix(n);
  const first='('+f(u[0])+' − ('+f(v[0])+'))²',second='('+f(u[1])+' − ('+f(v[1])+'))²';
  put('sumSq','距離 = √[Σ (Aᵢ − Bᵢ)²]\n= √['+first+' + '+second+(manual?'':' + …')+']\n≈ √'+fix(m.d2,7)+' ≈ '+fix(m.dist,5));
  if(manual){
   put('sumSq','距離 = √[(3 − ('+v[0]+'))² + (4 − ('+v[1]+'))²]\n= √('+(3-v[0])**2+' + '+(4-v[1])**2+') ≈ '+fix(m.dist));
  }
  put('cosMath',m.cos===null?'零向量沒有方向，餘弦相似度和夾角未定義。':'相似度 = 內積 ÷ (A 的長度 × B 的長度)\n≈ '+fix(m.dot,7)+' ÷ ('+fix(m.ma,6)+' × '+fix(m.mb,6)+')\n≈ '+fix(m.cos,5));
  if(manual&&m.cos!==null)put('cosMath','內積 = 3 × ('+v[0]+') + 4 × ('+v[1]+') = '+m.dot+'\n長度 A = √(3² + 4²) = 5，長度 B ≈ '+fix(m.mb)+'\n相似度 ≈ '+m.dot+' ÷ (5 × '+fix(m.mb)+') ≈ '+fix(m.cos));
  let body=blank('parts');
  u.forEach((n,i)=>{let row=element(body,'tr','');for(let cell of [i+1,fix(n,6),fix(v[i],6),fix((n-v[i])**2,7),fix(n*v[i],7)])element(row,'td','',cell)})
 }
 function bar(box,i,value,label,interactive=false,signed=false){
  let row=element(box,'div','ordered'),button=element(row,interactive?'button':'strong',interactive&&i===b?'active':'',i===2?'結尾':name(i));
  if(interactive)button.onclick=()=>{$('pickB').value=b=i;lastB=net.names[b];refresh()};
  let track=element(row,'i',''),fill=element(track,'u',value<0?'neg':'');
  if(signed){track.style.background='linear-gradient(90deg,#edf1fa 49.7%,#93a2b7 49.7% 50.3%,#edf1fa 50.3%)';fill.style.left=(50+Math.min(0,value)*50)+'%'}
  fill.style.width=(signed?50:100)*Math.min(1,Math.abs(value))+'%';
  element(row,'span','',label)
 }
 function peers(){
  const cosine=$('measure').value==='cos',rank=[];
  for(let i=4;i<net.names.length;i++){
   if(i===a)continue;
   let m=vecInfo(w(a),w(i)),score=cosine?m.cos:m.dist;
   if(score!=null)rank.push({i,score})
  }
  rank.sort((x,y)=>cosine?y.score-x.score:x.score-y.score);
  put('neighborHint','以「'+name(a)+'」的 64 維向量比較，排除自己和特殊符號。'+(cosine?'分數越高，方向越相近。中線為 0。':'距離越小，兩點越近。最長的條代表詞表中最遠的字。'));
  let box=blank('neighbors');
  for(let {i,score} of rank.slice(0,5))bar(box,i,cosine?score:score/(rank.at(-1).score||1),fix(score),true,cosine);
  let k=rank.findIndex(x=>x.i===b);
  put('pairRank',!rank.length?'沒有其他可比較的字。':a===b?'A 和 B 相同，已從排名中排除。':k<0?'無法計算這個字的相似度。':'「'+name(b)+'」在 '+rank.length+' 個字中排第 '+(k+1)+'，'+(cosine?'餘弦相似度':'距離')+'為 '+fix(rank[k].score)+'。');
  const examples=blank('examples');
  for(let i of new Set([a,b])){
   let s=findLine(i),k=s.indexOf(net.names[i]),line=element(examples,'p','',s.slice(0,k));
   element(line,'mark','',name(i));line.append(s.slice(k+net.names[i].length))
  }
  prediction()
 }
 function prediction(){
  let s=$('prefix').value,seq=encode(net,s+net.names[a]);
  let context=blank('context');context.append(s);element(context,'b','',name(a));context.append('　→　？');
  const box=blank('probs');put('probMath','');
  if(seq.includes(3)||seq.length>48){put('nextNote','請使用詞表中已有的字，前文最多 46 個字元。');return}
  const p=predict(net,seq),candidates=p.map((_,i)=>i).filter(i=>i===2||i>=4).sort((i,j)=>p[j]-p[i]);
  for(let i of candidates.slice(0,5))bar(box,i,p[i],pct(p[i]));
  let top=candidates[0];
  put('nextNote','最可能接寫「'+name(top)+'」。字 B「'+name(b)+'」的機率是 '+pct(p[b])+'。改變前文但保留 A，再看看兩邊哪個排名會變。');
  let z=net.scores[top],total=candidates.reduce((acc,i)=>acc+Math.exp(net.scores[i]-z),0);
  put('probMath','最高分 z = '+fix(z,5)+'。計算時所有分數先減去最高分以保持數值穩定。\n最高機率 = exp(0) ÷ Σ exp(分數 − z)\n≈ 1 ÷ '+fix(total,6)+' ≈ '+pct(p[top]))
 }
 function select(n){
  lesson=n;
  for(let i=0;i<3;i++){$('lesson'+i).hidden=i!==n;$('tab'+i).setAttribute('aria-pressed',String(i===n))}
  if(n!==1)$('pickA').disabled=$('pickB').disabled=$('swap').disabled=false;
  refresh()
 }
 function toggle(on,attention=false,tf=false,bp=false,gen=false){
  if(!gen)genUI.stop();
  $('gen').hidden=!gen;put('goGen',gen?'← 訓練與預測':'文本生成 →');
  $('bp').hidden=!bp;put('goBP',bp?'← 訓練與預測':'反向傳播 →');
  $('tf').hidden=!tf;put('goTf',tf?'← 訓練與預測':'Transformer →');
  $('att').hidden=!attention;put('goAtt',attention?'← 訓練與預測':'注意力實驗室 →');
  $('lab').hidden=!on;$('trainingPage').hidden=on||attention||tf||bp||gen;
  put('switchPage',on?'← 訓練與預測':'詞嵌入實驗室 →');
  put('pageTitle',gen?'文本生成':bp?'反向傳播':tf?'Transformer':attention?'注意力實驗室':on?'詞嵌入實驗室':'本機訓練室');
  document.title='TinyGPT ｜'+$('pageTitle').textContent;
  if(gen)genUI.refresh();else if(bp)bpUI.refresh();else if(tf)tfUI.refresh();else if(attention)attUI.refresh();else if(on)select(lesson);else draw();
  window.scrollTo(0,0)
 }
 for(let i=0;i<3;i++)$('tab'+i).onclick=()=>select(i);
 $('goGen').onclick=()=>toggle(false,false,false,false,$('gen').hidden);
 $('goBP').onclick=()=>toggle(false,false,false,$('bp').hidden);
 $('goTf').onclick=()=>toggle(false,false,$('tf').hidden);
 $('goAtt').onclick=()=>toggle(false,$('att').hidden);
 $('switchPage').onclick=()=>toggle($('lab').hidden);
 $('nextLesson').onclick=()=>{select((lesson+1)%3);scrollTo(0,0)};
 $('labRange').oninput=()=>{following=false;show(refs[+$('labRange').value])};
 $('rewind').onclick=()=>{following=false;show(0)};
 $('endStep').onclick=()=>$('latest').click();
 $('hold').onclick=()=>$('pause').click();
 $('pickA').onchange=()=>choose(+$('pickA').value,b);
 $('pickB').onchange=()=>{b=+$('pickB').value;lastB=net.names[b];refresh()};
 $('swap').onclick=()=>choose(b,a);
 $('labText').oninput=split;
 $('usePrompt').onclick=()=>{$('labText').value=$('prompt').value;split()};
 $('space').onchange=refresh;
 for(let [key,other,start] of [['dx','dy',0],['dy','dx',1]]){
  for(let i=0;i<64;i++)$(key).add(new Option('第 '+(i+1)+' 維',i));
  $(key).value=start;
  $(key).onchange=()=>{if($(key).value===$(other).value)$(other).value=(+$(key).value+1)%64;refresh()}
 }
 for(let [id,x,y] of [['parallel',6,8],['orthogonal',-4,3],['opposite',-3,-4]]){
  $(id).onclick=()=>{$('bx').value=x;$('by').value=y;refresh()}
 }
 $('bx').oninput=$('by').oninput=refresh;
 $('measure').onchange=refresh;$('prefix').oninput=prediction;
 $('restoreContext').onclick=()=>{prefix();prediction()};
 $('exportVec').onclick=()=>{
  let lines=['step,token_id,token,unicode,'+Array.from({length:64},(_,i)=>'d'+(i+1)).join(',')];
  for(let i=4;i<net.names.length;i++){
   // Do not emit user-supplied characters as spreadsheet formulas.
   const token=/^[=+@\-\s]$/u.test(net.names[i])?'':net.names[i];
   lines.push([run.list[idx].step,i,'"'+token.replaceAll('"','""')+'"','U+'+net.names[i].codePointAt(0).toString(16).toUpperCase().padStart(4,'0'),...w(i)].join(','))
  }
  download('TinyGPT-embeddings-'+run.list[idx].step+'.csv','\uFEFF'+lines.join('\r\n'),'text/csv;charset=utf-8')
 };
 return {refresh,toggle}
})();
