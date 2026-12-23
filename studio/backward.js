// One real AdamW update in a private engine. Keep all derivatives BEFORE the
// second forward pass overwrites its scratch buffers. e.pass accumulates sums.
function reverseStep(core,ids,focus,lr,step){
 const {e,w}=core,n=ids.length-1,V=core.scores.length,N=focus<0?n:1;
 const view=(ptr,len)=>new Float32Array(e.memory.buffer,ptr,len);
 const field=(l,f,len)=>view(e.backward_field(l,f),len);
 const copy=(l,f,len)=>field(l,f,len).slice();
 const state=(l,f,len)=>view(e.inspect(l,f),len).slice();
 const mean=arr=>arr.map(v=>v/N);
 const before=w.slice(),m0=copy(0,12,w.length),v0=copy(0,13,w.length);
 core.ids.set(ids);e.resetgrad();e.objective(focus);
 const loss=e.pass(n,3)/N;
 const g=mean(view(e.gradients(),w.length)),logits=copy(0,0,n*V),probs=copy(0,1,n*V);
 const dz=mean(view(e.scores(),n*V)),final=state(0,14,n*64),dFinal=mean(copy(0,2,n*64));
 const head=(e.inspect(0,21)-e.weights())/4;
 const layers=[0,1].map(l=>{
  const backward=(f,width=64)=>mean(copy(l,f,n*width));
  return {out:backward(3),dGelu:backward(4,256),dHidden:backward(5,256),dNorm2:backward(6),
    mid:backward(7),dJoined:backward(8),dqkv:backward(9,192),dNorm1:backward(10),input:backward(11),
    u:state(l,10,n*256),qkv:state(l,2,n*192),att:state(l,4,n*4*48),joined:state(l,5,n*64),x:state(l,0,n*64),
    finish:state(l,13,n*64),gamma:state(l,17,64)};
 });
 e.update(N,lr,1-.9**step,1-.999**step);
 const size=e.gradient_size()/N,clip=1/Math.max(1,size);
 const loss2=e.pass(n,4)/N,probs2=copy(0,1,n*V);
 if(![loss,loss2,size].every(Number.isFinite))throw Error('運算超出範圍，請重設副本。');
 return {ids,n,V,N,focus,step,lr,loss,loss2,size,clip,head,logits,probs,probs2,dz,final,dFinal,layers,
  before,after:w.slice(),g,m0,v0,m:copy(0,12,w.length),v:copy(0,13,w.length)}
}
const bpUI=(()=>{
 const names=['交叉熵損失','分數的梯度','輸出層權重','最終 LayerNorm','第 2 層 · 前饋網絡','第 2 層 · 注意力','第 1 層 · 前饋網絡','第 1 層 · 注意力','詞嵌入與位置向量','裁剪與 AdamW','更新前後比較'];
 const sentence='下雨天，小明上學前會帶雨傘，再走到河畔。';
 let base=null,privateNet=null,r=null,stage=0,d=0,q=17,head=0,source=1,unit=0,track='word',history=[],sig='',model=null;
 const work=$('bpWork'),add=(tag,cls,t,to=work)=>element(to,tag,cls,t),set=(id,t)=>$(id).textContent=t;
 const num=(x,p=6)=>x===0?'0':Math.abs(x)<10**(1-p)?x.toExponential(3):x.toFixed(p);
 const pct=x=>x===1?'100%':x===0?'0%':x>.999995?'>99.999%':x<.000005?'<0.001%':(x*100).toFixed(3)+'%';
 const sum=v=>v.reduce((s,x)=>s+x,0),length=v=>Math.sqrt(Array.from(v).reduce((s,x)=>s+x*x,0));
 const row=(v,i=q,width=64)=>Array.from(v.slice(i*width,(i+1)*width));
 const tag=id=>id===1?'始':id===2?'終':net.names[id]===' '?'␣':net.names[id];
 const tok=i=>tag(r.ids[i]),target=()=>r.ids[q+1],at=()=>q*r.V+target();
 const single=()=>$('bpMode').value==='single';
 const text=t=>add('p','',t),math=t=>add('div','bpMath',t);
 const title=(h,p)=>{set('bpTitle',h);set('bpIntro',p)};
 function button(t,fn,to=work){const b=add('button','',t,to);b.onclick=fn;return b}
 function more(title){let box=add('details','');add('summary','',title,box);return box}
 function stats(items){
  let box=add('div','tStats');
  for(let [t,v] of items)add('strong','',v,add('div','',t,box))
 }
 function table(headers,rows,active=-1,to=work,choose=null){
  const box=add('div','att-table','',to),tab=add('table','','',box),heading=add('tr','','',add('thead','','',tab));
  headers.forEach(x=>add('th','',x,heading));
  const body=add('tbody','','',tab);
  rows.forEach((cells,i)=>{
   let tr=add('tr',i===active?'active':'','',body);
   cells.forEach((v,j)=>{const cell=add('td','','',tr);if(typeof v==='function')v(cell);else if(j===0&&choose)button(v,()=>choose(i),cell);else cell.textContent=v})
  });
  if(active>=6&&box.clientHeight)box.scrollTop=body.children[active].getBoundingClientRect().top-box.getBoundingClientRect().top-box.clientHeight/2
 }
 function signed(x,max){
  return cell=>{let bar=add('span','bpMini','',cell),part=add('i','','',bar),w=max?Math.abs(x/max)*50:0;
   part.style.width=w+'%';part.style.left=(x<0?50-w:50)+'%';part.style.background=x<0?'#c45c23':'#3a59cf'}
 }
 function band(name,v,expanded=false,scale=null){
  let box=add('div','tBand'),line=add('div','tLine','',box),ix=expanded?unit:d;
  add('span','',name,line);add('code','','#'+(ix+1)+'　'+num(v[ix],7),line);
  let cells=add('div','tCells','',box),peak=scale||Math.max(1e-20,...v.map(Math.abs));
  v.forEach((x,i)=>{
   let b=button('',()=>{if(expanded)unit=i;else{d=i;head=Math.floor(d/16)}render()},cells);
   b.title=name+' · '+(i+1)+'　'+num(x,8);b.setAttribute('aria-label',b.title);b.classList.toggle('sel',i===ix);
   b.style.background='rgba('+(x<0?'196,83,29':'48,79,202')+','+(.06+.9*Math.abs(x)/peak)+')'
  })
 }
 function select(parent,title,options,value,fn){
  let label=add('label','',title+' ',parent),el=add('select','','',label);
  for(let [i,t] of options)el.add(new Option(t,i));el.value=value;el.onchange=()=>fn(el.value);return el
 }
 function score(i,post=false){return (post?r.probs2:r.probs)[i*r.V+r.ids[i+1]]}
 function cost(i,post=false){return -Math.log(score(i,post)+1e-30)}
 function tokenLoss(){
  title('模型在哪一個位置猜錯了？','把句子向左移一格就得到每個位置要預測的答案。位置 0 用開頭符號猜第一字，最後一字要猜結尾。正確答案的機率 p 越低，交叉熵 −ln(p) 越大。');
  let losses=Array.from({length:r.n},(_,i)=>cost(i)),max=Math.max(...losses,1e-12);
  stats([['用「'+tok(q)+'」預測','「'+tok(q+1)+'」'],['正確答案機率',pct(score(q))],['這一項的損失',num(losses[q])],[single()?'單項損失':'平均損失',num(r.loss)]]);
  add('h3','','每個答案的損失　·　點選柱子查看');
  const plot=add('div','bpPlot');
  losses.forEach((x,i)=>{
   const b=button('',()=>pick(i),plot);b.title='位置 '+i+' → '+tok(i+1)+'　'+num(x);
   b.className=i===q?'active':'';
   let bar=add('span','bAxis','',b);add('i','','',bar).style.height=(x/max*100)+'%';add('span','',tok(i+1),b)
  });
  math('位置 '+q+'　−ln('+num(score(q),8)+') ≈ '+num(losses[q],7)+'\n'+(single()?'只使用這個答案，其他柱子僅供比較。':'L = 全部損失之和 ÷ '+r.N+' ≈ '+num(sum(losses))+' ÷ '+r.N+' ≈ '+num(r.loss)));
  text('訓練使用完整詞表，包含四個特殊詞元。「始」和「終」是開頭與結尾。上方綠色是輸入位置，藍色是要猜的答案。');
  table(['位置','輸入','答案','機率','損失'],losses.map((x,i)=>[i,tok(i),tok(i+1),pct(score(i)),num(x)]),q,more('逐位置核對所有損失'),pick)
 }
 function logits(){
  title('第一個梯度　預測機率減正確標記','梯度表示一個數稍微增加時，損失會怎樣變。Softmax 和交叉熵合起來，對分數 z 的梯度是 (p − y) ÷ N。答案的 y 是 1，其他都是 0。');
  const p=row(r.probs,q,r.V),z=row(r.dz,q,r.V),order=p.map((_,i)=>i).sort((i,j)=>p[j]-p[i]),peak=Math.max(...z.map(Math.abs));
  math('「'+tok(q+1)+'」　∂L/∂z = ('+num(p[target()],8)+' − 1) ÷ '+r.N+' ≈ '+num(z[target()],8)+'\n這一行的梯度總和 ≈ '+sum(z).toFixed(7));
  table(['候選','分數 z','機率','y','負 ← 0 → 正','梯度'],order.map(i=>[tag(i),num(r.logits[q*r.V+i],4),pct(p[i]),i===target()?1:0,signed(z[i],peak),num(z[i],7)]),order.indexOf(target()));
  text('若只調整一個分數，沿負梯度走一小步會提高正確答案的分數。實際更新的是共享參數，所以不同位置的預測會一起改變。')
 }
 function output(){
  const j=target(),idx=r.head+j*64+d,parts=Array.from({length:r.n},(_,i)=>r.dz[i*r.V+j]*r.final[i*64+d]);
  title('輸出權重如何收到誤差信號？','線性層把最後的向量 h 轉成詞表分數。這裏追蹤答案「'+tag(j)+'」那一行的第 '+(d+1)+' 個權重。每個預測位置都使用同一行，梯度要相加。');
  band('最終向量 h',row(r.final));band('傳回 h 的梯度',row(r.dFinal));
  math('z = W h + b　→　∂L/∂W = 分數梯度 × 輸入\n位置 '+q+'　'+num(r.dz[at()],7)+' × ('+num(r.final[q*64+d],7)+') ≈ '+num(parts[q],8)+'\n全部位置加總 ≈ '+num(r.g[idx],8));
  let peak=Math.max(...parts.map(Math.abs));
  table(['位置','目標','分數梯度','輸入 h','貢獻','乘積'],parts.map((x,i)=>[i,tok(i+1),num(r.dz[i*r.V+j]),num(r.final[i*64+d]),signed(x,peak),num(x,7)]),q);
  const terms=row(r.dz,q,r.V).map((x,i)=>x*r.before[r.head+i*64+d]);
  math('傳回輸入的梯度 = Wᵀ × 分數梯度\n第 '+(d+1)+' 維　'+r.V+' 項相加 ≈ '+num(r.dFinal[q*64+d],8));
  table(['詞元','權重','分數梯度','乘積'],terms.map((v,i)=>[tag(i),num(r.before[r.head+i*64+d]),num(r.dz[q*r.V+i]),num(v,8)]),j,more('展開核對傳回輸入的梯度'))
 }
 function gradientMap(){
  const rows=[['輸出分數',r.dz,r.V],['最終向量',r.dFinal,64],['第 2 層輸出',r.layers[1].out,64],
   ['第 2 層中段',r.layers[1].mid,64],['第 1 層輸出',r.layers[0].out,64],
   ['第 1 層中段',r.layers[0].mid,64],['嵌入相加處',r.layers[0].input,64]];
  const matrix=rows.map(([,v,width])=>Array.from({length:r.n},(_,i)=>length(row(v,i,width))));
  const peak=Math.max(...matrix.flat(),1e-20);
  add('h3','','梯度怎樣從答案傳回前文？');
  text('由上往下看。每格是該位置整個梯度向量的長度，顏色越深表示越大。改選「只計選中的答案」，觀察哪些位置仍然收到梯度。');
  const box=add('div','bpMapBox'),map=add('div','bpMap','',box);
  map.style.gridTemplateColumns='94px repeat('+r.n+',minmax(21px,1fr))';
  add('strong','','輸入位置',map);
  for(let i=0;i<r.n;i++)add('span',i===q?'picked':'',tok(i),map).title='位置 '+i;
  let selected;
  const pickCell=(el,i,j)=>{
   if(selected)selected.classList.remove('active');selected=el;el.classList.add('active');
   set('bpMapDetail',rows[i][0]+' · 位置 '+j+'「'+tok(j)+'」　梯度長度 '+num(matrix[i][j],8))
  };
  rows.forEach(([label],i)=>{
   add('strong','',label,map);
   matrix[i].forEach((x,j)=>{
    const b=button('',()=>pickCell(b,i,j),map);
    b.style.background=x?'rgba(54,82,198,'+(.09+.91*Math.sqrt(x/peak))+')':'#f0f2f5';
    b.title=label+' · '+tok(j)+' · '+j+'　'+num(x,9);b.setAttribute('aria-label',b.title)
   })
  });
  add('div','','').id='bpMapDetail';pickCell(map.children[7*(r.n+1)+1+q],6,q);
  add('small','','點選格子可查看原值。灰色表示零，非零值以平方根色階呈現。')
 }
 function historyChart(){
  const lo=Math.min(...history),hi=Math.max(...history),range=hi-lo||1;
  add('h3','','副本損失曲線　·　第 0 至 '+(history.length-1)+' 步');
  let svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 610 145');svg.classList.add('bpLine');svg.setAttribute('role','img');svg.setAttribute('aria-label','副本每次更新後的損失');
  function shape(tag,attrs,t){
   let el=document.createElementNS(svg.namespaceURI,tag);
   for(let k in attrs)el.setAttribute(k,attrs[k]);if(t!=null)el.textContent=t;svg.append(el);return el
  }
  for(let i=0;i<=2;i++){
   let y=16+50*i;
   shape('line',{x1:100,x2:590,y1:y,y2:y,stroke:'#dbe3f1'});
   shape('text',{x:92,y:y+5,'text-anchor':'end',fill:'#4e5e80','font-size':13},num(hi-i*(hi-lo)/2,5))
  }
  const points=history.map((v,i)=>[100+490*i/(history.length-1),16+(hi-v)/range*100]);
  shape('polyline',{points:points.map(v=>v.join(',')).join(' '),fill:'none',stroke:'#3458ce','stroke-width':2.4});
  points.forEach(([x,y],i)=>{
   if(i%Math.max(1,Math.ceil(history.length/8))===0||i===history.length-1){
    shape('circle',{cx:x,cy:y,r:3,fill:'#2448b8'});
    if(i===history.length-1||x<557)shape('text',{x,y:137,'text-anchor':'middle',fill:'#405477','font-size':13},i)
   }
  });work.append(svg)
 }

 function norm(){
  title('梯度怎樣穿過 LayerNorm？','反向傳播按前向計算的相反次序運行。LayerNorm 的平均值和變異數由同一位置的 64 維共同決定，一個輸入值會影響多個輸出。');
  const b=r.layers[1],x=row(b.finish),avg=sum(x)/64,s=Math.sqrt(sum(x.map(n=>(n-avg)**2))/64+.00001),u=x.map(n=>(n-avg)/s);
  const dy=row(r.dFinal),h=dy.map((v,i)=>v*b.gamma[i]),mu=sum(h)/64,meanProd=sum(h.map((v,i)=>v*u[i]))/64;
  band('進入最終 LayerNorm 的梯度',dy);band('傳給第 2 層輸出的梯度',row(b.out));
  math('u = 標準化向量，s = √(變異數 + ε) ≈ '+num(s)+'\nh = 上游梯度 × γ　　第 '+(d+1)+' 維 h ≈ '+num(h[d])+'\n輸入梯度 = [h − 平均(h) − u × 平均(h × u)] ÷ s\n≈ ['+num(h[d])+' − ('+num(mu)+') − ('+num(u[d])+') × ('+num(meanProd)+')] ÷ '+num(s)+'\n≈ '+num(b.out[q*64+d],8));
  gradientMap();
  table(['反向路徑','此位置的梯度長度'],[['最終正規化前',length(row(b.out))],['第 2 層輸入',length(row(b.input))],['第 1 層輸入',length(row(r.layers[0].input))]].map(([s,x])=>[s,num(x,7)]));
  text('梯度長度是各維平方相加再開根號。反向傳播沿途可以放大或縮小梯度。')
 }
 function branches(label,up,combined){
  const branch=combined.map((v,i)=>v-up[i]),mx=Math.max(...up.concat(branch,combined).map(Math.abs),1e-15);
  add('h3','',label+'　·　殘差分支相加');
  band('直接路徑',up,false,mx);band('子層傳回的梯度',branch,false,mx);band('合併後的梯度',combined,false,mx);
  math('前向 y = x + F(x)　→　反向兩路梯度相加\n第 '+(d+1)+' 維　'+num(up[d],7)+' + ('+num(branch[d],7)+') ≈ '+num(combined[d],7))
 }
 function ffn(l){
  const b=r.layers[l],i=q*256+unit;
  title('第 '+(l+1)+' 層　逆向穿過前饋網絡','先通過第二個線性層的轉置，再乘上 GELU 在輸入處的斜率，最後經過第一個線性層和 LayerNorm 2。點選 256 個神經元中的一個，查看鏈式法則。');
  const t=b.u[i],a=b.dGelu[i],z=b.dHidden[i];
  band('傳到 GELU 輸出的梯度',row(b.dGelu,q,256),true);
  band('傳回 GELU 輸入的梯度',row(b.dHidden,q,256),true);
  const slope=geluPrime(t);
  math('神經元 '+(unit+1)+'　x = '+num(t)+'，GELU′(x) ≈ '+num(slope)+'\n上游梯度 × 局部斜率 = GELU 輸入的梯度\n'+num(a,8)+' × ('+num(slope)+') ≈ '+num(z,8));
  branches('前饋網絡及 LayerNorm 2',row(b.out),row(b.mid));
  text('兩條路徑的色格共用同一尺度。藍色是正值，橙色是負值。')
 }
 function geluPrime(x){
  const z=Math.abs(x)/Math.sqrt(2),t=1/(1+.3275911*z);
  const tail=.5*(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);
  return (x<0?tail:1-tail)+x*.3989422804*Math.exp(-x*x/2)
 }
 function attention(l){
  const b=r.layers[l],h=head*16,dy=row(b.dJoined).slice(h,h+16),y=row(b.joined).slice(h,h+16);
  const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
  const center=dot(dy,y),i=d%16;
  title('第 '+(l+1)+' 層　把梯度分回 Q、K、V','輸出投影把梯度傳回四個頭。V 按注意力權重分得梯度，Q 和 K 透過分數及 Softmax 影響分配方式。表格只顯示查詢位置 '+q+' 這一行對各來源的貢獻。');
  const controls=add('div','bpActions');
  select(controls,'注意力頭',[0,1,2,3].map(x=>[x,x+1]),head,x=>{head=+x;d=head*16+i;render()});
  select(controls,'頭內維度',Array.from({length:16},(_,j)=>[j,j+1]),i,x=>{d=h+(+x);render()});
  const data=Array.from({length:q+1},(_,j)=>{
   const offset=j*192+h,w=b.att[(q*4+head)*48+j],v=Array.from(b.qkv.slice(offset+128,offset+144));
   const da=dot(dy,v),ds=w*(da-center);
   return {w,da,ds,dv:w*dy[i],dq:ds*b.qkv[offset+64+i]/4,dk:ds*b.qkv[q*192+h+i]/4}
  });
  table(['來源','權重','∂L/∂分數','回到 V','回到 K','對 Q 的貢獻'],data.map((v,j)=>[tok(j)+' · '+j,pct(v.w),num(v.ds),num(v.dv),num(v.dk),num(v.dq)]),source,work,j=>{source=j;render()});
  const x=data[source];
  math('來源「'+tok(source)+'」　V 梯度貢獻 = 權重 × 頭輸出梯度\n'+num(x.w)+' × ('+num(dy[i],7)+') ≈ '+num(x.dv,8)+'\n縮放分數梯度 = 權重 × (權重梯度 − 加權平均)\n≈ '+num(x.w)+' × ('+num(x.da)+' − ('+num(center)+')) ≈ '+num(x.ds,8)+'\nQ 梯度 = Σ 分數梯度 × K ÷ 4 ≈ '+num(b.dqkv[q*192+h+i],8));
  text('K 和 V 可能同時被其他查詢使用。全部查詢累加後，所選來源的這一維 K 梯度為 '+num(b.dqkv[source*192+h+64+i],8)+'，V 梯度為 '+num(b.dqkv[source*192+h+128+i],8)+'。');
  branches('注意力及 LayerNorm 1',row(b.mid),row(b.input))
 }
 let embedId=null;
 function parameters(){
  const id=embedId??r.ids[q],j=target();
  return {word:{title:'詞嵌入「'+tag(id)+'」',offset:id*64},
    position:{title:'位置嵌入 '+q,offset:(r.V+q)*64},
    weight:{title:'輸出權重「'+tag(j)+'」',offset:r.head+j*64}}
 }
 function embeddingChoice(to){
  const options=[...new Set(r.ids.slice(0,-1))].map(id=>[id,tag(id)+' · ID '+id]);
  select(to,'輸入詞元',options,embedId??r.ids[q],x=>{embedId=+x;render()}).id='bpEmbedding'
 }
 function embedding(){
  const id=embedId??r.ids[q],b=r.layers[0],positions=[];
  r.ids.slice(0,-1).forEach((v,i)=>{if(v===id)positions.push(i)});
  title('同一個字的梯度匯入同一行','模型把詞元嵌入和位置嵌入相加，所以兩者都收到第 1 層輸入的梯度。同一個字在不同位置共用詞元向量，各位置的梯度會加在一起。');
  const line=add('div','bpActions');embeddingChoice(line);
  const repeated=r.ids.slice(0,-1).find((v,j)=>r.ids.indexOf(v)<j);
  if(repeated!=null)button('查看重複的「'+tag(repeated)+'」',()=>{embedId=repeated;render()},line);
  const rows=positions.map(i=>row(b.input,i)),max=Math.max(...rows.map(v=>Math.abs(v[d])));
  table(['輸入位置','輸入','第 '+(d+1)+' 維梯度','位置嵌入梯度','貢獻'],positions.map((p,i)=>[p,tok(p),num(rows[i][d],8),num(r.g[(r.V+p)*64+d],8),signed(rows[i][d],max)]));
  const group=row(r.g,id),weight=row(r.before,id),after=row(r.after,id);
  math('詞元「'+tag(id)+'」　ID '+id+'，出現 '+positions.length+' 次\n第 '+(d+1)+' 維　'+rows.map(v=>'('+num(v[d],7)+')').join(' + ')+' ≈ '+num(group[d],8));
  band('嵌入表中這一行的 64 個梯度',group);
  band('更新前的嵌入',weight);band('試算更新後的嵌入',after);
  text('只計一個答案時，該查詢之後的位置不會收到這個損失的梯度。即使梯度為零，AdamW 的權重衰減仍然可能改變參數。')
 }
 function chooser(){
  const line=add('div','bpActions');
  select(line,'參數',Object.entries(parameters()).map(([k,v])=>[k,v.title]),track,x=>{track=x;render()}).id='bpParam';
  if(track==='word')embeddingChoice(line);
  return parameters()[track]
 }
 function optimizer(){
  title('由梯度算出 AdamW 的更新量','先把所有參數的平均損失梯度合起來計算長度。若長度超過 1，就按同一比例縮小。AdamW 會保留梯度和梯度平方的移動平均，並對參數施加權重衰減。');
  const p=chooser(),i=p.offset+d,g=r.g[i]*r.clip;
  const mh=r.m[i]/(1-.9**r.step),vh=r.v[i]/(1-.999**r.step),step=mh/(Math.sqrt(vh)+1e-8);
  stats([['全模型梯度長度',num(r.size,5)],['裁剪倍數',num(r.clip,5)],['裁剪前',num(r.g[i],7)],['裁剪後 g',num(g,7)]]);
  math('副本第 '+r.step+' 步　'+p.title+'　第 '+(d+1)+' 維\nm = 0.9 × ('+num(r.m0[i])+') + 0.1 × g ≈ '+num(r.m[i],8)+'\nv = 0.999 × '+num(r.v0[i])+' + 0.001 × g² ≈ '+num(r.v[i],8)+'\n修正初始偏差　m̂ = m ÷ (1 − 0.9ᵗ) ≈ '+num(mh,7)+'\nv̂ = v ÷ (1 − 0.999ᵗ) ≈ '+num(vh,7));
  math('新值 = 舊值 − 學習率 × [m̂ ÷ (√v̂ + 10⁻⁸) + 0.01 × 舊值]\n≈ '+num(r.before[i],8)+' − '+r.lr+' × ['+num(step,7)+' + ('+num(.01*r.before[i],8)+')]\n≈ '+num(r.after[i],8));
  band('更新量 Δθ',Array.from({length:64},(_,j)=>r.after[p.offset+j]-r.before[p.offset+j]));
  text('梯度為正表示單獨增大這個參數會局部提高損失。實際步幅也受以往的梯度、平方平均及衰減影響。')
 }
 function results(){
  title('用更新後的模型再預測一次','對副本的全部 '+format(r.g.length)+' 個參數執行一次 AdamW，再用同一句、同一目標重新計算損失。下面展示這一步的實測結果。');
  const box=add('div','bpChange');
  add('strong','',num(r.loss,7),add('div','','更新前的損失',box));add('span','','→',box);add('strong','',num(r.loss2,7),add('div','','更新後的損失',box));
  const delta=r.loss2-r.loss;
  text('本步損失'+(delta>0?'上升 ':delta<0?'下降 ':'不變 ')+num(Math.abs(delta),7)+'。「'+tok(q+1)+'」的正確答案機率從 '+pct(score(q))+' 變成 '+pct(score(q,true))+'。單句損失下降不能證明其他句子也會改善。');
  const p=chooser(),i=p.offset+d,v=x=>Array.from(x.slice(p.offset,p.offset+64)),old=v(r.before),next=v(r.after),peak=Math.max(...old.concat(next).map(Math.abs),1e-12);
  band('更新前 · '+p.title,old,false,peak);band('更新後 · '+p.title,next,false,peak);band('差值 · 獨立色階',next.map((v,i)=>v-old[i]));
  table(['第 '+(d+1)+' 維','梯度','原值','新值','變化量'],Object.values(parameters()).map(({title,offset})=>{
   const k=offset+d;return [title,num(r.g[k],7),num(r.before[k],7),num(r.after[k],7),num(r.after[k]-r.before[k],8)]
  }),Object.keys(parameters()).indexOf(track));
  const actions=add('div','bpActions');
  const runAgain=button('在副本上再更新一步',()=>{advance();render()},actions);runAgain.id='bpAgain';runAgain.className='primary';runAgain.disabled=busy&&!paused;
  button('從原快照重做',()=>restart(),actions);
  if(history.length>2)historyChart();
  if(history.length>2)table(['副本步數','損失'],history.map((x,i)=>[i,num(x,8)]),history.length-1);
  table(['維度','梯度','原值','新值','變化量'],old.map((x,j)=>[j+1,num(r.g[p.offset+j],7),num(x,7),num(next[j],7),num(next[j]-x,8)]),d,more('查看全部 64 維的改變'))
 }
 function render(){
  set('bpCount',(stage+1)+' / 11');set('bpPart',(stage+1)+' / 11');
  set('bpTag','位置 '+q+'　「'+tok(q)+'」→「'+tok(q+1)+'」　/　N = '+r.N);
  set('bpStep','副本第 '+r.step+' 步 · '+(single()?'單一答案':'整句')+'試算');
  $('bpDim').parentElement.hidden=stage<2;$('bpDim').value=d;
  $('bpPrev').disabled=stage===0;set('bpNext',stage===10?'回到損失 ↺':names[stage+1]+' →');
  const rail=$('bpSteps');
  Array.from(rail.children).forEach((b,i)=>b.classList.toggle('active',stage===i));
  if(rail.scrollWidth>rail.clientWidth)rail.scrollLeft+=rail.children[stage].getBoundingClientRect().left-rail.getBoundingClientRect().left-6;
  const strip=$('bpStrip');strip.replaceChildren();
  r.ids.forEach((id,i)=>{
   let b=button(tag(id),()=>pick(i-1),strip);
   b.disabled=i===0;b.title=i?'位置 '+(i-1)+' 的答案':'開頭符號';b.className=i===q+1?'active':i===q?'before':'';
  });
  work.replaceChildren();
  [tokenLoss,logits,output,norm,()=>ffn(1),()=>attention(1),()=>ffn(0),()=>attention(0),embedding,optimizer,results][stage]()
 }
 function go(i){stage=i;render();if(innerWidth<861||$('bpMain').getBoundingClientRect().top<0)$('bpMain').scrollIntoView({block:'start'})}
 function pick(i){if(i===q)return;q=i;source=Math.min(q,source);embedId=null;if(single())refresh();else render()}
 function preset(fromCorpus=false){
  const use=!fromCorpus&&!encode(net,sentence).includes(3);
  $('bpText').value=use?sentence:run.text.split(/\r?\n/).map(x=>x.trim()).find(Boolean);
  q=use?17:Math.max(0,Array.from($('bpText').value).length-2);embedId=null;source=Math.min(q,1);
 }
 function advance(){
  const ids=[...encode(net,$('bpText').value),2];
  r=reverseStep(privateNet,ids,single()?q:-1,+$('bpLR').value,history.length||1);
  if(!history.length)history.push(r.loss);
  history.push(r.loss2)
 }
 function restart(){sig='';refresh()}
 function refresh(){
  if($('bp').hidden||!net||!run.list[idx]?.w)return;
  const item=run.list[idx],locked=busy&&!paused;
  set('bpBase',(busy?(paused?'暫停':'訓練中'):run.info.example?'示例':'本輪')+' · 第 '+item.step+' 步');
  $('bpRange').max=refs.length-1;$('bpRange').value=refs.indexOf(idx);
  $('bpRange').disabled=locked||refs.length<2;$('bpStart').disabled=locked||idx===0;$('bpEnd').disabled=idx===run.list.length-1;
  $('bpPause').hidden=!busy;set('bpPause',paused?'繼續':'暫停');
  if($('bpAgain'))$('bpAgain').disabled=locked;
  if(model!==run){model=run;privateNet=instantiate(run.info.chars);embedId=null;if(encode(net,$('bpText').value).includes(3))preset()}
  const s=$('bpText').value,c=Array.from(s),bad=[...new Set(c.filter(x=>!net.index.has(x)))];
  let err=!s.trim()?'請輸入一句話。':c.length>47?'一句最多 47 個字元。':bad.length?'目前的詞表沒有「'+bad.join('、')+'」。請改用示例句，或先把新字加入語料重訓。':'';
  set('bpWarn',err);$('bpValid').hidden=$('bpExport').disabled=!!err;
  if(err){set('bpStep','');sig='';return}
  q=Math.min(q,c.length);source=Math.min(source,q);
  const key=JSON.stringify([s,single()?q:-1,$('bpLR').value]);
  if(base===item&&sig===key)return;
  base=item;sig=key;
  privateNet.e.setup(net.names.length);setWeight(privateNet,item.w);history=[];
  try{advance();render()}catch(e){sig='';throw e}
 }
 function exportRecord(){
  const pack=(x,w=64)=>Array.from({length:r.n},(_,i)=>row(x,i,w));
  const gradFields=['out','dGelu','dHidden','dNorm2','mid','dJoined','dqkv','dNorm1','input'];
  let record={modelStep:base.step,sentence:$('bpText').value,ids:r.ids,vocabulary:net.names,focus:r.focus,selected:q,step:r.step,learningRate:r.lr,
    N:r.N,loss:r.loss,lossAfter:r.loss2,gradientNorm:r.size,clip:r.clip,history,logits:pack(r.logits,r.V),probabilities:pack(r.probs,r.V),
    afterProbabilities:pack(r.probs2,r.V),dLogits:pack(r.dz,r.V),dFinal:pack(r.dFinal),
    layers:r.layers.map(b=>Object.fromEntries(gradFields.map(key=>[key,pack(b[key],b[key].length/r.n)]))),
    parameters:{}};
  for(const [k,p] of Object.entries(parameters())){
   let data={name:p.title,offset:p.offset};
   for(const key of ['before','g','m0','v0','m','v','after'])data[key]=Array.from(r[key].slice(p.offset,p.offset+64));
   record.parameters[k]=data
  }
  download('TinyGPT-backward-'+base.step+'-'+r.step+'.json',JSON.stringify(record),'application/json')
 }
 names.forEach((n,i)=>{let b=button('',()=>go(i),$('bpSteps'));add('span','',String(i+1).padStart(2,'0'),b);b.append(n)});
 for(let i=0;i<64;i++)$('bpDim').add(new Option('第 '+(i+1)+' 維',i));
 $('bpDim').onchange=()=>{d=+$('bpDim').value;head=Math.floor(d/16);render()};
 $('bpPrev').onclick=()=>go(Math.max(stage-1,0));$('bpNext').onclick=()=>go((stage+1)%11);
 $('bpText').oninput=()=>{embedId=null;restart()};
 $('bpMode').onchange=$('bpLR').onchange=restart;
 $('bpExample').onclick=()=>{preset();restart()};$('bpCorpus').onclick=()=>{preset(true);restart()};
 $('bpReset').onclick=restart;$('bpStart').onclick=()=>{following=false;show(0)};
 $('bpEnd').onclick=()=>$('latest').click();$('bpRange').oninput=()=>{following=false;show(refs[+$('bpRange').value])};
 $('bpPause').onclick=()=>$('pause').click();$('bpExport').onclick=exportRecord;
 return {refresh}
})();
