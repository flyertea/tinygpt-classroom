// Read one causal prefix. Copy activations because a later pass reuses the Wasm buffers.
function traceForward(net,ids){
 const e=net.e,t=ids.length-1;
 net.ids.set(ids);
 if(e.pass(ids.length,0)!==0)throw Error('輸入長度或詞元有誤');
 const get=(l,f,start,n)=>Array.from(new Float32Array(e.memory.buffer,e.inspect(l,f)+4*start,n));
 const row=(l,f,n=64)=>get(l,f,n*t,n);
 const embed=i=>Array.from(net.w.slice(i*64,(i+1)*64));
 const layers=[0,1].map(l=>{
  const joined=row(l,5);
  return {input:row(l,0),norm1:row(l,1),heads:[0,1,2,3].map(h=>({
    weights:get(l,4,(t*4+h)*48,ids.length),output:joined.slice(h*16,h*16+16)})),
    joined,projected:row(l,7),residual1:row(l,8),norm2:row(l,9),expanded:row(l,10,256),
    activated:row(l,11,256),contracted:row(l,12),residual2:row(l,13)};
 });
 const logits=Array.from(net.scores);
 function soft(all){
  const allowed=i=>all||i===2||i>=4;
  const max=Math.max(...logits.filter((_,i)=>allowed(i)));
  const exp=logits.map((z,i)=>allowed(i)?Math.exp(z-max):0),total=exp.reduce((s,x)=>s+x,0);
  return {max,total,probabilities:exp.map(x=>x/total)}
 }
 return {ids,tokens:ids.map(i=>net.names[i]),position:t,word:embed(ids[t]),pos:embed(net.names.length+t),
  layers,finalNorm:row(0,14),vocabulary:net.names,logits,full:soft(true),generation:soft(false)};
}
const tfUI=(()=>{
 const startText='下雨天，小明出門前會帶',alternate='大晴天，小明出門前會帶';
 const block=['LayerNorm 1','多頭注意力','拼接與輸出投影','殘差相加 ①','LayerNorm 2','前饋網絡 FFN','殘差相加 ②'];
 const steps=['詞元與位置嵌入',...block,...block,'最終 LayerNorm','詞表分數 Logits','下一詞元機率'];
 const $t=(id,v)=>$(id).textContent=v,clear=id=>{let e=$(id);e.replaceChildren();return e};
 const fmt=(v,d=5)=>(Math.abs(v)<.5*10**-d?0:v).toFixed(d);
 const percent=v=>v===0?'0%':v===1?'100%':v<.000005?'<0.001%':v>.999995?'>99.999%':fmt(v*100,3)+'%';
 const sum=a=>a.reduce((s,x)=>s+x,0),top=a=>a.indexOf(Math.max(...a));
 const display=c=>c===' '?'␣':c;
 let d=0,unit=0,stage=0,layer=0,pos=0,selected=null,all=false,model=null,item=null,lastText=null,context='',a=null,second=alternate;
 const work=$('tfWork'),add=(tag,cls,value,parent=work)=>element(parent,tag,cls,value);
 const paragraph=t=>add('p','',t),calc=t=>add('div','tCalc',t);
 function stats(items){
  const line=add('div','tStats');
  for(const [key,val] of items){let box=add('div','',key,line);add('strong','',val,box)}
 }
 function flow(...labels){
  const line=add('div','tFlow');
  labels.forEach((t,i)=>{if(i)add('span','','→',line);add('b','',t,line)})
 }
 function choice(t,act,parent=work){
  let b=add('button','',t,parent);b.onclick=act;return b
 }
 function details(t){
  let el=add('details','');add('summary','',t,el);return el
 }
 function table(parent,heads,rows,active=-1,choose=null){
  const sc=add('div','att-table','',parent),tab=add('table','','',sc),title=add('tr','','',add('thead','','',tab));
  heads.forEach(t=>add('th','',t,title));
  let body=add('tbody','','',tab);
  rows.forEach((r,i)=>{
   let tr=add('tr',i===active?'active':'','',body);
   r.forEach((x,j)=>{let td=add('td','','',tr);if(typeof x==='function')x(td);else if(!j&&choose)choice(x,()=>choose(i),td);else td.textContent=x})
  });
  if(active>5&&sc.clientHeight)sc.scrollTop=body.children[active].getBoundingClientRect().top-sc.getBoundingClientRect().top-sc.clientHeight/2;
 }
 function cells(v,index,onClick,parent,numeric=false,base=0){
  let outer=add('div','tCells','',parent),scale=Math.max(1e-9,...v.map(Math.abs));
  v.forEach((x,i)=>{
   let b=choice(numeric?fmt(x,3):'',()=>onClick(i),outer);
   b.title='第 '+(i+1+base)+' 維　'+fmt(x,8);b.setAttribute('aria-label',b.title);
   b.classList.toggle('sel',i===index);
   b.style.background='rgba('+(x<0?'197,74,18':'48,79,202')+','+(.07+(numeric?.26:.88)*Math.abs(x)/scale)+')';
  })
 }
 function changeD(i){d=i;showStage()}
 function band(title,v,wide=false){
  const box=add('div','tBand'),label=add('div','tLine','',box),n=wide?unit:d;
  add('span','',title+'　·　'+v.length+' 維',label);add('code','','#'+(n+1)+'　'+fmt(v[n],7),label);
  cells(v,n,wide?i=>{unit=i;showStage()}:changeD,box)
 }
 function read(l,field,offset,n){return Array.from(new Float32Array(net.e.memory.buffer,net.e.inspect(l,field)+offset*4,n))}
 function linear(l,field,x,outCount,j){
  const w=read(l,field,j*x.length,x.length),bias=read(l,field,outCount*x.length+j,1)[0];
  const terms=w.map((v,i)=>v*x[i]);return {w,bias,terms}
 }
 function breakdown(title,x,m){
  const box=details(title+' · '+x.length+' 個乘積和偏置');
  add('div','tCalc','乘積總和 '+fmt(sum(m.terms),7)+' ＋ 偏置 ('+fmt(m.bias,7)+') ≈ '+fmt(sum(m.terms)+m.bias,7),box);
  table(box,['輸入維度','輸入','權重','乘積'],x.map((v,i)=>[i+1,fmt(v,6),fmt(m.w[i],6),fmt(m.terms[i],7)]))
 }
 function intro(h,p){$t('tfHeading',h);$t('tfIntro',p)}
 function embedding(){
  intro('把字和位置合成第一層的輸入','模型先把前文切成詞元。點選上方的字，就能從那個位置開始預測。這裏每個中文字或標點各佔一個詞元，開頭佔位置 0。');
  flow('「'+display(a.tokens[pos])+'」','ID '+a.ids[pos],'查詞元表','加位置 '+pos,'64 維輸入');
  band('詞元嵌入 E',a.word);band('位置嵌入 P',a.pos);band('輸入 X = E + P',a.layers[0].input);
  calc('第 '+(d+1)+' 維　'+fmt(a.word[d],7)+' + ('+fmt(a.pos[d],7)+') ≈ '+fmt(a.layers[0].input[d],7));
  paragraph('兩張表都從隨機小數開始。訓練時，模型根據預測下一字的誤差調整表內的數值。同一個字共用同一行詞元向量。');
  choice('比較同一個字在兩句話中的表示 →',()=>go(18))
 }
 function norm(x,y,f){
  intro(f===17?'把最後一層的輸出正規化':'先調整 64 個特徵的尺度','LayerNorm 在同一個位置的 64 維上計算平均值和變異數。減去平均值、除以調整後的標準差，再逐維乘上學到的 γ 並加上 β。');
  const mean=sum(x)/64,var0=sum(x.map(v=>(v-mean)**2))/64,den=Math.sqrt(var0+.00001);
  const gain=read(layer,f,0,64),offset=read(layer,f,64,64),z=(x[d]-mean)/den;
  stats([['平均值 μ',fmt(mean,6)],['變異數 σ²',fmt(var0,6)],['分母 √(σ² + ε)',fmt(den,6)]]);
  band('正規化前',x);band('正規化後',y);
  calc('ε = 0.00001　避免分母為零\n第 '+(d+1)+' 維　z = ('+fmt(x[d])+' − ('+fmt(mean)+')) ÷ '+fmt(den)+' ≈ '+fmt(z,6)+'\ny = γ × z + β ≈ '+fmt(gain[d])+' × ('+fmt(z)+') + ('+fmt(offset[d])+') ≈ '+fmt(y[d],7));
  paragraph(f===17?'下一步會用這一個向量為整張詞表打分。':'這個模型採用 Pre-LN。正規化後的向量送進'+(f===15?'注意力':'前饋網絡')+'，原本的輸入保留下來，稍後用於殘差相加。');
  table(details('核對每一維的參數'),['維','輸入','γ','β','輸出'],x.map((v,i)=>[i+1,fmt(v),fmt(gain[i]),fmt(offset[i]),fmt(y[i])]),d)
 }
 function heads(b){
  intro('四個頭同時讀取前文','每個頭用自己的 Q、K 計算注意力權重，再加權合併 V。每個頭產生 16 個數。下面列出每個頭分配權重最高的位置，以及完整輸出。');
  const grid=add('div','tHeads');
  b.heads.forEach((h,i)=>{
   const box=add('div','tHead','',grid),line=add('div','tLine','',box),j=top(h.weights);
   add('strong','','頭 '+(i+1),line);add('span','','「'+display(a.tokens[j])+'」位置 '+j+'　'+percent(h.weights[j]),line);
   cells(h.output,d-16*i,j=>changeD(16*i+j),box,true);
  });
  calc('頭 '+(1+Math.floor(d/16))+' 的第 '+(1+d%16)+' 維 = '+fmt(b.joined[d],7)+'，拼接後位於第 '+(d+1)+' 維。');
  if(pos>0)choice('展開此頭的 Q、K、V 與加權計算 →',()=>{
   labUI.toggle(false,true);attUI.inspect(context,layer,Math.floor(d/16))
  });
  table(details('比較這個位置的四組注意力權重'),['來源','頭 1','頭 2','頭 3','頭 4'],a.tokens.map((c,j)=>[display(c)+' · '+j,...b.heads.map(h=>percent(h.weights[j]))]))
 }
 function mix(b){
  intro('先拼接，再用權重混合四個頭','依次把每個頭的 16 個數排在一起，得到 64 維向量。輸出投影矩陣的每一行都能讀取全部 64 個數。選一個輸出維度，查看各頭對它的貢獻。');
  flow('4 × 16','拼接為 64','乘 Wₒ ＋ 偏置','64 維投影');
  const m=linear(layer,18,b.joined,64,d),groups=b.heads.map((h,i)=>sum(m.terms.slice(16*i,16*i+16)));
  band('四頭拼接',b.joined);
  const peak=Math.max(...groups.map(Math.abs),1e-10);
  table(work,['來源','拼接維度','貢獻量','有符號小計'],groups.map((v,i)=>['頭 '+(i+1),(16*i+1)+'–'+(16*i+16),td=>meter(td,v,peak),fmt(v,7)]));
  calc('第 '+(d+1)+' 維　四組小計之和 ＋ 偏置\n'+groups.map(z=>'('+fmt(z,5)+')').join(' + ')+' + ('+fmt(m.bias)+') ≈ '+fmt(b.projected[d],7));
  band('輸出投影',b.projected);breakdown('逐項核對輸出投影',b.joined,m)
 }
 function residual(x,y,z,second){
  intro(second?'第二次相加，完成這一層':'把注意力的更新加回原輸入','殘差連接保留一條直接路徑。每個位置把原來的 64 個數和'+(second?'前饋網絡':'注意力輸出投影')+'產生的 64 個數逐項相加。兩者維度相同，數值可正可負。');
  const path=add('div','tSkip');
  const diagram=document.createElementNS('http://www.w3.org/2000/svg','svg');
  diagram.setAttribute('viewBox','0 0 620 122');diagram.setAttribute('role','img');diagram.setAttribute('aria-label','輸入分兩路，直接保留的值加上經過正規化與子層的更新量');
  diagram.innerHTML='<g fill="none" stroke="#435ece" stroke-width="2"><path d="M92 61 H114 V26 H455 V42 M114 61 V91 H150 M276 91 H299 M421 91 H455 V80 M474 61 H509"/><path d="M450 37l5 5 5-5 M144 86l6 5-6 5 M293 86l6 5-6 5 M450 85l5-5 5 5 M503 56l6 5-6 5"/></g><g fill="#e6edff"><rect x="2" y="40" width="90" height="42" rx="8"/><rect x="152" y="70" width="124" height="42" rx="8"/><rect x="301" y="70" width="120" height="42" rx="8"/><circle cx="455" cy="61" r="17"/><rect x="511" y="40" width="107" height="42" rx="8" fill="#dcf4ec"/></g>';
  for(const [tx,ty,t] of [[47,67,fmt(x[d])],[278,20,'直接保留第 '+(d+1)+' 維'],[214,97,second?'LayerNorm 2':'LayerNorm 1'],[361,65,second?'前饋網絡':'注意力投影'],[361,97,fmt(y[d])],[455,67,'＋'],[564,67,fmt(z[d])]]){
   const title=document.createElementNS(diagram.namespaceURI,'text');title.setAttribute('x',tx);title.setAttribute('y',ty);title.setAttribute('text-anchor','middle');title.setAttribute('font-size',16);title.setAttribute('fill','#243e80');title.textContent=t;diagram.append(title)
  }
  path.append(diagram);
  band('直接路徑',x);band('更新量',y);band('殘差結果',z);
  calc('第 '+(d+1)+' 維　'+fmt(x[d],7)+' + ('+fmt(y[d],7)+') ≈ '+fmt(z[d],7));
  table(details('核對全部 64 項加法'),['維','直接路徑','更新量','相加後'],z.map((n,i)=>[i+1,fmt(x[i],6),fmt(y[i],6),fmt(n,6)]),d)
 }
 function meter(td,v,max=1){
  let el=add('span','tScore','',td),bar=add('i','','',el);
  bar.style.width=(100*Math.abs(v)/max)+'%';if(v<0)bar.style.background='#cb652d'
 }
 function ffn(b){
  intro('前饋網絡把 64 維展開成 256 維，再壓回 64 維','同一套網絡分別處理每個位置。第一個線性層產生 256 個值，GELU 非線性函數調整每個值，第二個線性層再把它們混合。點選任一小格追蹤神經元。');
  flow('輸入 64','線性層 256','GELU 256','線性層 64');
  const up=linear(layer,19,b.norm2,256,unit),down=linear(layer,20,b.activated,64,d),u=b.expanded[unit],z=b.activated[unit];
  band('線性層輸出',b.expanded,true);band('GELU 後',b.activated,true);
  calc('神經元 '+(unit+1)+'　64 項乘積之和 + 偏置 ≈ '+fmt(u,6)+'\nGELU(x) = x × Φ(x)　→　'+fmt(z,7)+'\n對第 '+(d+1)+' 維的貢獻　'+fmt(z)+' × ('+fmt(down.w[unit])+') ≈ '+fmt(down.terms[unit],7));
  band('256 項貢獻加偏置',b.contracted);
  paragraph('Φ(x) 是標準常態分布的累積機率。負數也可能留下較小的負值。瀏覽器使用數值近似。');
  breakdown('第一個線性層 · 神經元 '+(unit+1),b.norm2,up);breakdown('第二個線性層 · 輸出第 '+(d+1)+' 維',b.activated,down)
 }
 function probabilities(final){
  const dist=all?a.full:a.generation,probs=dist.probabilities;
  const order=a.logits.map((_,i)=>i).filter(i=>all||i===2||i>=4).sort((i,j)=>a.logits[j]-a.logits[i]);
  const j=order.includes(selected)?selected:order[0],label=display(net.names[j]);
  intro(final?'用 Softmax 算出下一個詞元的機率':'每個詞元取得一個分數',final?'溫度為 1。每個分數先減去最大值，再取指數，最後除以所有候選的指數總和。減去同一個常數可以避免數值過大。':'輸出層為每個詞元學習一組 64 個權重和一個偏置。將最終向量與這組權重做點積再加偏置，便得到一個 logit。分數可以是負數。輸出權重與輸入嵌入表各自訓練。');
  const controls=add('div','tChoices');
  const mode=add('select','','',controls);mode.setAttribute('aria-label','詞表範圍');
  mode.add(new Option('接寫模式 · 排除三個特殊符號','generation'));mode.add(new Option('模型原始輸出 · 全詞表','full'));
  mode.value=all?'full':'generation';mode.onchange=()=>{all=mode.value==='full';selected=null;showStage()};
  add('span','',order.length+' 個候選 · 點選詞元查看計算',controls);
  if(final){
   stats([['最高機率',display(net.names[order[0]])+'　'+percent(probs[order[0]])],['最高分 m',fmt(dist.max)],['指數總和',fmt(dist.total,6)],['機率總和',fmt(sum(probs),6)]]);
   calc('P(「'+label+'」) = exp('+fmt(a.logits[j])+' − ('+fmt(dist.max)+')) ÷ '+fmt(dist.total,6)+' ≈ '+percent(probs[j]));
  }else{
   const m=linear(0,21,a.finalNorm,net.names.length,j);
   band('最終 LayerNorm 輸出',a.finalNorm);band('「'+label+'」的輸出權重',m.w);
   calc('第 '+(d+1)+' 項　'+fmt(a.finalNorm[d])+' × ('+fmt(m.w[d])+') ≈ '+fmt(m.terms[d],6)+'\n「'+label+'」的分數 = 64 項總和 '+fmt(sum(m.terms),6)+' ＋ 偏置 ('+fmt(m.bias,6)+') ≈ '+fmt(a.logits[j],6));
   breakdown('核對「'+label+'」的分數',a.finalNorm,m)
  }
  table(work,final?['詞元','分數','exp(z − m)','機率']:['詞元','ID','排名','分數'],order.map((id,r)=>final?[display(net.names[id]),fmt(a.logits[id]),fmt(Math.exp(a.logits[id]-dist.max),7),td=>{meter(td,probs[id]);td.append(percent(probs[id]))}]:[display(net.names[id]),id,r+1,fmt(a.logits[id],7)]),order.indexOf(j),i=>{selected=order[i];showStage()});
  add('small','',all?'全詞表包含填充、開頭、結尾、未知四個特殊符號。頂部預覽始終使用接寫模式。':'接寫模式保留結尾，排除填充、開頭和未知，與訓練頁的預測相同。');
  if(final&&j>=4&&pos<47)choice('把「'+label+'」接到所選前文，再算一次',()=>{
   $('tfText').value=context+net.names[j];stage=0;refresh();focusMain()
  })
 }
 function distances(x,y){
  let norm=v=>Math.sqrt(sum(v.map(v=>v*v))),den=norm(x)*norm(y);
  return [norm(x.map((v,i)=>v-y[i])),den?sum(x.map((v,i)=>v*y[i]))/den:null]
 }
 function semantics(){
  intro('嵌入的「語意」從哪裏來？','本模型沒有載入外部預訓練詞向量。新訓練會用平均值 0、標準差 0.02 的常態分布隨機初始化兩張表。打開示例時，載入的是這個模型自己在課堂語料上訓練好的權重。');
  flow('隨機初始化','預測下一字','計算交叉熵','反向傳播','更新嵌入和其他參數');
  paragraph('正確下一字的機率越小，損失越大。更新規則會利用梯度降低預測損失。訓練沒有為「意思接近」指定距離，向量也沒有預設的「天氣維度」。相似的用法有時會使向量靠近。');
  const u=net.index.get('傘')??a.ids[pos],v=net.index.get('巾')??(u===4?Math.min(5,net.names.length-1):4);
  const pair=w=>distances(Array.from(w.slice(u*64,u*64+64)),Array.from(w.slice(v*64,v*64+64)));
  if(u!==v){
   add('h3','','查表比較　「'+display(net.names[u])+'」和「'+display(net.names[v])+'」');
   table(work,['模型','歐氏距離','餘弦相似度'],[run.list[0],item].map((p,i)=>{let z=pair(p.w);return [i?'目前 · '+p.step+' 步':'隨機起點',fmt(z[0]),z[1]==null?'未定義':fmt(z[1])]}));
   paragraph('歐氏距離把各維的差平方後加總再開根號，越小表示兩點越近。餘弦相似度用內積除以兩個向量長度的乘積，越接近 1 表示方向越相似。兩者都是量度方式，不能保證兩字同義。')
  }
  add('h3','','換前文，追蹤最後一個字');
  const pairBox=add('div','tCompare');
  add('div','', '甲　'+(context||'〈開頭〉'),pairBox);
  const otherLabel=add('label','','乙　輸入另一句前文',pairBox);
  const edit=add('input','','',otherLabel);edit.id='tfOther';edit.maxLength=47;edit.value=second;
  const output=add('div','');
  function compare(){
   output.replaceChildren();
   const ids=encode(net,second);
   if(ids.includes(3)||ids.length>48){add('p','','請使用詞表內的字，最多 47 個字元。',output);return}
   const b=traceForward(net,ids),same=a.ids[pos]===ids.at(-1);
   add('p','',same?'末尾是同一個詞元，查表得到完全相同的 64 個數。'+(pos===ids.length-1?'位置也相同。':'位置不同，加入位置嵌入後就可能出現差異。'):'兩句末尾的詞元不同。若要單獨觀察上下文的影響，請令兩句等長並以同一個字結尾。',output);
   const values=x=>[x.word,x.layers[0].input,x.layers[0].residual2,x.layers[1].residual2,x.finalNorm];
   let y=values(b);
   function diffStrip(x,v,cell){
    const strip=add('div','tDiff','',cell);
    x.forEach((n,i)=>{const delta=Math.abs(n-v[i]);let mark=add('i','','',strip);mark.style.background='rgba(57,83,201,'+(delta/(delta+.12))+')';mark.title='第 '+(i+1)+' 維相差 '+fmt(delta,6)})
   }
   table(output,['末尾向量','64 維差異','歐氏距離','餘弦相似度'],values(a).map((x,i)=>{let z=distances(x,y[i]);return [['詞元嵌入','加上位置','第 1 層後','第 2 層後','最終正規化'][i],cell=>diffStrip(x,y[i],cell),fmt(z[0],6),z[1]==null?'未定義':fmt(z[1],6)]}));
   const predict=x=>{let p=x.generation.probabilities,i=top(p);return display(net.names[i])+'　'+percent(p[i])};
   add('div','tCalc','甲的下一詞元　'+predict(a)+'\n乙的下一詞元　'+predict(b),output);
   add('small','','差異圖中每格是一維，顏色越深表示兩句在該維相差越大。逐行比較甲乙在相同階段的表示。各階段尺度不同，距離變大不代表語意更準確。',output)
  }
  edit.oninput=()=>{second=edit.value;compare()};compare();
 }
 function rail(){
  const root=clear('tfSteps');
  function button(i,parent=root){
   let b=choice('',()=>go(i),parent);b.dataset.step=i;add('span','',String(i+1).padStart(2,'0'),b);b.append(steps[i]);b.classList.toggle('active',stage===i)
  }
  button(0);
  for(let l=0;l<2;l++){
   const first=1+l*7,expanded=stage>=first&&stage<first+7;
   const group=choice('第 '+(l+1)+' 層　'+(l?'09–15':'02–08'),()=>go(first),root);group.className='group';
   add('span','',expanded?'已展開':'展開 ›',group);
   if(expanded){const box=add('div','inlayer','',root);for(let i=first;i<first+7;i++)button(i,box)}
  }
  [15,16,17].forEach(i=>button(i));
  if(root.scrollWidth>root.clientWidth){
   const recent=root.querySelector('.active');if(recent)root.scrollLeft+=recent.getBoundingClientRect().left-root.getBoundingClientRect().left-15
  }
 }
 function showStage(){
  rail();work.replaceChildren();$('tfDim').value=d+1;
  layer=stage>=8&&stage<=14?1:0;
  const b=a.layers[layer],section=stage===0?'輸入':stage===18?'觀念實驗':stage>=15?'輸出層':'第 '+(layer+1)+' 層　/　Pre-LN';
  $t('tfCount',stage===18?'延伸':(stage+1)+' / 18');$t('tfBadge',section+'　·　位置 '+pos+' 「'+display(a.tokens[pos])+'」');
  $('tfDim').parentElement.hidden=stage>=17;
  $('tfPrev').disabled=stage===0;
  $t('tfTrack',stage===18?'同一組權重':(stage+1)+' / 18');$t('tfNext',stage===18?'回到輸入 ↺':stage===17?'探索語意距離 →':steps[stage+1]+' →');
  if(stage===18)return semantics();
  if(stage===0)return embedding();
  if(stage===15)return norm(a.layers[1].residual2,a.finalNorm,17);
  if(stage>=16)return probabilities(stage===17);
  [()=>norm(b.input,b.norm1,15),()=>heads(b),()=>mix(b),()=>residual(b.input,b.projected,b.residual1,false),
   ()=>norm(b.residual1,b.norm2,16),()=>ffn(b),()=>residual(b.residual1,b.contracted,b.residual2,true)][(stage-1)%7]()
 }
 function focusMain(){
  if($('tfMain').getBoundingClientRect().top<0||innerWidth<881)$('tfMain').scrollIntoView({block:'start'})
 }
 function go(i){stage=i;showStage();focusMain()}
 function preset(){
  let rows=run.text.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  const valid=s=>!encode(net,s).includes(3);
  $('tfText').value=valid(startText)?startText:Array.from(rows[0]).slice(0,Math.max(1,Array.from(rows[0]).length-1)).join('');
  second=valid(alternate)?alternate:rows[1]||rows[0]
 }
 function refresh(){
  if($('tf').hidden||!net||!run.list[idx]?.w)return;
  if(model!==run){model=run;lastText=null;if(encode(net,$('tfText').value).includes(3))preset()}
  const rec=run.list[idx];
  $t('tfStep',(busy?(paused?'暫停':'訓練中'):run.info.example?'示例':'本輪')+' · 第 '+rec.step+' 步');
  $('tfRange').max=refs.length-1;$('tfRange').value=refs.indexOf(idx);
  $('tfRange').disabled=busy&&!paused||refs.length<2;$('tfStart').disabled=idx===0||busy&&!paused;
  $('tfEnd').disabled=idx===run.list.length-1;$('tfPause').hidden=!busy;$t('tfPause',paused?'繼續':'暫停');
  let s=$('tfText').value,chars=Array.from(s),miss=[...new Set(chars.filter(c=>!net.index.has(c)))];
  const msg=miss.length?'目前詞表不含「'+miss.join('、')+'」。請用示例句或改語料後重訓。':chars.length>47?'最多 47 個字元。':'';
  $('tfValid').hidden=$('tfExport').disabled=!!msg;$t('tfWarning',msg);if(msg)return;
  if(lastText!==s){pos=chars.length;lastText=s;selected=null}
  context=chars.slice(0,pos).join('');
  if(item===rec&&a&&a.position===pos&&a.tokens.slice(1).join('')===context&&$('tfStrip').childElementCount===chars.length+1&&$('tfStrip').dataset.text===s)return;
  item=rec;a=traceForward(net,encode(net,context));
  const strip=clear('tfStrip');strip.dataset.text=s;
  ['始',...chars].forEach((c,i)=>{
   let b=choice(display(c),()=>{pos=i;selected=null;refresh()},strip);b.title='位置 '+i;
   b.className=i===pos?'active':i>pos?'future':''
  });
  const p=a.generation.probabilities,j=top(p);
  $t('tfResult','下一詞元　'+display(net.names[j])+'　'+percent(p[j]));
  showStage()
 }
 for(let i=1;i<=64;i++)$('tfDim').add(new Option('第 '+i+' 維',i));
 $('tfDim').onchange=()=>changeD(+$('tfDim').value-1);
 $('tfPrev').onclick=()=>go(Math.max(0,stage-1));$('tfNext').onclick=()=>go((stage+1)%19);
 $('tfResult').onclick=()=>go(17);$('tfTheory').onclick=()=>go(18);
 $('tfExample').onclick=()=>{preset();lastText=null;item=null;refresh()};
 $('tfPrompt').onclick=()=>{$('tfText').value=$('prompt').value;lastText=null;refresh()};
 $('tfText').oninput=refresh;
 $('tfStart').onclick=()=>{following=false;show(0)};$('tfEnd').onclick=()=>$('latest').click();
 $('tfRange').oninput=()=>{following=false;show(refs[+$('tfRange').value])};
 $('tfPause').onclick=()=>$('pause').click();
 $('tfExport').onclick=()=>download('TinyGPT-forward-'+item.step+'.json',JSON.stringify({step:item.step,...a}),'application/json');
 return {refresh}
})();
