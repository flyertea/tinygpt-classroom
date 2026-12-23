let paused=false, job, scheduled;
function start({code,text,steps,lr,seed,delay=0}){
 const {rows,chars}=parseData(text),vocab=chars.length+4;
 const random=rng(seed),splitRandom=rng(42);
 const core=engine(code).init(vocab),{w,e,ids}=core;
 // Randomise only embeddings and dense weights. Layer norms and biases use setup defaults.
 function randomize(i,len){
  for(let j=i;j<i+len;j+=2){
   let r=.02*Math.sqrt(-2*Math.log(1-random())),t=2*Math.PI*random();
   w[j]=r*Math.cos(t);w[j+1]=r*Math.sin(t);
  }
  return i+len;
 }
 let offset=randomize(0,(vocab+48)*64);
 for(let b=0;b<2;b++){
  offset+=256;
  for(let [input,output] of [[64,192],[64,64],[64,256],[256,64]])offset=randomize(offset,input*output)+output;
 }
 if(randomize(offset+128,64*vocab)+vocab!==w.length)throw Error('權重尺寸不符');
 const idsFor=new Map(chars.map((c,i)=>[c,i+4]));
 const encode=s=>Int32Array.from([1,...Array.from(s,c=>idsFor.get(c)),2]);
 // Reserve unique sentences only when every character remains represented in training.
 const freq=new Map(),occ=new Map();
 for(let r of rows){occ.set(r,1+(occ.get(r)||0));for(let c of new Set(r))freq.set(c,(freq.get(c)||0)+1)}
 const shuffled=rows.slice();
 for(let i=shuffled.length-1;i>0;i--){let j=Math.floor(splitRandom()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]]}
 let train=[],valid=[],want=rows.length>=10?Math.floor(rows.length*.1):0;
 for(let row of shuffled){
  if(valid.length<want&&occ.get(row)===1&&Array.from(row).every(c=>freq.get(c)>1)){
   valid.push(encode(row));for(let c of new Set(row))freq.set(c,freq.get(c)-1)
  }else train.push(encode(row));
 }
 function measure(set){
  if(!set.length)return null;
  let loss=0,n=0;
  for(let r of set){ids.set(r);loss+=e.pass(r.length-1,1);n+=r.length-1}
  return loss/n;
 }
 let step=0,start=performance.now(),wait=0,interval=Math.max(1,Math.ceil(steps/36));
 let trainSample=train.slice(0,40),validSample=valid.slice(0,40);
 function checkpoint(){
  const loss=measure(trainSample),val=measure(validSample);
  if(!Number.isFinite(loss)||val!==null&&!Number.isFinite(val))throw Error('訓練數值異常，請降低學習率再試。');
  let arr=w.slice();
  postMessage({step,train:loss,valid:val,ms:performance.now()-start-wait,weights:arr,
    info:step?null:{chars,train:train.length,valid:valid.length,steps,seed,lr}},[arr.buffer]);
 }
 function loop(){
  if(paused||step>=steps)return;
  try{
   const now=performance.now();
   do{
    let count=0;
    for(let k=0;k<8;k++){
     let row=train[Math.floor(random()*train.length)];
     ids.set(row);e.pass(row.length-1,2);count+=row.length-1;
    }
    step++;e.update(count,lr,1-Math.pow(.9,step),1-Math.pow(.999,step));
    if(step===steps||step%interval===0){checkpoint();break}
   }while(performance.now()-now<30);
   if(step<steps)scheduled=setTimeout(loop,step%interval===0 ? delay : 0);
  }catch(err){postMessage({error:err.message})}
 }
 let pauseAt;
 job={pause(){paused=true;clearTimeout(scheduled);pauseAt=performance.now()},resume(){if(paused){wait+=performance.now()-pauseAt;paused=false;loop()}}};
 checkpoint();loop();
}
onmessage=({data})=>{try{if(data.cmd)job[data.cmd]();else start(data)}catch(err){postMessage({error:err.message})}}
