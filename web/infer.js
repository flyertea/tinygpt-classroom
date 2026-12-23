// 這份前向運算和 model.py 對應。靜態網頁不需要外部服務。
const D=cfg.width, H=cfg.heads, S=D/H, words=cfg.tokens;
function unpack(dict){
  return Object.fromEntries(Object.entries(dict).map(([k,str])=>{
    const bytes=Uint8Array.from(atob(str), c=>c.charCodeAt(0));
    return [k,new Float32Array(bytes.buffer)];
  }));
}
const models={best:unpack(cfg.best),initial:unpack(cfg.initial)};
let weights=models.best;
function sum(a,b){return a.map((v,i)=>v+b[i])}
function linear(x,name){
  const w=weights[name+'.weight'], bias=weights[name+'.bias'];
  return Array.from(bias,(b,i)=>{
    for(let j=0;j<x.length;j++)b+=w[i*x.length+j]*x[j];
    return b;
  });
}
function norm(x,name){
  const avg=x.reduce((a,b)=>a+b,0)/D;
  const sd=Math.sqrt(x.reduce((a,b)=>a+(b-avg)**2,0)/D+1e-5);
  return x.map((v,i)=>(v-avg)/sd*weights[name+'.weight'][i]+weights[name+'.bias'][i]);
}
function gelu(x){
  // 誤差函數的數值近似
  let z=Math.abs(x)/Math.SQRT2,t=1/(1+0.3275911*z);
  let erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-z*z);
  return x*(1+Math.sign(x)*erf)/2;
}
function softmax(x){
  const max=Math.max(...x),exp=x.map(v=>Math.exp(v-max)), total=exp.reduce((a,b)=>a+b);
  return exp.map(v=>v/total);
}
function nextToken(ids,temp){
  let state=ids.map((id,i)=>sum(Array.from(weights['word.weight'].subarray(id*D,(id+1)*D)),weights['position.weight'].subarray(i*D,(i+1)*D)));
  for(let layer=0;layer<cfg.layers;layer++){
    const name='blocks.'+layer+'.';
    let qkv=state.map(x=>linear(norm(x,name+'norm1'),name+'qkv'));
    state=state.map((x,i)=>{
      const mixed=Array(D).fill(0);
      for(let h=0;h<H;h++){
        // 只使用第 0 至 i 格，避免偷看後文。
        const dots=[];
        for(let j=0;j<=i;j++){
          let dot=0;
          for(let k=h*S;k<(h+1)*S;k++)dot+=qkv[i][k]*qkv[j][D+k];
          dots.push(dot/Math.sqrt(S));
        }
        const a=softmax(dots);
        for(let j=0;j<=i;j++)for(let k=h*S;k<(h+1)*S;k++)mixed[k]+=a[j]*qkv[j][2*D+k];
      }
      let y=sum(x,linear(mixed,name+'mix'));
      const inner=linear(norm(y,name+'norm2'),name+'ffn.0').map(gelu);
      return sum(y,linear(inner,name+'ffn.2'));
    });
  }
  let scores=linear(norm(state.at(-1),'out.0'),'out.1').map(v=>v/temp);
  for(let i of [0,1,3])scores[i]=-Infinity;
  return softmax(scores);
}
