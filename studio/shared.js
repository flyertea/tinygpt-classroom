function engine(code){
 const m=new WebAssembly.Module(Uint8Array.from(atob(code),c=>c.charCodeAt(0)));
 const e=new WebAssembly.Instance(m,{env:{exponential:Math.exp,logarithm:Math.log}}).exports;
 const mem=e.memory.buffer;
 return {e,ids:new Int32Array(mem,e.tokens(),49),
  init(n){const len=e.setup(n);if(len<0)throw Error('詞表大小超出範圍');this.w=new Float32Array(mem,e.weights(),len);this.scores=new Float32Array(mem,e.scores(),n);return this}};
}
function rng(seed){
 let a=seed>>>0;
 return ()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return ((t^(t>>>14))>>>0)/4294967296};
}
function parseData(text){
 const rows=text.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
 if(!rows.length)throw Error('請先輸入至少一句訓練語料。');
 if(rows.length>5000)throw Error('每次最多 5,000 句，請縮短語料。');
 const long=rows.findIndex(x=>Array.from(x).length>47);
 if(long>=0)throw Error('第 '+(long+1)+' 句超過 47 個字元，請分行。');
 const chars=Array.from(new Set(rows.join(''))).sort();
 if(chars.length>1020)throw Error('這份語料共有 '+chars.length+' 種字元，請減至 1,020 種以內。');
 return {rows,chars};
}
