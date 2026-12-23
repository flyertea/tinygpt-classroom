// TinyGPT single-sequence forward and reverse pass. The worker accumulates a batch.
// Flat parameter order matches model.py state_dict(). No network or file I/O.
#define D 64
#define T 48
#define H 4
#define K (D/H)
#define L 2
#define MAXV 1024
#define CAP 240000
#define API __attribute__((visibility("default")))
typedef float F;
__attribute__((import_module("env"),import_name("exponential"))) extern double exponential(double);
__attribute__((import_module("env"),import_name("logarithm"))) extern double logarithm(double);
static F w[CAP],g[CAP],m[CAP],v[CAP],prob[T*MAXV],hidden[(L+1)*T*D],final[T*D],grad[T*D],buf[T*D],dqkv[T*3*D],df[T*4*D];
static int ids[T+1],vocab,params,word,pos,ln,head;
typedef struct {
 int na,nb,qkv,mix,fc,down;
 F projected[T*D],ffout[T*D];
 F norm[T*D],q[T*3*D],raw[T*H*T],a[T*H*T],y[T*D],res[T*D],b[T*D],u[T*4*D],z[T*4*D];
} Layer;
static Layer layer[L];
// The backward inspector is opt-in. Training mode 2 still accumulates the same batch.
typedef struct {
 F out[T*D],dz[T*4*D],du[T*4*D],db[T*D],dr[T*D],dy[T*D],qkv[T*3*D],dn[T*D],dx[T*D];
} Reverse;
static Reverse reverse[L];
static F logit[T*MAXV],distribution[T*MAXV],dlast[T*D],gnorm;
static int focus=-1;
API void objective(int i){focus=i;}
API F gradient_size(void){return gnorm;}
API F *backward_field(int l,int field){
 if(l<0||l>=L)return 0;
 Reverse *r=reverse+l;
 switch(field){
  case 0:return logit;
  case 1:return distribution;
  case 2:return dlast;
  case 3:return r->out;
  case 4:return r->dz;
  case 5:return r->du;
  case 6:return r->db;
  case 7:return r->dr;
  case 8:return r->dy;
  case 9:return r->qkv;
  case 10:return r->dn;
  case 11:return r->dx;
  case 12:return m;
  case 13:return v;
  default:return 0;
 }
}
static void record(int mode,F *dest,const F *src,int count){
 if(mode==3)__builtin_memcpy(dest,src,count*sizeof(F));
}
// Inspect a completed pass. Rows above the causal diagonal are never read.
// Offsets below are byte addresses in linear memory, not parameter indices.
API F *inspect(int l,int field){
 if(l<0||l>=L)return 0;
 Layer *p=layer+l;
 switch(field){
  case 0:return hidden+l*T*D;
  case 1:return p->norm;
  case 2:return p->q;
  case 3:return p->raw;
  case 4:return p->a;
  case 5:return p->y;
  case 6:return w+p->qkv;
  case 7:return p->projected;
  case 8:return p->res;
  case 9:return p->b;
  case 10:return p->u;
  case 11:return p->z;
  case 12:return p->ffout;
  case 13:return hidden+(l+1)*T*D;
  case 14:return final;
  case 15:return w+p->na;
  case 16:return w+p->nb;
  case 17:return w+ln;
  case 18:return w+p->mix;
  case 19:return w+p->fc;
  case 20:return w+p->down;
  case 21:return w+head;
  default:return 0;
 }
}
API F *weights(void){return w;}
API F *gradients(void){return g;}
API int *tokens(void){return ids;}
API F *scores(void){return prob;}
API void resetgrad(void){__builtin_memset(g,0,params*sizeof(F));}
static int take(int n){int start=params;params+=n;return start;}
static int newnorm(void){
 int off=take(2*D);
 for(int i=0;i<D;i++) w[off+i]=1;
 return off;
}
API int setup(int n){
 if(n<5||n>MAXV)return -1;
 params=0;vocab=n;
 __builtin_memset(w,0,sizeof(w));__builtin_memset(m,0,sizeof(m));__builtin_memset(v,0,sizeof(v));
 word=take(n*D);pos=take(T*D);
 for(int i=0;i<L;i++){
  Layer *p=layer+i;
  p->na=newnorm();p->nb=newnorm();p->qkv=take((D+1)*3*D);p->mix=take((D+1)*D);
  p->fc=take((D+1)*4*D);p->down=take((4*D+1)*D);
 }
 ln=newnorm();head=take((D+1)*n);resetgrad();return params;
}
static F dot(const F *a,const F *b,int n){
 F s=0;for(int j=0;j<n;j++)s+=a[j]*b[j];return s;
}
static void plus(F *restrict y,F f,const F *restrict x,int n){
 for(int j=0;j<n;j++)y[j]+=f*x[j];
}
// A position-wise affine layer and its gradients.
static void linear(F *x,F *out,int p,int n,int d,int width){
 for(int i=0;i<n;i++)for(int j=0;j<width;j++)
  out[i*width+j]=w[p+d*width+j]+dot(x+i*d,w+p+j*d,d);
}
static void dlinear(F *x,F *dy,F *dx,int p,int n,int d,int width){
 __builtin_memset(dx,0,n*d*sizeof(F));
 for(int i=0;i<n;i++)for(int j=0;j<width;j++){
  F s=dy[i*width+j];
  g[p+d*width+j]+=s;
  plus(g+p+j*d,s,x+i*d,d);
  plus(dx+i*d,s,w+p+j*d,d);
 }
}
static void norm(F *x,F *out,int p,int n,F *dy,F *dx){
 for(int i=0;i<n;i++){
  int t=i*D;F mean=0,var=0,z[D],delta[D],mu=0,c=0;
  for(int j=0;j<D;j++)mean+=x[t+j]/D;
  for(int j=0;j<D;j++){z[j]=x[t+j]-mean;var+=z[j]*z[j]/D;}
  F inv=1/__builtin_sqrtf(var+1e-5f);
  for(int j=0;j<D;j++){
   z[j]*=inv;
   if(!dy)out[t+j]=z[j]*w[p+j]+w[p+D+j];
   else{
    g[p+j]+=dy[t+j]*z[j];g[p+D+j]+=dy[t+j];
    delta[j]=w[p+j]*dy[t+j];mu+=delta[j]/D;c+=delta[j]*z[j]/D;
   }
  }
  if(dy)for(int j=0;j<D;j++)dx[t+j]+=inv*(delta[j]-mu-c*z[j]);
 }
}
static void softmax(F *x,int n){
 F max=x[0],s=0;for(int i=1;i<n;i++)if(x[i]>max)max=x[i];
 for(int i=0;i<n;i++){x[i]=exponential(x[i]-max);s+=x[i];}
 for(int i=0;i<n;i++)x[i]/=s;
}
static F cdf(F x){
 F z=__builtin_fabsf(x)*0.70710678118f,t=1/(1+0.3275911f*z);
 F tail=0.5f*(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exponential(-z*z);
 return x<0?tail:1-tail;
}
static void attention(Layer *p,int n){
 __builtin_memset(p->y,0,n*D*sizeof(F));
 for(int i=0;i<n;i++)for(int h=0;h<H;h++){
  int s=h*K;F *a=p->a+(i*H+h)*T,*query=p->q+3*i*D+s;
  // A query at position i can use keys and values only at positions 0 ... i.
  F *raw=p->raw+(i*H+h)*T;
  for(int j=0;j<=i;j++){
   raw[j]=dot(query,p->q+3*j*D+D+s,K);
   a[j]=raw[j]*0.25f;
  }
  softmax(a,i+1);
  for(int j=0;j<=i;j++)plus(p->y+i*D+s,a[j],p->q+3*j*D+2*D+s,K);
 }
}
static void dattention(Layer *p,int n){
 __builtin_memset(dqkv,0,3*n*D*sizeof(F));
 for(int i=0;i<n;i++)for(int h=0;h<H;h++){
  int s=h*K;F *a=p->a+(i*H+h)*T,*dy=buf+i*D+s;
  F center=dot(dy,p->y+i*D+s,K);
  for(int j=0;j<=i;j++){
   int z=3*j*D+s;
   F d=a[j]*(dot(dy,p->q+z+2*D,K)-center)*0.25f;
   plus(dqkv+z+2*D,a[j],dy,K);
   plus(dqkv+3*i*D+s,d,p->q+z+D,K);
   plus(dqkv+z+D,d,p->q+3*i*D+s,K);
  }
 }
}
// 0 last logits, 1 evaluate, 2 accumulate, 3 trace backward, 4 evaluate trace objective.
API F pass(int n,int mode){
 if(n<1||n>T)return -1;
 for(int i=0;i<n+(mode!=0);i++)if(ids[i]<0||ids[i]>=vocab)return -1;
 for(int i=0;i<n;i++)for(int j=0;j<D;j++)hidden[i*D+j]=w[word+ids[i]*D+j]+w[pos+i*D+j];
 for(int l=0;l<L;l++){
  Layer *p=layer+l;F *x=hidden+l*T*D,*out=x+T*D;
  norm(x,p->norm,p->na,n,0,0);linear(p->norm,p->q,p->qkv,n,D,3*D);attention(p,n);
  linear(p->y,p->res,p->mix,n,D,D);
  if(!mode)__builtin_memcpy(p->projected,p->res,n*D*sizeof(F));
  plus(p->res,1,x,n*D);
  norm(p->res,p->b,p->nb,n,0,0);linear(p->b,p->u,p->fc,n,D,4*D);
  for(int i=0;i<n*4*D;i++)p->z[i]=p->u[i]*cdf(p->u[i]);
  linear(p->z,out,p->down,n,4*D,D);
  if(!mode)__builtin_memcpy(p->ffout,out,n*D*sizeof(F));
  plus(out,1,p->res,n*D);
 }
 F *last=hidden+L*T*D;
 norm(last,final,ln,n,0,0);
 if(!mode){linear(final+(n-1)*D,prob,head,1,D,vocab);return 0;}
 linear(final,prob,head,n,D,vocab);
 record(mode,logit,prob,n*vocab);
 F loss=0;
 for(int i=0;i<n;i++){
  F *a=prob+i*vocab;int target=ids[i+1];
  softmax(a,vocab);
  if(mode>=3)__builtin_memcpy(distribution+i*vocab,a,vocab*sizeof(F));
  if(mode>=3 && focus>=0 && i!=focus){__builtin_memset(a,0,vocab*sizeof(F));continue;}
  loss-=logarithm(a[target]+1e-30);a[target]-=1;
 }
 if(mode==1||mode==4)return loss;
 dlinear(final,prob,buf,head,n,D,vocab);__builtin_memset(grad,0,n*D*sizeof(F));
 record(mode,dlast,buf,n*D);
 norm(last,0,ln,n,buf,grad);
 for(int l=L-1;l>=0;l--){
  Layer *p=layer+l;F *x=hidden+l*T*D;
  Reverse *r=reverse+l;
  record(mode,r->out,grad,n*D);
  dlinear(p->z,grad,df,p->down,n,4*D,D);
  record(mode,r->dz,df,n*4*D);
  for(int i=0;i<n*4*D;i++){F t=p->u[i];df[i]*=cdf(t)+t*0.39894228f*exponential(-0.5f*t*t);}
  record(mode,r->du,df,n*4*D);
  dlinear(p->b,df,buf,p->fc,n,D,4*D);
  record(mode,r->db,buf,n*D);
  norm(p->res,0,p->nb,n,buf,grad);
  record(mode,r->dr,grad,n*D);
  dlinear(p->y,grad,buf,p->mix,n,D,D);
  record(mode,r->dy,buf,n*D);
  dattention(p,n);
  record(mode,r->qkv,dqkv,n*3*D);
  dlinear(p->norm,dqkv,buf,p->qkv,n,D,3*D);
  record(mode,r->dn,buf,n*D);
  norm(x,0,p->na,n,buf,grad);
  record(mode,r->dx,grad,n*D);
 }
 for(int i=0;i<n;i++){plus(g+word+ids[i]*D,1,grad+i*D,D);plus(g+pos+i*D,1,grad+i*D,D);}
 return loss;
}
API void update(int count,F lr,F bias1,F bias2){
 F size=__builtin_sqrtf(dot(g,g,params));
 gnorm=size;
 F scale=1/(size>count?size:count);
 for(int i=0;i<params;i++){
  F d=g[i]*scale;
  m[i]=0.9f*m[i]+0.1f*d;v[i]=0.999f*v[i]+0.001f*d*d;
  w[i]-=lr*(0.01f*w[i]+(m[i]/bias1)/(__builtin_sqrtf(v[i]/bias2)+1e-8f));
  g[i]=0;
 }
}
