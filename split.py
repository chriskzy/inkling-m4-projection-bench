from bench import *
import os
from collections import defaultdict
W=NS[:4]; LAST=sum(W)
scatter=mx.fast.metal_kernel(name='inkling_split_rows_v1',input_names=['p'],output_names=['q','r','s','g'],source="""
  uint i=thread_position_in_grid.x;
  const uint W0=3072,W1=384,W2=24,W3=3072, STRIDE=W0+W1+W2+W3;
  if(i>=M*STRIDE)return;
  uint row=i/STRIDE,col=i%STRIDE;
  bfloat16_t v=p[i];
  if(col<W0) q[row*W0+col]=v;
  else if(col<W0+W1) r[row*W1+col-W0]=v;
  else if(col<W0+W1+W2) s[row*W2+col-W0-W1]=v;
  else g[row*W3+col-W0-W1-W2]=v;
""")
def split0(p):
 return tuple(mx.contiguous(z) for z in mx.split(p,np.cumsum(W)[:-1].tolist(),axis=1))
split_compile=mx.compile(split0)
def split_metal(p,tg):
 m,_=p.shape
 return tuple(scatter(inputs=[p],template=[('M',m)],grid=(LAST*m,1,1),threadgroup=(tg,1,1),
         output_shapes=[(m,n) for n in W],output_dtypes=[mx.bfloat16]*4))
def run(seed):
 g=np.random.default_rng(seed); r=random.Random(seed)
 rng=np.random.default_rng(seed)
 out={}
 for m in (16,32,64,128,256,512):
  q=mx.array(g.normal(size=(m,K)).astype(np.float32)).astype(mx.bfloat16)
  w=mx.array(g.normal(size=(LAST,K)).astype(np.float32)).astype(mx.bfloat16)
  k=mx.array(g.normal(size=(m,K)).astype(np.float32)).astype(mx.bfloat16)
  v=mx.array(g.normal(size=(m,K)).astype(np.float32)).astype(mx.bfloat16)
  wk=mx.array(g.normal(size=(1024,K)).astype(np.float32)).astype(mx.bfloat16)
  wv=mx.array(g.normal(size=(1024,K)).astype(np.float32)).astype(mx.bfloat16)
  mx.eval(q,w,k,v,wk,wv)
  dev=compare({'plain':lambda:(*split0(q@w.T),k@wk.T,v@wv.T),
               'compiled':lambda:(*split_compile(q@w.T),k@wk.T,v@wv.T),
               'metal128':lambda:(*split_metal(q@w.T,128),k@wk.T,v@wv.T),
               'metal256':lambda:(*split_metal(q@w.T,256),k@wk.T,v@wv.T)},r)
  p=q@w.T;mx.eval(p)
  ref=split0(p)
  for out_m in (split_compile(p),split_metal(p,128),split_metal(p,256)):
   assert all(np.array_equal(np.array(a.view(mx.uint16)),np.array(b.view(mx.uint16))) for a,b in zip(ref,out_m,strict=True))
  out[m]=dev
 Path(f'split-{seed}.json').write_text(json.dumps(out,indent=2,sort_keys=True))
 for k,d in out.items():print(k,{n:round(x['median_ms'],5) for n,x in d.items()})
if __name__=='__main__':
 mx.set_default_device(mx.gpu)
 mx.set_memory_limit(600*1024**2)
 run(int(os.environ.get('SEED','452')))
