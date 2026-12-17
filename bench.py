#!/usr/bin/env python3
"""Isolated projection benchmark with true BF16 weights and synthetic activations."""
from pathlib import Path
from statistics import median
import argparse,hashlib,json,random,struct,time
import mlx.core as mx
import numpy as np

NAMES=('wq_du.weight','wr_du.weight','attn_sink_proj.weight','gate_attn.weight','wk_dv.weight','wv_dv.weight')
NS=(3072,384,24,3072,1024,1024)
K=2304
def wt(shard, limit):
 expected=json.loads((Path(__file__).parent/'projection-sha256.json').read_text())
 a=[]; hashes={}; total=0
 with shard.open('rb') as f:
  n,=struct.unpack('<Q',f.read(8));assert n<=4*1024**2
  header=json.loads(f.read(n))
  planned=sum(header["model.llm.layers.17.attn."+suffix]["data_offsets"][1]-header["model.llm.layers.17.attn."+suffix]["data_offsets"][0] for suffix in NAMES)
  if planned>limit:raise ValueError(f"exact projection bytes {planned} exceed requested cap {limit}; no weight data read")
  for suffix,N in zip(NAMES,NS,strict=True):
   key='model.llm.layers.17.attn.'+suffix
   t=header[key]; assert t['dtype']=='BF16' and t['shape']==[N,K]
   l,r=t['data_offsets']; assert r-l==N*K*2
   f.seek(n+8+l); buf=f.read(r-l); assert len(buf)==r-l
   hashes[key]=hashlib.sha256(buf).hexdigest();total+=len(buf)
   if hashes[key]!=expected[key]: raise ValueError(f'Checkpoint tensor digest mismatch: {key}')
   a.append(mx.array(np.frombuffer(buf,'<u2').reshape(N,K)).view(mx.bfloat16))
 assert total==planned
 return a,hashes,total
def np32(mxv):return np.asarray(mxv.astype(mx.float32))
def make(g,m,mode,rows):
 a=[]
 for sel in rows:
  x=g.normal(size=(m,K)).astype(np.float32)
  if mode=='cancel':
   # Choose input rows with dot products near zero for known rows of the true weights.
   # This changes only the synthetic activation, never the checkpoint weights.
   u=np.linalg.qr(sel.T.astype(np.float64),mode='reduced')[0]
   v=x.astype(np.float64);x=(v-(v@u)@u.T).astype(np.float32)
  elif mode=='magnitude':
   x[:,::193]*=128;x[:,1::4]*=.00390625
  a.append(mx.array(x).astype(mx.bfloat16))
 mx.eval(*a)
 return a
def t(fn):
 t0=time.perf_counter_ns();out=fn();mx.eval(*out)
 return (time.perf_counter_ns()-t0)/1e6
def compare(arms,rng):
 for f in arms.values():
  for _ in range(6):t(f)
 out={k:[] for k in arms}
 for _ in range(31):
  keys=list(arms);rng.shuffle(keys)
  for k in keys:out[k].append(t(arms[k]))
 return {k:{'median_ms':median(v),'p90_ms':sorted(v)[27]} for k,v in out.items()}
def err(b,o,ref):
 stock_rel=float(np.linalg.norm(b-ref)/max(np.linalg.norm(ref),1e-32))
 packed_rel=float(np.linalg.norm(o-ref)/max(np.linalg.norm(ref),1e-32))
 return dict(n=b.size,n_equal=int(np.count_nonzero(b==o)),max_delta=float(np.max(np.abs(b-o))),
             stock_relative_l2=stock_rel,packed_relative_l2=packed_rel,
             stock_max_abs=float(np.max(np.abs(b-ref))),packed_max_abs=float(np.max(np.abs(o-ref))))
def main(seed,shared,outdir):
 mx.set_default_device(mx.gpu);mx.set_memory_limit(700*1024**2)
 g=np.random.default_rng(seed);rng=random.Random(seed)
 w,hashes,nbytes=shared; wt_=[mx.contiguous(e.T) for e in w];wr=mx.concatenate(w[:4],axis=0)
 mx.eval(*w,*wt_,wr)
 d=[np32(z).astype(np.float64) for z in w];ids=[np.linspace(0,n-1,min(8,n),dtype=int) for n in NS]
 work=(np.concatenate([a[i,:] for a,i in zip(d[:4],ids[:4],strict=True)]),d[4][ids[4]],d[5][ids[5]])
 out={}
 for m in (1,16,32,64,256):
  for mode in ('normal','cancel','magnitude'):
   q,k,v=make(g,m,mode,work); inputs=[q]*4+[k,v]
   def separate():return tuple(x@a.T for x,a in zip(inputs,w,strict=True))
   def transposed():return tuple(x@a for x,a in zip(inputs,wt_,strict=True))
   def packed():
    e=mx.split(q@wr.T,np.cumsum(NS[:4])[:-1].tolist(),axis=1)
    return (*[mx.contiguous(z) for z in e],k@w[4].T,v@w[5].T)
   arms=dict(stock_view=separate,stock_transposed=transposed,packed_contiguous=packed)
   times=compare(arms,rng)
   p=packed();mx.eval(*p)
   xs=[np32(x).astype(np.float64) for x in inputs]
   refs=[x@a.T for x,a in zip(xs,d,strict=True)]
   quality={}
   for baseline in ('stock_view','stock_transposed'):
    b=arms[baseline]();mx.eval(*b)
    arrays=[(np32(s).astype(np.float64),np32(z).astype(np.float64),r) for s,z,r in zip(b,p,refs,strict=True)]
    quality[baseline]={key:{'all':err(s,z,r),'stress_rows':err(s[:,i],z[:,i],r[:,i])}
                       for key,(s,z,r),i in zip(NAMES,arrays,ids,strict=True)}
   out[f'{m}:{mode}']=dict(times=times,quality=quality)
 (outdir/f'real-{seed}.json').write_text(json.dumps(dict(seed=seed,weight_bytes=nbytes,weights=hashes,results=out),indent=2,sort_keys=True)+'\n')
 for k,r in out.items():
  t=r['times'];b=min(t[name]['median_ms'] for name in ('stock_view','stock_transposed'))
  q=r['quality']['stock_view']
  print(k,round(b,5),round(t['packed_contiguous']['median_ms'],5),round(100*(1-t['packed_contiguous']['median_ms']/b),2),
        'equal',sum(x['all']['n_equal'] for x in q.values()),'/',sum(x['all']['n'] for x in q.values()),
        'stress',round(max(x['stress_rows']['packed_relative_l2'] for x in q.values()),6))
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('shard',type=Path,help='Official pinned model safetensors file')
 parser.add_argument('--output-dir',type=Path,default=Path('out'))
 args=parser.parse_args()
 args.output_dir.mkdir(exist_ok=True)
 shared=wt(args.shard,39_628_800)
 for seed in (883,917):main(seed,shared,args.output_dir)
