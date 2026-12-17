from bench import *
import statistics
def qj(xs):return tuple(mx.concatenate([x[i] for x in xs],axis=0) for i in range(3))
def qmm(x,q,bits):return mx.quantized_matmul(x,*q,transpose=True,group_size=64,bits=bits)
def run(weights,bits,seed):
 rng=random.Random(seed); gen=np.random.default_rng(seed)
 widths=NS[:4]; bounds=np.cumsum(widths)[:-1].tolist()
 qs=[tuple(mx.quantize(w,group_size=64,bits=bits)) for w in weights]
 joined=qj(qs[:4]); mx.eval(*joined,*[a for q in qs for a in q])
 out={}
 for m in (1,16,32,64,128,256):
  for mode in ('normal','wide'):
   a=[gen.normal(size=(m,K)).astype(np.float32) for _ in range(3)]
   if mode=='wide':
    for x in a:x[:,::199]*=32.;x[:,1::4]*=.00390625
   q,k,v=[mx.array(x).astype(mx.bfloat16) for x in a]
   mx.eval(q,k,v)
   separate=lambda:(*[qmm(q,p,bits) for p in qs[:4]],qmm(k,qs[4],bits),qmm(v,qs[5],bits))
   packed=lambda:(*[mx.contiguous(x) for x in mx.split(qmm(q,joined,bits),bounds,axis=1)],qmm(k,qs[4],bits),qmm(v,qs[5],bits))
   raw=compare(dict(stock_quant=separate,packed_quant=packed),rng)
   left,right=separate(),packed()
   full=(*[q@x.T for x in weights[:4]],k@weights[4].T,v@weights[5].T)
   xs=[np32(x) for x in left]; ys=[np32(x) for x in right]; fs=[np32(x) for x in full]
   assert all(np.isfinite(z).all() for z in xs+ys+fs)
   eq=sum(np.count_nonzero(x==y) for x,y in zip(xs,ys,strict=True))/sum(x.size for x in xs)
   rel=lambda ds: float(np.sqrt(sum(np.sum((x-z)**2,dtype=np.float64) for x,z in zip(ds,fs,strict=True))/
                         sum(np.sum(z.astype(np.float64)**2) for z in fs)))
   out[f'{m}:{mode}']=dict(timing=raw,exact_fraction=eq,paired_relative_l2=float(np.sqrt(sum(np.sum((x-z)**2,dtype=np.float64) for x,z in zip(xs,ys,strict=True))/sum(np.sum(z.astype(np.float64)**2) for z in xs))),relative_to_bf16={'stock':rel(xs),'packed':rel(ys)})
 return out
if __name__=='__main__':
 mx.set_default_device(mx.gpu);mx.set_memory_limit(700*1024**2)
 parser=argparse.ArgumentParser(description='Affine Q4/Q8 packed projection benchmarks')
 parser.add_argument('shard',type=Path)
 parser.add_argument('--output',type=Path,default=Path('quant.json'))
 args=parser.parse_args()
 w,hs,n=wt(args.shard,39_628_800); mx.eval(*w)
 out={f'{b}:{s}':run(w,b,s) for b in (4,8) for s in (717,921)}
 args.output.write_text(json.dumps(dict(source_weight_bytes=n,geometry=NS,group_size=64,runs=out),indent=2,sort_keys=True))
 for k,o in out.items():
  print(k,{z:(round(100*(1-r['timing']['packed_quant']['median_ms']/r['timing']['stock_quant']['median_ms']),1),round(r['exact_fraction'],8),round(r['relative_to_bf16']['packed'],5)) for z,r in o.items()})
