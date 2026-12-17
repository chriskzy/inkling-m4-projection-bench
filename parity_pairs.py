from quant import *
mx.set_default_device(mx.gpu)
parser=argparse.ArgumentParser(description='Bit-exact candidate for quantized query/gate packing')
parser.add_argument('shard',type=Path)
parser.add_argument('--output',type=Path,default=Path('parity-pairs.json'))
args=parser.parse_args()
ws,_,_=wt(args.shard,39_628_800); mx.eval(*ws)
out={}
for bits in (4,8):
 qs=[tuple(mx.quantize(w,group_size=64,bits=bits)) for w in ws]; p=qj([qs[0],qs[3]])
 mx.eval(*p)
 for seed in (502,781):
  g=np.random.default_rng(seed);rng=random.Random(seed)
  for m in (16,32,64,128,256):
   for mode in ('normal','wide'):
    a=[g.normal(size=(m,K)).astype(np.float32) for _ in range(3)]
    if mode=='wide':
     for x in a:x[:,::53]*=100;x[:,1::4]*=.0001
    q,k,v=[mx.array(z).astype(mx.bfloat16) for z in a];mx.eval(q,k,v)
    def stock():return (*[qmm(q,s,bits) for s in qs[:4]], qmm(k,qs[4],bits),qmm(v,qs[5],bits))
    def pack2():
     a,b=mx.split(qmm(q,p,bits),2,axis=1)
     return (mx.contiguous(a),qmm(q,qs[1],bits),qmm(q,qs[2],bits),mx.contiguous(b),qmm(k,qs[4],bits),qmm(v,qs[5],bits))
    ll,rr=stock(),pack2();mx.eval(*ll,*rr)
    exact=all(np.array_equal(np.array(x.view(mx.uint16)),np.array(y.view(mx.uint16))) for x,y in zip(ll,rr,strict=True))
    tt=compare({'stock':stock,'packed_pair':pack2},rng)
    out[f'{bits}:{seed}:{m}:{mode}']=dict(exact=exact,latency=tt,less=100*(1-tt['packed_pair']['median_ms']/tt['stock']['median_ms']))
args.output.write_text(json.dumps(out,sort_keys=True,indent=2))
for b in (4,8):
 for m in (16,32,64,128,256):
  rr=[x for k,x in out.items() if k.startswith(str(b)+':') and k.endswith((f':{m}:normal',f':{m}:wide'))]
  print(b,m,sum(x['exact'] for x in rr),len(rr),round(min(x['less'] for x in rr),2),round(max(x['less'] for x in rr),2))
