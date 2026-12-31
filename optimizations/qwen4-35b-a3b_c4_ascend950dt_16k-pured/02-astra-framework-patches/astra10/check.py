import ast,hashlib,itertools,os,random,subprocess,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
a=Path(__file__).resolve().parent
base=(a/'base.commit').read_text().strip()
patches=sorted(a.glob('*.patch'))
assert len(patches)==5
with tempfile.TemporaryDirectory() as d:
    t=Path(d)
    for line in (a/'base.sha256').read_text().splitlines():
        h,f=line.split()
        p=t/f
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(subprocess.check_output(['git','-C',a.parent,'show',base+':'+f]))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    def snap():return {p.relative_to(t):p.read_bytes() for p in t.rglob('*.py')}
    old=snap()
    assert len(old)==6
    for n in range(1,6):
        for subset in itertools.combinations(patches,n):
            for args in [[],['-R']]:
                subprocess.run(['git','apply','--whitespace=error',*args,*subset],cwd=t,check=True)
                if args:assert old==snap()
                else:
                    for f,b in snap().items():
                        compile(b,str(f),'exec')
                        if n==5:assert b==(a.parent/f).read_bytes()
print('31/31 apply, compile, reverse; full source match')
def extract(file,name,ctx):
    tree=ast.parse((a.parent/'vllm_ascend'/file).read_text())
    f=next(x for x in ast.walk(tree) if getattr(x,'name',None)==name)
    f.decorator_list=[]
    exec('from __future__ import annotations\n'+ast.unparse(f),ctx)
    return ctx[name]
class Ptr:
    def __init__(self,v,i=0):self.v,self.i=v,i
    def __add__(self,i):return Ptr(self.v,self.i+i)
tl=NS(program_id=lambda _:r,load=lambda p:p.v[p.i],arange=lambda *_:0,store=lambda p,x:p.v.__setitem__(p.i,x))
pad=extract('ops/tilelang/gdn_recoverssm/pad_rows.py','_pad',dict(tl=tl))
rng=random.Random(15)
for j in range(501):
    offsets=[0 if j==0 else rng.randrange(4)]
    ids=[]
    expected=[0]*336
    for r in range(112):
        ids.append(1 if j==0 else rng.randrange(-1,12))
        offsets.append(min(336,offsets[-1]+(3 if j==0 else rng.randrange(4))))
        if 0<ids[-1]<10:
            for i in range(*offsets[-2:]):expected[i]=1
    out=Ptr([1]*336)
    for r in range(112):pad(out,Ptr(offsets),Ptr(ids),10,112,336,1)
    assert out.v==expected
print('501 GDN padding masks PASS (CPU scalar simulation)')
q=extract('models/qwen4_exp/input_adapter.py','_prepare_qli_read_table',dict(os=os,GBSA_PAGE_SIZE=128,GBSA_COMPRESS_RATIO=4,_QLI_READ64_MANAGER_TOKENS=1792,torch=NS(int32=1),can_pair_mxfp4_indexer_pages=lambda k:True,_tensor_storage_signature=lambda t:(1,)))
for flag,width,m,plan in itertools.product('01',[1,2,3,4],[128,256,384,512,1792],[None,True]):
    os.environ['A10_QLI']=flag
    idx=NS(index_n_heads=4,compress_ratio=4,compressed_key_cache=NS(cache_config=NS(block_size=m),kv_cache=[NS(device=1,shape=(84,))]))
    table=NS(ndim=2,shape=(112,84),dtype=1,device=1)
    actual=q(None,NS(indexer=idx),NS(qsa_qli_decode=True,max_query_len=width,qsa_request_plan=plan),NS(block_table=table),{('qli_read64',1):True})
    assert bool(actual)==(plan is None and ((width in (1,4) and m==1792) or (width==3 and flag=='1' and m%256==0)))
    for b in range(13):
        for k in range(m//128*32):
            if actual:assert (b*(m//128)+k//32)*32+k%32==(b*(m//128)//2+k//64)*64+k%64
print('80 QLI guards + physical address equivalence PASS; NPU untested')
