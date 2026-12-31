import ast,os,subprocess,tempfile,hashlib,itertools,sys,json
from pathlib import Path
from types import SimpleNamespace as N
a=Path(__file__).resolve().parent
base=(a/'base.commit').read_text().strip()
patches=sorted(a.glob('*.patch'))
assert len(patches)==3
with tempfile.TemporaryDirectory() as d:
    t=Path(d)
    orig={}
    for line in (a/'base.sha256').read_text().splitlines():
        h,f=line.split()
        orig[f]=subprocess.check_output(['git','-C',a.parent,'show',base+':'+f])
        assert hashlib.sha256(orig[f]).hexdigest()==h
        (t/f).parent.mkdir(parents=True,exist_ok=True)
        (t/f).write_bytes(orig[f])
    for n in range(1,4):
        for group in itertools.combinations(patches,n):
            for opts in [[],['-R']]:
                subprocess.run(['git','apply','--whitespace=error',*opts,*group],cwd=t,check=True)
                for f,b in orig.items():
                    x=(t/f).read_bytes()
                    compile(x,f,'exec')
                    if opts:assert x==b
                    elif n==3:assert x==(a.parent/f).read_bytes()
    for gap in (-1,0,19,20,21):
        r,c=t/'ref',t/'cand'
        for path,v in [(r,8500),(c,8500-gap)]:
            path.write_text(json.dumps(dict(case_sha256='same',accepted=v,verified=10000,fixed_rate=None,completed=448,failed=0)))
        assert subprocess.run([sys.executable,a/'rate.py',r,c],stdout=subprocess.PIPE).returncode==int(gap>=20)
print('7/7 patch combinations, syntax, reverse, rate boundary PASS')
src=a.parent/'vllm_ascend'
q=(src/'models/qwen4_exp/qsa.py').read_text()
import textwrap
code=textwrap.dedent(q[q.index('        budget = os.getenv("A11'):q.index('        if kv_format.is_mx:',q.index('        budget = os.getenv("A11'))])
class Index:
    token_topk=2048
    output_width=property(lambda self:self.token_topk//4+3)
for draft,b in itertools.product((False,True),(0,512,1024)):
    obj=N(is_mtp_qsa=draft,indexer=Index(),topk_indices_buffer=N(shape=(336,515),new_empty=lambda shape:shape))
    os.environ['A11_DRAFT_QSA_TOPK']=str(b)
    exec(code,dict(os=os,self=obj,use_mxfp4=True,use_pcp=False,use_qsa_hotpath=lambda:True,share_topk_buffer=lambda _:None,prefix='mock'))
    assert obj.indexer.token_topk==(b if draft and b else 2048)
    if draft and b:assert obj.topk_indices_buffer==(336,b//4+3)
class Tensor:
    def __getattr__(self,k):return lambda *args:self
x=Tensor()
h=N(weight=x,projection_hook=lambda *a:'target',tp_size=1)
ctx=dict(os=os,_project=h.projection_hook,_mx=lambda x:(x,x),torch=N(bfloat16=1,float8_e4m3fn=2),
 torch_npu=N(float4_e2m1fn_x2=4,float8_e8m0fnu=3,npu_dynamic_mx_quant=lambda *a,**kw:(x,x),
 npu_format_cast=lambda *a,**kw:x,npu_quant_matmul=lambda *a,**kw:kw))
s=(src/'d8_nz.py').read_text()
exec(s[s.index('def _install_draft'):],ctx)
for fp,shared in itertools.product((0,1),(False,True)):
    os.environ['A11_DRAFT_LMHEAD_MXFP4']=str(fp)
    p=N(projection_hook=None,register_buffer=lambda k,v,**kw:setattr(p,k,v))
    try:ctx['_install_draft'](N(modules=lambda:[h,p] if shared else [h]),N(logits_processor=p,lm_head=h))
    except RuntimeError:
        assert shared
        continue
    assert not shared and h.projection_hook()=='target'
    kw=p.projection_hook(h,N(dtype=1,ndim=2,shape=(112,2048),contiguous=lambda:x),None)
    assert kw.get('x1_dtype')==kw.get('x2_dtype')==(4 if fp else None)
print('mock target isolation, TopK widths and FP4/8 dispatch PASS; NPU untested')
import math
s=(src/'ops/tilelang/gdn_recoverssm/n1_gdn_runtime.py').read_text()
tree=ast.parse(s)
fn=next(n for n in tree.body if getattr(n,'name','')=='_fake_s')
fn.decorator_list=[]
class Ptr:
    def __init__(self,vals,i=0):self.vals,self.i=vals,i
    def __add__(self,i):return Ptr(self.vals,self.i+i)
class V(float):
    def to(self,*a):return self
    def reshape(self,*a):return self
    def __getitem__(self,k):return self
    def __truediv__(self,x):return V(float(self)/x)
    def __mul__(self,x):return V(float(self)*x)
def load(p):return V(p.vals[int(p.i)])
tl=N(program_id=lambda axis:0,int64=int,float32=float,load=load,arange=lambda *a:0,abs=abs,
    maximum=lambda a,b:V(max(a,b)),minimum=lambda a,b:V(min(a,b)),max=lambda x,axis:V(1),
    exp2=lambda x:V(2**x),log2=math.log2,ceil=math.ceil,floor=math.floor,store=lambda p,v:written.append(v))
ctx=dict(tl=tl,_nearest_even=lambda x:V(round(x)))
exec('from __future__ import annotations\n'+ast.unparse(fn),ctx)
for mx,page,end in itertools.product([False,True],[-1,0,1,2],[0,1]):
    written=[]
    ctx['_fake_s'](Ptr([0,0.333]),Ptr([page]),Ptr([0,end]),1,2,mx)
    assert written==([0.34375 if mx else 42*(1/127)] if page==1 and end else []),(mx,page,end,written)
print('16 scalar S probe masks and sample values PASS (emulated rounding, block peak 1)')
