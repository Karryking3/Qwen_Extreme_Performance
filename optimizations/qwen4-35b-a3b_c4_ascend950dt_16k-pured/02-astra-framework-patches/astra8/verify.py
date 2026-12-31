import hashlib,itertools,subprocess as sp,tempfile,sys
from pathlib import Path
a=Path(__file__).resolve().parent
base=(a/"base.commit").read_text().strip()
patches=sorted(a.glob('*.patch'))
assert len(patches)==3
with tempfile.TemporaryDirectory() as d:
    t=Path(d)
    for line in (a/'base.sha256').read_text().splitlines():
        digest,path=line.split()
        file=t/path
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(sp.check_output(['git','-C',a.parent,'show',base+':'+path]))
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    def run(*args):
        sp.run(['git','apply','--whitespace=error',*args],cwd=d,check=True)
    def snapshot():
        return {p.relative_to(t):p.read_bytes() for p in t.rglob('*.py')}
    original=snapshot()
    tests=0
    for n in range(1,4):
        for combo in itertools.combinations(patches,n):
            for p in combo:run(p)
            for path,b in snapshot().items():
                compile(b,str(path),'exec')
                if n==3:assert (a.parent/path).read_bytes()==b
            for p in reversed(combo):run('-R',p)
            assert snapshot()==original
            tests+=1
    for p in a.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    print(tests,'patch combinations apply/compile/reverse PASS')
import ast
from types import SimpleNamespace
src=a.parent/'vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py'
kernel=next(f for f in ast.parse(src.read_text()).body if getattr(f,"name","")=="_fixed_resample_plan")
body=kernel.body[:-1]
assert isinstance(kernel.body[-1],ast.If)
code=compile(ast.Module(body=body,type_ignores=[]),'quota','exec')
class Scalar(int):
    def to(self,t):return Scalar(self)
    def __ge__(self,x):return Scalar(int(self)>=x)
    def __and__(self,x):return Scalar(int(self)&x)
class Ptr:
    def __init__(self,v,i=0):self.v,self.i=v,i
    def __add__(self,i):return Ptr(self.v,self.i+i)
def store(p,x,m=True):
    if m:p.v[p.i]=int(x)
def load(p,m=True,d=0):return Scalar(p.v[p.i] if m else d)
n=112
tl=SimpleNamespace(load=load,store=store,int32=int,int64=int,program_id=lambda axis:i,num_programs=lambda axis:n)
phase=Ptr([0]*n)
offsets=Ptr(list(range(0,337,3)))
drafts=Ptr([0,11,12]*n)
total=0
for t0 in range(626):
    if t0==625:
        drafts.v[1]=-1
        drafts.v[5]=-1
    sampled=Ptr([-9]*336);counts=Ptr([-1]*112)
    ctx=dict(tl=tl,phase_ptr=phase,offsets=offsets,sampled=sampled,counts=counts,drafts=drafts,RATE=7177)
    for i in range(n):
        exec(code,ctx)
        q=((t0*14354+i*10000//n)%10000+14354)//10000
        if t0==625 and i<2:q=min(q,i)
        assert counts.v[i]==q and sampled.v[i*3:i*3+3]==[11,12][:q]+[-9]*(3-q)
    if t0<625:total+=sum(counts.v)
assert total==100478
print('625 full steps, 100478/140000 accepted + placeholder test PASS; NPU untested')

# Check the actual mapping expressions used by the captured sampler.
tree=ast.parse((a/'bench.py').read_text())
call=next(x for x in ast.walk(tree) if isinstance(x,ast.Call) and getattr(x.func,'attr','')=='rejection_sample')
for j in range(336):
    env={'pos':j}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','') in ('expanded_ids','local_pos'):
            env[node.targets[0].id]=eval(ast.unparse(node.value),env)
    for i in range(64):
        env['pos']=j+3*i
        for arg,expected in zip(call.args[6:8],divmod(j,3)):
            actual=eval(ast.unparse(arg),env)
            assert actual==expected,(i,j,actual,expected)
print('64 replay mapping checks PASS')
