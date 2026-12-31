"""Execute the candidate Triton bodies lane-wise with scalar memory operations."""
import ast,random
from pathlib import Path
from types import SimpleNamespace
from bisect import bisect_right

class V(int):
    def to(self,dtype):return V(self)
    def __ne__(self,b):return V(int(self)!=b)
class Ptr:
    def __init__(self,a,i=0):self.a=a;self.i=i
    def __add__(self,b):return Ptr(self.a,self.i+b)
def store(p,x,mask):
    if mask:
        assert 0<=p.i<len(p.a)
        p.a[p.i]=int(x)
def load(p,mask,other):
    if mask:assert 0<=p.i<len(p.a)
    return V(p.a[p.i] if mask else other)
tl=SimpleNamespace(load=load,store=store,arange=lambda a,b:lane if b==32 else lane*2+half,
    program_id=lambda a:pid,int32=int,int64=int,where=lambda b,x,y:x if b else y,minimum=min,maximum=max)
for f in ('meta','counts'):
    src=Path(__file__).resolve().parents[1]/'vllm_ascend'/('d5_'+f+'.py')
    fn=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef))
    fn.decorator_list=[]
    for arg in fn.args.args:arg.annotation=None
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'))
rng=random.Random(5)
cases=0
for L in [1,3]:
 for ring in [0,18]:
  for seed in range(8):
    N=L*112;R=1 if ring else 4;B=18;W=0 if ring else (N+336)//4
    seq=[rng.randrange(L,20000) for _ in range(112)]
    table=[rng.randrange(-2,300) for _ in range(112*261)]
    live=[rng.randrange(-1,3) for _ in range(N)]
    out=[[None]*N for _ in range(4)]+[[None]*(2*W)]
    for pid in range((N+31)//32):
     for lane in range(32):
      for half in [0,1]:
       _d5_slots(*map(Ptr,[seq,table,live,*out]),N,L,R,B,ring,256,261,W)
    gold=[[] for _ in range(5)]
    for j,end in enumerate(seq):
        for p in range(end-L,end):
            i=len(gold[0])
            col=0 if ring else p//(R*B)
            page=table[j*261+col] if col<256 else -1
            valid=page>0 if ring else page>=0 and live[i]>=0 and (p+1)%R==0
            for a,x in zip(gold,[j,p,(p+1)//R,page*B+(p//R)%B if valid else -1]):a.append(x)
        if W:
            for k in range(max(1,end//R-(end-L)//R)):gold[4].extend([j,k])
    gold[4]+=[-1]*(2*W-len(gold[4]))
    assert gold==out
    cases+=1
for rep in range(16):
    ids=rng.sample(range(128),112)
    tokens=[rng.choice([-1,0,1]) for _ in range(256)]
    cu=[0]
    for j in ids:cu.append(cu[-1]+rng.randint(1,3))
    a,b=[None]*112,[None]*112
    for pid in range(4):
        for lane in range(32):_d5_counts(*map(Ptr,[tokens,ids,cu,a,b]),2)
    assert a==[sum(x!=-1 for x in tokens[j*2:j*2+2]) for j in ids]
    assert b==[min(x,y-z-1) for x,y,z in zip(a,cu[1:],cu)]
print(cases,'slot/work and 16 count cases passed (scalar emulation)')
