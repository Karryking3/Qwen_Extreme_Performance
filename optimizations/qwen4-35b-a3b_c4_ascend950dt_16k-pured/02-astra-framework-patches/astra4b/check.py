import tempfile,subprocess,hashlib,ast
from pathlib import Path
from types import SimpleNamespace as NS
a=Path(__file__).resolve().parent
h,f=(a/'base.sha256').read_text().split()
with tempfile.TemporaryDirectory() as t:
    p=Path(t)/f
    p.parent.mkdir()
    base=subprocess.check_output(['git','-C',a.parent,'show',(a/'base.commit').read_text().strip()+':'+f])
    assert hashlib.sha256(base).hexdigest()==h
    p.write_bytes(base)
    for opts in [[],['-R']]:
        subprocess.run(['git','apply','--whitespace=error',*opts,a/'draft.patch'],cwd=t,check=True)
        assert p.read_bytes()==(base if opts else (a.parent/f).read_bytes())
src=(a.parent/f).read_text()
for p in [a.parent/f,*a.glob('*.py')]:compile(p.read_bytes(),str(p),'exec')
class Fake:
    def __getattr__(self,k):return lambda *args:self
x=Fake()
project=lambda *args:'target'
ctx=dict(_project=project,_mx=lambda x:(x,x),torch=NS(bfloat16=1,float8_e4m3fn=2),
         torch_npu=NS(npu_format_cast=lambda *a,**kw:x,float8_e8m0fnu=3,npu_quant_matmul=lambda *a,**kw:'draft'))
exec(src[src.index('def _install_draft'):],ctx)
h=NS(tp_size=1,projection_hook=project,weight=x)
for shared in (True,False):
    proc=NS(projection_hook=None,register_buffer=lambda k,v,**kw:setattr(proc,k,v))
    target=NS(modules=lambda:[h,proc] if shared else [h])
    try:ctx['_install_draft'](target,NS(logits_processor=proc,lm_head=h))
    except RuntimeError:
        assert shared and proc.projection_hook is None
        continue
    assert not shared
    for n in (1,112,336):
        z=NS(dtype=1,ndim=2,shape=(n,2048),contiguous=lambda:x)
        assert h.projection_hook(h,z,None)=='target' and proc.projection_hook(h,z,None)=='draft'
print('PASS patch apply/reverse, syntax, mock shared rejection + private processor dispatch. NPU untested.')
import sys,json
with tempfile.TemporaryDirectory() as t:
    r,c=[Path(t)/x for x in ('ref','candidate')]
    for count,expected in [(7177,0),(7158,0),(7157,1),(7156,1)]:
        for file,num in [(r,7177),(c,count)]:
            file.write_text(json.dumps(dict(completed=448,failed=0,fixed_rate=None,accepted=num,verified=10000,case_sha256='test')))
        assert subprocess.run([sys.executable,a/'rate.py',r,c]).returncode==expected
print('PASS strict 0.2 pp boundary')
