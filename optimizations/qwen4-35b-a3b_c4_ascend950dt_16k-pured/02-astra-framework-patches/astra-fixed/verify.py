import ast,hashlib,os,subprocess,tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
a=Path(__file__).resolve().parent
sha,path=(a/'base.sha256').read_text().split()
base=(a/'base.commit').read_text().strip()
src=subprocess.check_output(['git','-C',a.parent,'show',base+':'+path])
assert hashlib.sha256(src).hexdigest()==sha
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/path
    f.parent.mkdir(parents=True)
    f.write_bytes(src)
    for args in (['--check'],[]):
        subprocess.run(['git','apply','--whitespace=error',*args,a/'fixed.patch'],cwd=d,check=True)
    assert f.read_bytes()==(a.parent/path).read_bytes()
    compile(f.read_text(),path,'exec')
    tree=ast.parse(f.read_text())
    subprocess.run(['git','apply','-R',a/'fixed.patch'],cwd=d,check=True)
    assert f.read_bytes()==src
for p in a.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
print('git apply --check, apply, compile and reverse PASS')
funcs={x.name:x for x in tree.body if isinstance(x,ast.FunctionDef)}
env=SimpleNamespace(getenv=lambda key:raw)
scope={'Fraction':Fraction,'os':env}
exec(compile(ast.Module(body=[funcs['_fixed_rate']],type_ignores=[]),'parse','exec'),scope)
for raw,expected in [(None,-1),('0',0),('0.7177',7177),('1',10000)]:
    assert scope['_fixed_rate']()==expected
for raw in ['-0.1','1.1','nan','0.12345','']:
    try:scope['_fixed_rate']()
    except ValueError:continue
    raise AssertionError(raw)
kernel=funcs['_probabilistic_rejection_kernel']
call=next(x for x in ast.walk(funcs['rejection_sample']) if isinstance(x,ast.Call) and isinstance(x.func,ast.Subscript) and ast.unparse(x.func.value)==kernel.name)
assert [arg.arg for arg in kernel.args.args[len(call.args):]]==[k.arg for k in call.keywords if k.arg!='num_warps']
branch=next(x for x in kernel.body if isinstance(x,ast.If) and 'FIXED_BPS' in ast.unparse(x.test))
code=compile(ast.Module(body=branch.body,type_ignores=[]),'phase','exec')
for n,rate,steps in [(112,7177,5000),(1,0,2),(112,10000,2),(17,1234,300),(111,4999,300)]:
    state=[0]*n
    tl=SimpleNamespace(load=lambda i:state[i],store=state.__setitem__,num_programs=lambda axis:n)
    ctx=dict(tl=tl,FIXED_BPS=rate,phase_ptr=0)
    hist=Counter()
    total=0
    for step in range(steps):
        batch=0
        for i in range(n):
            ctx['req_idx']=i
            exec(code,ctx)
            q=ctx['quota']
            assert 0<=q<=2
            batch+=q
        hist[batch]+=1
        total+=batch
        assert total==(step+1)*n*2*rate//10000
    print(n,rate,hist,total)
print('parser, launch signature, kernel phase and cumulative quota PASS')
