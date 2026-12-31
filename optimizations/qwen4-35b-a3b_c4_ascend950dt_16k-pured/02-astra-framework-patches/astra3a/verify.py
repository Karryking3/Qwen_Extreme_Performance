import hashlib,itertools,subprocess as sp,tempfile,sys
from pathlib import Path
a=Path(__file__).resolve().parent
base='bc03a8bfffb1d946f1d6267fe54078f0ee29b008'
patches=sorted(a.glob('*.patch'))
assert len(patches)==4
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
    for n in range(1,5):
        for combo in itertools.combinations(patches,n):
            for p in combo:run(p)
            for path,b in snapshot().items():
                compile(b,str(path),'exec')
                if n==4:assert (a.parent/path).read_bytes()==b
            for p in reversed(combo):run('-R',p)
            assert snapshot()==original
            tests+=1
    for p in a.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    if len(sys.argv)>1:
        assert sp.check_output([sys.executable,a/'profile.py',sys.argv[1],'42'])==(a/'profile166.txt').read_bytes()
        print('42-step baseline reproduced')
    print(tests,'combinations applied, compiled, reversed. No device validation.')
