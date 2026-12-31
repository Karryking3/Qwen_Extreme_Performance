from pathlib import Path
import tempfile, subprocess, shutil, sys
root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    shutil.copytree(root/"base", t, dirs_exist_ok=True)
    for p in sorted(root.glob("*.patch")):
        subprocess.run(["git","apply","--whitespace=error",str(p)], cwd=t,check=True)
    for p in [*root.glob("*.py"), *t.rglob("*.py")]:
        compile(p.read_text(),str(p),"exec")
    for marker in ("Q4_D_NZ","Q4_D_PACK4"):
        assert sum(marker in p.read_text() for p in t.rglob("*.py")) == 1
    log = t/"log"
    lines = [f"W1C 123 {key} {i} check NZ\n" for i,key in enumerate(["w13_weight","w2_weight"]*41)]
    for i,case in enumerate((lines, lines[:-1], lines+[lines[0]], lines[:-1]+[lines[1]], [s.replace("123 ", "124 ",1) if j==0 else s for j,s in enumerate(lines)])):
        log.write_text("".join(case))
        r = subprocess.run([sys.executable,root/"check.py",log,"check"],capture_output=True)
        assert r.returncode == (0 if i==0 else 1), r
    print("2 patches applied and compiled, 5 log cases passed, NPU pending")
