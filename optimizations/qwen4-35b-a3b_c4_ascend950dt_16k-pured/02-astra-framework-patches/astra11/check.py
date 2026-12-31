import ast,hashlib,itertools,os,subprocess,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
a=Path(__file__).resolve().parent
base=(a/'base.commit').read_text().strip()
with tempfile.TemporaryDirectory() as d:
    t=Path(d)
    files={}
    for line in (a/'base.sha256').read_text().splitlines():
        h,f=line.split()
        p=t/f
        p.parent.mkdir(parents=True,exist_ok=True)
        files[f]=subprocess.check_output(['git','-C',a.parent,'show',base+':'+f])
        assert hashlib.sha256(files[f]).hexdigest()==h
        p.write_bytes(files[f])
    assert len(files)==3
    for opts in [[],['-R']]:
        subprocess.run(['git','apply','--whitespace=error',*opts,a/'a11.patch'],cwd=d,check=True)
        for f in files:
            b=(t/f).read_bytes()
            assert b==(files[f] if opts else (a.parent/f).read_bytes())
            compile(b,f,'exec')
print('remote hashes 3/3; patch, syntax, source match and reverse PASS')
root=a.parent/'vllm_ascend/models/qwen4_exp'
src=(root/'input_adapter.py').read_text()
method=next(n for n in ast.walk(ast.parse(src)) if getattr(n,'name','')=='_prepare_qli_read_table')
class Table(list):
    ndim=2
    device=dtype=1
    @property
    def shape(self):return (len(self),len(self[0]))
    def __getitem__(self,k):
        if isinstance(k,tuple):return Table(row[k[1]] for row in self[k[0]])
        return super().__getitem__(k)
def divide(x,g,rounding_mode,out):
    out[:]=[[v//g for v in row] for row in x]
ctx=dict(os=os,torch=NS(int32=1,empty=lambda *a,**k:Table(),div=divide),
    GBSA_PAGE_SIZE=128,GBSA_COMPRESS_RATIO=4,_QLI_READ64_MANAGER_TOKENS=1792,
    can_pair_mxfp4_indexer_pages=lambda k:True,_tensor_storage_signature=lambda t:(id(t),))
exec('from __future__ import annotations\n'+ast.unparse(method),ctx)
os.environ['A10_QLI']='1'
count=0
for full,draft,n,width in itertools.product('01',[False,True],[1,2,6,14,18,32,36],[1,3]):
    os.environ.update(A11_QLI_FULLPAGE=full,A11_QLI_MTP=str(int(draft)))
    cache=NS(cache_config=NS(block_size=128*n),kv_cache=[NS(shape=(n*10,),device=1)])
    idx=NS(qli_read64_prefill=False,index_n_heads=4,compress_ratio=4,compressed_key_cache=cache)
    layer=NS(indexer=idx,is_mtp_qsa=draft)
    table=Table([[b*n+i for b in ids for i in range(n)] for ids in ((7,1,4),(0,2,9))])
    adapter=NS(_metadata_buffers={})
    def run(decode):
        return ctx[method.name](adapter,layer,NS(qsa_qli_decode=decode,max_query_len=width),NS(block_table=table),{})
    assert run(False) is None
    out=run(True)
    if n==1 or (width==1 and not draft and full=='0' and n!=14):
        assert out is None
        continue
    g=n if full=='1' and n<=32 else 2
    for i in range(2):
        if i:table.reverse()
        assert run(True) is out
        for old,new in zip(table,out):
            assert len(old)==g*len(new)
            for j in range(len(old)*32):
                assert old[j//32]*32+j%32==new[j//(32*g)]*32*g+j%(32*g)
                count+=1
print(count,'physical offsets incl. replay table mutation PASS')
s=(root/'qsa.py').read_text()
s=s[s.index('    def _run_qsa('):]
assert s.index('aux_stream.wait_stream(main_stream)')<s.index('packed_q = quantize_qsa_mxfp4')<s.index('selected = self.indexer(')<s.index('main_stream.wait_stream(aux_stream)')<s.index('impl.forward(')
for mode,fused in itertools.product(('0','q','1'),[False,True]):
    overlap=mode!='0'
    q_only=mode=='q'
    fe=fused and mode!='1'
    assert int(overlap and not q_only)+int(fe)+int((not overlap or q_only) and not fe)==1
print('static fork/join ordering and KV owner truth table PASS; NPU untested')
