"""One mode per process: bench.py DEVICE meta|counts|head|out|pair|index [snapshot.pt]."""
import os
import statistics
import sys
from types import SimpleNamespace
import torch
import torch_npu
import torch.nn.functional as F

device = torch.device("npu", int(sys.argv[1]))
torch.npu.set_device(device)
torch.manual_seed(166)
mode = sys.argv[2]
data = torch.load(sys.argv[3], map_location="cpu", weights_only=True) if len(sys.argv)>3 else {}
print(mode, "snapshot" if data else "synthetic", device, flush=True)


def tensor(key, shape, dtype=torch.bfloat16):
    if data:
        x = data[key]
        assert tuple(x.shape)==shape and x.dtype==dtype
        return x.to(device)
    return torch.randn(shape,device=device,dtype=dtype)


def capture(fn):
    for _ in range(4):
        fn()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        outputs = fn()
    return g, outputs


def compare(label, a, b, exact, mutate=None):
    ga, ref = capture(a)
    gb, out = capture(b)
    for trial in range(2 if mutate else 1):
        if trial:
            mutate()
        ga.replay()
        gb.replay()
        for j,(x,y) in enumerate(zip(ref,out,strict=True)):
            assert x.shape==y.shape and x.dtype==y.dtype
            x,y=x.cpu(),y.cpu()
            diff=(x.contiguous().view(torch.uint8)!=y.contiguous().view(torch.uint8)).sum().item()
            print(label,trial,j,"byte_diff",diff,flush=True)
            if exact and diff:
                raise RuntimeError("exact comparison failed")
            if x.is_floating_point():
                x,y=x.float(),y.float()
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                print("max_abs", (x-y).abs().max().item(),"cos",F.cosine_similarity(x.flatten(),y.flatten(),dim=0).item(),
                      "argmax_match", (x.argmax(-1)==y.argmax(-1)).float().mean().item(),flush=True)
    def time(g):
        start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(20):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*50
    pairs=[(time(ga),time(gb)) if i%2==0 else (time(gb),time(ga))[::-1] for i in range(10)]
    print(label,"P50 us baseline/candidate",*map(statistics.median,zip(*pairs)),pairs,flush=True)


def meta():
    from vllm_ascend.d5_meta import uniform
    from vllm.models.qwen4_exp.common import qsa_indexer as qi
    from vllm.v1.attention.backend import CommonAttentionMetadata
    class Common:
        _token_to_req_indices_cache=None
        token_to_req_indices=CommonAttentionMetadata.token_to_req_indices
    for length in (1,3):
        for ring in (True,False):
            c=Common()
            n=112*length
            c.num_reqs=112
            c.num_actual_tokens=n
            c.max_query_len=length
            c.query_start_loc_cpu=torch.arange(113,dtype=torch.int32)*length
            c.query_start_loc=c.query_start_loc_cpu.to(device)
            c.seq_lens=torch.arange(112,dtype=torch.int32,device=device)+16384
            c.slot_mapping=torch.arange(n,dtype=torch.int64,device=device)
            c.slot_mapping[::17]=-1
            c.block_table_tensor=torch.randint(1,10000,(112,456),dtype=torch.int32,device=device)
            c.block_table_tensor[0,0]=0
            c.block_table_tensor[1,:]=-1
            def fn(fused):
                c._token_to_req_indices_cache=None
                buf=[torch.empty(n,dtype=t,device=device) for t in (torch.int32,torch.int64,torch.int32,torch.int64)]
                work=None if ring else torch.empty(((n+336)//4,2),dtype=torch.int32,device=device)
                f=uniform if fused else qi._build_qsa_metadata_torch
                result=f(c,*buf,storage_block_size=18,compress_ratio=1 if ring else 4,
                         circular_buffer_size=18 if ring else 0,k_work_metadata_buffer=work,request_capacity=128)
                return (*result,work) if work is not None else result
            def mutate():
                c.seq_lens.add_(3)
                c.block_table_tensor[2,:]=81
                c.slot_mapping[1::9]=-1
            compare((n,ring),lambda:fn(False),lambda:fn(True),True,mutate)


def run():
    if mode=="meta":
        return meta()
    if mode=="counts":
        from vllm_ascend.d5_counts import counts
        tokens=torch.randint(-1,3,(128,2),device=device,dtype=torch.int32)
        ids=torch.randperm(128,device=device)[:112].int()
        cu=torch.arange(113,device=device,dtype=torch.int32)*3
        def ref():
            a=(tokens[ids]!=-1).sum(-1)
            return a,torch.minimum(cu.diff()-1,a)
        def change():
            tokens[::2,:]=-1
            cu.copy_(torch.arange(113,device=device,dtype=torch.int32))
        return compare(mode,ref,lambda:counts(tokens,ids,cu),True,change)
    if mode=="index":
        idx=torch.arange(336,device=device,dtype=torch.int32)
        q=torch.arange(113,device=device,dtype=torch.int32)*3
        def before():
            q[1:]-q[:-1]
            return (torch.arange(336,device=device,dtype=torch.int32).clone(),)
        return compare(mode,before,lambda:(idx.clone(),),True)
    if mode=="pair":
        from vllm_ascend import d5_pair
        x=tensor("x",(336,2048))
        r=tensor("router",(256,2048))
        s=tensor("shared",(1,2048))
        joint=d5_pair.pack(r,s)
        return compare(mode,lambda:(F.linear(x,r),F.linear(x,s)),lambda:d5_pair.project(x,joint),True,
                       lambda:x.neg_())
    if mode not in ("head","out"):
        raise ValueError(mode)
    torch.npu.config.allow_internal_format=True
    shape=(248320,2048) if mode=="head" else (2048,4096)
    w=tensor("weight",shape)
    z=torch_npu.npu_format_cast(w,29)
    assert "NZ" in str(torch_npu.get_npu_format(z))
    assert torch.equal(torch_npu.npu_format_cast(z,2).cpu().view(torch.uint8),w.cpu().view(torch.uint8))
    for m in ((112,336) if mode=="head" else (336,)):
        x=tensor("x"+str(m),(m,shape[1]))
        compare((mode,m),lambda:(F.linear(x,w),),lambda:(F.linear(x,z),),True,lambda:x.neg_())


with torch.inference_mode(),torch.npu.stream(torch.npu.Stream()):
    run()
